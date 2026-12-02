"""Filter BONES-SEED G1 motions and pack time-aligned SONIC SMPL frames."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import tarfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from itertools import batched
from multiprocessing import get_context
from pathlib import Path
from pickle import UnpicklingError

import joblib
import mjlab
import mujoco
import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

FPS = 50
SMPL_JOINTS = 24
SMPL_FIELD = "smpl_frames"
# SONIC gear_sonic/data_process/filter_and_copy_bones_data.py, plus the
# terrain/object examples from SuperMimic Appendix E.
NAME_KEYWORDS = (
  "bed",
  "bike",
  "chair",
  "climb",
  "com_up_50cm",
  "sitting",
  "step_on",
  "seat",
  "table",
  "_sit_",
  "sit_",
  "ladder",
  "crutch",
  "_ride_",
  "scooter",
  "stepdown",
  "acrobatics_",
  "box_hspu",
  "cartwheel",
  "50cm_box_",
  "on_box",
  "fall_from",
  "handstand_ff_",
  "on_1m",
  "form_box",
  "off_1m",
  "230m",
  "jump_over_obstacle_",
  "lift_crate_come_up_",
  "jump_to_shoulder_roll",
  "kozak_dance",
  "stair",
  "handstand",
  "box_jump",
  "monkey_jump",
  "safety_roll",
  "box_dips",
  "walking_on_edge",
  "push_obstacle",
  "_box_",
  "box_",
  "off_50cm",
  "fence",
)


def motion_sources(source: Path) -> Iterator[tuple[str, bytes]]:
  if source.is_dir():
    paths = sorted(p for p in source.rglob("*") if p.suffix.lower() in (".csv", ".pkl"))
    for path in paths:
      yield path.relative_to(source).as_posix(), path.read_bytes()
  else:
    with tarfile.open(source, "r|*", bufsize=4 * 2**20, stream=True) as archive:
      for member in archive:
        if member.isfile() and member.name.lower().endswith(".csv"):
          file = archive.extractfile(member)
          assert file is not None
          with file:
            yield member.name, file.read()


def name_rejection(clip_id: str) -> str:
  if clip_id == "kick_back_001__A493":
    return f"manual:{clip_id}"
  name = clip_id.lower()
  return next((f"name:{word}" for word in NAME_KEYWORDS if word in name), "")


def read_g1(source: str, content: bytes, joint_names: list[str], csv_fps: float):
  if Path(source).suffix.lower() == ".pkl":
    data = joblib.load(io.BytesIO(content))
    data = data.get(Path(source).stem, data)
    pos, quat, joints = (
      np.asarray(data[key]) for key in ("root_trans_offset", "root_rot", "dof")
    )
    fps = float(data["fps"])
  else:
    file = io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig")
    columns = next(csv.reader([file.readline()]))
    required = [
      "Frame",
      *[f"root_translate{axis}" for axis in "XYZ"],
      *[f"root_rotate{axis}" for axis in "XYZ"],
      *[f"{joint}_dof" for joint in joint_names],
    ]
    frames = np.loadtxt(
      file,
      delimiter=",",
      ndmin=2,
      usecols=[columns.index(column) for column in required],
    )
    if np.any(np.diff(frames[:, 0]) != 1):
      raise ValueError(f"{source}: G1 frames must be consecutive")
    pos = frames[:, 1:4] / 100.0
    quat = Rotation.from_euler("xyz", frames[:, 4:7], degrees=True).as_quat()
    joints = np.deg2rad(frames[:, 7:])
    fps = csv_fps
  n = len(pos)
  if (
    n < 2
    or pos.shape != (n, 3)
    or quat.shape != (n, 4)
    or joints.shape != (n, len(joint_names))
    or not np.isfinite(fps)
    or fps <= 0
    or any(not np.isfinite(a).all() for a in (pos, quat, joints))
  ):
    raise ValueError(f"{source}: invalid G1 motion data")
  return pos, Rotation.from_quat(quat), joints, np.arange(n) / fps, fps


def longest_run(mask: np.ndarray) -> int:
  edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
  return int((edges[1::2] - edges[::2]).max(initial=0))


class FeasibilityFilter:
  def __init__(self) -> None:
    xml = (
      mjlab.MJLAB_SRC_PATH / "asset_zoo" / "robots" / "unitree_g1" / "xmls" / "g1.xml"
    )
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.worldbody.add_geom(
      name="filter_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 1]
    )
    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    self.joint_names = [self.model.joint(i).name for i in range(1, self.model.njnt)]
    self.floor = self.model.geom("filter_floor").id
    self.feet = [
      i
      for i in range(self.model.ngeom)
      if re.fullmatch(r"(left|right)_foot[1-7]_collision", self.model.geom(i).name)
    ]
    if len(self.feet) != 14:
      raise RuntimeError("Expected 14 G1 foot collision geoms")

  def rejection(self, motion: dict[str, np.ndarray]) -> str:
    root_pos = motion["root_pos_w"]
    quat = motion["root_quat_w"]
    # Appendix E leaves the upright, standing and stillness gates unspecified.
    # Use the published reproduction's G1 values for those three gates.
    upright = 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2) > 0.9
    standing = (root_pos[:, 2] > 0.60) & (root_pos[:, 2] < 0.85)
    still = (np.linalg.norm(motion["root_lin_vel_w"], axis=1) < 0.1) & (
      np.sqrt(np.mean(motion["joint_vel"] ** 2, axis=1)) < 0.5
    )
    gate = upright & standing & still
    if longest_run(gate) < 25:
      gate[:] = False
    qpos = np.concatenate((root_pos, quat, motion["joint_pos"]), axis=-1)
    heights = np.empty(len(qpos))
    floating = np.zeros(len(qpos), dtype=bool)
    for i, pose in enumerate(qpos):
      self.data.qpos[:] = pose
      mujoco.mj_kinematics(self.model, self.data)
      heights[i] = self.data.xpos[1:, 2].min()  # Exclude MuJoCo's world body.
      if gate[i]:
        floating[i] = all(
          mujoco.mj_geomDistance(self.model, self.data, foot, self.floor, 1.0, None)
          > 0.02
          for foot in self.feet
        )
    if longest_run(heights > 0.20) >= 30:
      return "elevated_support"
    if (heights < -0.12).any() or (heights < -0.08).mean() > 0.80:
      return "ground_penetration"
    if longest_run(floating) >= 25:
      return "floating_feet"
    return ""


def resample_g1(pos, rot, joints, times, output_times) -> dict[str, np.ndarray]:
  pos = interp1d(times, pos, axis=0)(output_times)
  joints = interp1d(times, joints, axis=0)(output_times)
  rot = Slerp(times, rot)(output_times)
  prev = np.maximum(np.arange(len(rot)) - 1, 0)
  following = np.minimum(np.arange(len(rot)) + 1, len(rot) - 1)
  omega = (rot[following] * rot[prev].inv()).as_rotvec() * (FPS / (following - prev))[
    :, None
  ]
  return {
    "root_pos_w": pos.astype(np.float32),
    "root_quat_w": rot.as_quat(scalar_first=True).astype(np.float32),
    "root_lin_vel_w": np.gradient(pos, 1 / FPS, axis=0).astype(np.float32),
    "root_ang_vel_w": omega.astype(np.float32),
    "joint_pos": joints.astype(np.float32),
    "joint_vel": np.gradient(joints, 1 / FPS, axis=0).astype(np.float32),
  }


@cache
def _open_smpl_tar(path: Path):
  # One reader per worker. Each worker seeks and reads one member at a time.
  return path.open("rb")


@dataclass(frozen=True)
class SmplSource:
  path: Path
  member: str = ""
  offset: int = 0
  size: int = 0
  archive_cache: Path | None = None

  def __str__(self) -> str:
    return f"{self.path}/{self.member}" if self.member else str(self.path)

  def load(self):
    if not self.member:
      return joblib.load(self.path)
    reader = _open_smpl_tar(self.archive_cache or self.path)
    reader.seek(self.offset)
    return joblib.load(io.BytesIO(reader.read(self.size)))


def read_smpl(
  source: SmplSource,
  clip_id: str,
  output_times: np.ndarray,
  g1_duration: float,
  g1_fps: float,
):
  data = source.load()
  data = data.get(clip_id, data)
  joints = np.asarray(data["smpl_joints"])
  pose = np.asarray(data["pose_aa"])
  fps = float(data["fps"])
  original_fps = float(data.get("original_fps", fps))
  if (
    len(joints) < 2
    or joints.shape[1:] != (SMPL_JOINTS, 3)
    or pose.shape not in ((len(joints), 72), (len(joints), SMPL_JOINTS, 3))
    or not np.isfinite([fps, original_fps]).all()
    or min(fps, original_fps) <= 0
    or not np.isfinite(joints).all()
    or not np.isfinite(pose).all()
  ):
    raise ValueError(f"{source}: invalid SONIC SMPL motion data")
  times = np.arange(len(joints)) / fps
  # Compare the source durations before independent resampling rounded the
  # end times. A one-frame tolerance covers the original rates' endpoints.
  source_duration = times[-1]
  if "original_pose_aa" in data:
    source_duration = (len(data["original_pose_aa"]) - 1) / original_fps
  if (
    abs(source_duration - g1_duration) > 1 / min(g1_fps, original_fps) + 1e-6
    or abs(times[-1] - source_duration) > 1 / min(fps, original_fps) + 1e-6
  ):
    return None
  n = min(len(output_times), int(np.floor(times[-1] * FPS + 1e-6)) + 1)
  if n < 2:
    return None
  output_times = np.minimum(output_times[:n], times[-1])
  root_rotvec = pose.reshape(len(joints), SMPL_JOINTS, 3)[:, 0]
  # SONIC publishes the joints in Z-up and pose_aa in Y-up. Convert the root
  # to Z-up and remove the SMPL rest orientation before localizing the joints.
  y_to_z = Rotation.from_euler("x", 90, degrees=True)
  rest = Rotation.from_quat([0.5, 0.5, 0.5, 0.5])
  root = y_to_z * Rotation.from_rotvec(root_rotvec) * rest.inv()
  root = Slerp(times, root)(output_times)
  joints = interp1d(times, joints - joints[:, :1], axis=0)(output_times)
  local = np.einsum("tij,tkj->tki", root.inv().as_matrix(), joints)
  return np.concatenate(
    (local.reshape(n, -1), root.as_quat(scalar_first=True)), axis=-1
  ).astype(np.float16)


_filter: FeasibilityFilter


def init_worker() -> None:
  global _filter
  _filter = FeasibilityFilter()


def prepare_clip(item):
  source, content, smpl_source, pair_smpl, csv_fps = item
  try:
    pos, rot, joints, times, fps = read_g1(
      source, content, _filter.joint_names, csv_fps
    )
  except (ValueError, KeyError, EOFError, UnpicklingError) as exc:
    return "", "invalid_g1", 0, None, str(exc)
  output_times = np.arange(int(np.floor(times[-1] * FPS + 1e-6)) + 1) / FPS
  n = len(output_times)
  if n < 2:
    return "", "too_short", n, None, ""
  motion = resample_g1(pos, rot, joints, times, np.minimum(output_times, times[-1]))
  rejection = _filter.rejection(motion)
  if rejection:
    return rejection, "filtered", n, None, ""
  if pair_smpl:
    if smpl_source is None:
      return "", "missing_smpl", n, None, ""
    try:
      smpl = read_smpl(smpl_source, Path(source).stem, output_times, times[-1], fps)
    except (ValueError, KeyError, EOFError, UnpicklingError) as exc:
      return "", "invalid_smpl", n, None, str(exc)
    if smpl is None:
      return "", "duration_mismatch", n, None, ""
    motion = {name: data[: len(smpl)] for name, data in motion.items()}
    motion[SMPL_FIELD] = smpl
  return "", "packed", n, motion, ""


def smpl_sources(
  source: Path, archive_cache: Path | None
) -> Iterator[tuple[str, SmplSource]]:
  if source.is_dir():
    for path in source.rglob("*.pkl"):
      yield path.stem, SmplSource(path)
  else:
    # Seek-heavy tar scans cause small reads on object storage. Scan headers
    # sequentially and retain the offsets for workers to read paired payloads.
    with tarfile.open(
      archive_cache or source, "r|", bufsize=8 * 2**20, stream=True
    ) as archive:
      for member in archive:
        if member.isfile() and member.name.endswith(".pkl"):
          yield (
            Path(member.name).stem,
            SmplSource(
              source, member.name, member.offset_data, member.size, archive_cache
            ),
          )


def index_smpl(
  source: Path | None, archive_cache: Path | None
) -> dict[str, SmplSource]:
  if source is None:
    return {}
  index = {}
  for name, entry in smpl_sources(source, archive_cache):
    if name in index:
      raise ValueError(f"Duplicate SMPL clip ID: {name}")
    index[name] = entry
  if not index:
    raise ValueError(f"No SMPL PKLs under {source}")
  return index


def npy_header(dtype: np.dtype, rows: int, width: int) -> bytes:
  output = io.BytesIO()
  np.lib.format.write_array_header_2_0(
    output, {"descr": dtype.str, "fortran_order": False, "shape": (rows, width)}
  )
  return output.getvalue()


def prepare(
  g1: Path,
  smpl_source: Path | None,
  output: Path,
  csv_fps: float,
  workers: int,
  *,
  smpl_archive_cache: Path | None = None,
) -> None:
  if smpl_archive_cache is not None and (
    smpl_source is None
    or not smpl_source.is_file()
    or smpl_archive_cache.stat().st_size != smpl_source.stat().st_size
  ):
    raise ValueError("The SMPL archive cache must be a verified copy of --smpl")
  smpl = index_smpl(smpl_source, smpl_archive_cache)
  if smpl_source is not None:
    print(f"Indexed {len(smpl)} SMPL clips from {smpl_source}", flush=True)
  output.mkdir(parents=True, exist_ok=False)
  names = []
  ends = []
  counts: Counter = Counter()
  seen: set[str] = set()
  schema: dict[str, tuple[np.dtype, int, int]] = {}
  try:
    with (
      (output / "manifest.csv").open("w", newline="") as manifest,
      ExitStack() as files,
      ProcessPoolExecutor(
        max_workers=workers, mp_context=get_context("spawn"), initializer=init_worker
      ) as pool,
    ):
      writer = csv.writer(manifest)
      writer.writerow(
        (
          "clip_id",
          "g1_source",
          "g1_50hz_frames",
          "filter_reason",
          "smpl_source",
          "status",
          "packed_frames",
          "error",
        )
      )
      streams = {}
      for group in batched(motion_sources(g1), workers * 4, strict=False):
        items = []
        for source, content in group:
          clip_id = Path(source).stem
          if clip_id in seen:
            raise ValueError(f"Duplicate G1 clip ID: {clip_id}")
          seen.add(clip_id)
          reason = name_rejection(clip_id)
          if reason:
            writer.writerow((clip_id, source, "", reason, "", "filtered", 0, ""))
            counts["name_filtered"] += 1
          else:
            items.append(
              (source, content, smpl.get(clip_id), smpl_source is not None, csv_fps)
            )
        for item, (reason, status, length, motion, error) in zip(
          items, pool.map(prepare_clip, items), strict=True
        ):
          source, _, pair, _, _ = item
          clip_id = Path(source).stem
          packed_frames = 0
          if motion is not None:
            packed_frames = len(motion["joint_pos"])
            names.append(clip_id)
            ends.append((ends[-1] if ends else 0) + packed_frames)
            for field, array in motion.items():
              if field not in streams:
                # Reserve room for the final frame count while streaming the
                # data directly into NumPy's row-major storage format.
                header = npy_header(array.dtype, 0, array.shape[1])
                schema[field] = (array.dtype, array.shape[1], len(header))
                streams[field] = files.enter_context(
                  (output / f"{field}.npy").open("wb", buffering=8 * 2**20)
                )
                streams[field].write(header)
              streams[field].write(np.ascontiguousarray(array).tobytes())
          writer.writerow(
            (clip_id, source, length, reason, pair or "", status, packed_frames, error)
          )
          counts[reason or status] += 1
        if len(seen) and len(seen) % (workers * 512) == 0:
          manifest.flush()
          print(f"Processed {len(seen)} G1 clips, packed {len(names)}", flush=True)

      if not ends:
        print(
          f"No packable clips. Filter audit: {output / 'manifest.csv'} ({dict(counts)})"
        )
        raise SystemExit(1)
      for field, (dtype, width, header_size) in schema.items():
        header = npy_header(dtype, ends[-1], width)
        if len(header) != header_size:
          raise ValueError(f"NumPy header length changed for {field}")
        streams[field].seek(0)
        streams[field].write(header)
    init_worker()
    (output / "joint_names.json").write_text(json.dumps(_filter.joint_names))
    (output / "motion_names.json").write_text(json.dumps(names))
    np.save(output / "motion_ends.npy", np.array(ends, dtype=np.int64))
  except Exception:
    shutil.rmtree(output)
    raise
  print(
    f"G1 source clips: {len(seen)}. Packed: {len(names)} clips, {ends[-1]} frames at {FPS} Hz."
  )
  print(f"Filter and pair counts: {dict(counts)}. Manifest: {output / 'manifest.csv'}")


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--g1",
    type=Path,
    required=True,
    help="G1 CSV directory/tar or SONIC G1 PKL directory",
  )
  parser.add_argument(
    "--smpl",
    type=Path,
    help="Paired NVIDIA SONIC SMPL PKL directory or uncompressed tar",
  )
  parser.add_argument(
    "--output", type=Path, required=True, help="New packed motion directory"
  )
  parser.add_argument(
    "--smpl-archive-cache",
    type=Path,
    help="Verified local copy of the SMPL tar for fast random access",
  )
  parser.add_argument("--csv-fps", type=float, default=120.0)
  parser.add_argument("--workers", type=int, default=8)
  args = parser.parse_args()
  if not np.isfinite(args.csv_fps) or args.csv_fps <= 0 or args.workers < 1:
    parser.error("--csv-fps and --workers must be positive")
  prepare(
    args.g1,
    args.smpl,
    args.output,
    args.csv_fps,
    args.workers,
    smpl_archive_cache=args.smpl_archive_cache,
  )


if __name__ == "__main__":
  main()
