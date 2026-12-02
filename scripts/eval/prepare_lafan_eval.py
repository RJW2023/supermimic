"""Pair the Ubisoft BVH motions with Unitree's G1 retargets at 50 Hz."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

from supermimic.scripts.prepare_bones_seed import (
  FPS,
  FeasibilityFilter,
  name_rejection,
  resample_g1,
)


SOURCE_FPS = 30
# Unitree's release column order, after the seven floating-base fields.
G1_JOINTS = (
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
  "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
  "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
# The first 22 nodes follow the SMPL body order. The BVH wrist End Sites
# provide the two hand points; all positions keep the source skeleton's bone lengths.
SMPL24_BVH_NODES = (
  "Hips", "LeftUpLeg", "RightUpLeg", "Spine", "LeftLeg", "RightLeg", "Spine1",
  "LeftFoot", "RightFoot", "Spine2", "LeftToe", "RightToe", "Neck",
  "LeftShoulder", "RightShoulder", "Head", "LeftArm", "RightArm", "LeftForeArm",
  "RightForeArm", "LeftHand", "RightHand", "LeftHand:end", "RightHand:end",
)
# World transform: BVH +Z/+X/+Y -> forward/left/up. In the exported Hips
# rest frame, +Y/+Z/+X are forward/left/up. This second basis undoes the
# Hips rest orientation before the quaternion is exposed to SuperMimic.
BVH_WORLD_TO_ZUP = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
HIP_BODY_TO_BVH_REST = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
CLIP_ID = re.compile(r"([A-Za-z]+)\d+_subject([1-5])")
MOTION_HEADER = re.compile(
  r"(?m)^MOTION\s*\nFrames:\s*(\d+)\s*\nFrame Time:\s*([0-9.]+)\s*\n",
)


@dataclass
class Node:
  name: str
  parent: int
  offset: tuple[float, ...] = ()
  channels: tuple[str, ...] = ()


def parse_hierarchy(header: str) -> list[Node]:
  nodes: list[Node] = []
  stack: list[int] = []
  for line in header.splitlines():
    words = line.split()
    if not words or words[0] == "HIERARCHY":
      continue
    key = words[0]
    if key in ("ROOT", "JOINT", "End"):
      parent = stack[-1] if stack else -1
      name = f"{nodes[parent].name}:end" if key == "End" else words[1]
      nodes.append(Node(name, parent))
    elif key == "{":
      stack.append(len(nodes) - 1)
    elif key == "}":
      stack.pop()
    elif key == "OFFSET":
      nodes[stack[-1]].offset = tuple(map(float, words[1:]))
    elif key == "CHANNELS" and len(words) == int(words[1]) + 2:
      nodes[stack[-1]].channels = tuple(words[2:])
    else:
      raise ValueError(f"Invalid LaFAN1 hierarchy line: {line!r}")
  if stack or not nodes or nodes[0].name != "Hips":
    raise ValueError("Expected a complete LaFAN1 Hips hierarchy")
  return nodes


def read_lafan_bvh(payload: bytes) -> tuple[np.ndarray, Rotation]:
  text = payload.decode("utf-8-sig").replace("\r\n", "\n")
  header = MOTION_HEADER.search(text)
  if header is None or not np.isclose(float(header[2]), 1 / SOURCE_FPS, atol=1e-6):
    raise ValueError("Expected a LaFAN1 BVH motion at 30 Hz")
  nodes = parse_hierarchy(text[:header.start()])
  node_ids = {node.name: i for i, node in enumerate(nodes)}
  if len(node_ids) != len(nodes):
    raise ValueError("Duplicate BVH nodes")
  left_hip = np.array(nodes[node_ids["LeftUpLeg"]].offset)
  right_hip = np.array(nodes[node_ids["RightUpLeg"]].offset)
  spine = np.array(nodes[node_ids["Spine"]].offset)
  if np.argmax(np.abs(left_hip - right_hip)) != 2 or left_hip[2] <= right_hip[2] or (
    np.argmax(np.abs(spine)) != 0 or spine[0] <= 0
  ):
    raise ValueError("BVH Hips rest axes disagree with the published LaFAN1 skeleton")
  width = sum(len(node.channels) for node in nodes)
  frame_count = int(header[1])
  channels = np.fromstring(text[header.end():], sep=" ")
  if channels.size != frame_count * width or frame_count < 2 or not np.isfinite(channels).all():
    raise ValueError("BVH frame/channel count or workspace values are invalid")
  frames = channels.reshape(frame_count, width)
  positions: list[np.ndarray] = []
  rotations: list[np.ndarray] = []
  start = 0
  for node in nodes:
    xyz = np.tile(node.offset, (frame_count, 1))
    position_columns = [("XYZ".index(field[0]), start + col)
                        for col, field in enumerate(node.channels) if field.endswith("position")]
    for axis, col in position_columns:
      xyz[:, axis] = frames[:, col]
    angular = [(field[0], start + col) for col, field in enumerate(node.channels)
               if field.endswith("rotation")]
    if len(position_columns) + len(angular) != len(node.channels):
      raise ValueError(f"Unsupported BVH channels for {node.name}")
    local_rot = np.eye(3) if not angular else Rotation.from_euler(
      "".join(axis for axis, _ in angular), frames[:, [col for _, col in angular]], degrees=True,
    ).as_matrix()
    if node.parent < 0:
      positions.append(xyz)
      rotations.append(local_rot)
    else:
      parent = node.parent
      positions.append(positions[parent] + np.einsum("tij,tj->ti", rotations[parent], xyz))
      rotations.append(rotations[parent] @ local_rot)
    start += len(node.channels)
  ordered = np.stack([positions[node_ids[name]] for name in SMPL24_BVH_NODES], axis=1)
  world_points_m = (ordered / 100.0) @ BVH_WORLD_TO_ZUP.T
  root = Rotation.from_matrix(BVH_WORLD_TO_ZUP @ rotations[0] @ HIP_BODY_TO_BVH_REST)
  return world_points_m, root


def pair_diagnostics(human_pos, human_root, robot_pos, robot_root) -> dict[str, float]:
  n = min(len(human_pos), len(robot_pos))
  human_xy = human_pos[:n, 0, 0] + 1j * human_pos[:n, 0, 1]
  robot_xy = robot_pos[:n, 0] + 1j * robot_pos[:n, 1]
  human_xy -= human_xy.mean()
  robot_xy -= robot_xy.mean()
  spread = np.linalg.norm(human_xy) * np.linalg.norm(robot_xy)
  if spread <= 1e-9:
    raise ValueError("Could not compare the horizontal root trajectories")
  cross = np.vdot(human_xy, robot_xy)
  human_x = human_root.as_matrix()[:n, :, 0]
  robot_x = robot_root.as_matrix()[:n, :, 0]
  yaw_delta = np.arctan2(human_x[:, 1], human_x[:, 0]) - np.arctan2(robot_x[:, 1], robot_x[:, 0])
  return {
    "xy_correlation": float(abs(cross) / spread),
    "xy_alignment_deg": float(np.angle(cross, deg=True)),
    "median_yaw_difference_deg": float(np.median(np.abs(np.angle(np.exp(1j * yaw_delta), deg=True)))),
  }


def pack_smpl(world_points, world_root, output_times) -> np.ndarray:
  times = np.arange(len(world_points)) / SOURCE_FPS
  joints = interp1d(times, world_points - world_points[:, :1], axis=0)(output_times)
  root = Slerp(times, world_root)(output_times)
  local_joints = np.einsum("tji,tkj->tki", root.as_matrix(), joints)
  if not ((local_joints[:, 1, 1] > 0).all() and (local_joints[:, 2, 1] < 0).all()):
    raise ValueError("SMPL24 pelvis-local left/right convention is inverted")
  return np.concatenate((local_joints.reshape(len(joints), 72), root.as_quat(scalar_first=True)), axis=1).astype(np.float16)


def make_dataset(bvh_path: Path, g1_dir: Path, output: Path, excluded: list[str]) -> None:
  if output.exists():
    raise FileExistsError(output)
  physics = FeasibilityFilter()
  if set(physics.joint_names) != set(G1_JOINTS):
    raise ValueError("Unitree release and the target G1 MJCF joint sets disagree")
  order = [G1_JOINTS.index(name) for name in physics.joint_names]
  manifest = []
  buffers: dict[str, list[np.ndarray]] = {}
  names: list[str] = []
  ends: list[int] = []
  g1_sources = {path.stem: path for path in g1_dir.glob("*.csv")}
  with ZipFile(bvh_path) as bvh:
    source_bvhs = [name for name in bvh.namelist() if name.endswith(".bvh")]
    sources = {Path(name).stem: name for name in source_bvhs}
    if len(sources) != len(source_bvhs) or set(g1_sources) - sources.keys():
      raise ValueError("Duplicate BVH ID or G1 ID without a Ubisoft reference")
    for clip, member in sorted(sources.items()):
      match = CLIP_ID.fullmatch(clip)
      if match is None:
        raise ValueError(f"Unexpected Ubisoft clip ID: {clip}")
      category, subject = match.groups()
      name_reason = name_rejection(clip) or next(
        (f"name:{word}" for word in excluded if word.lower() in clip.lower()), "",
      )
      row = dict(clip_id=clip, subject=int(subject), category=category, bvh_member=member,
                 g1_source=g1_sources[clip].name if clip in g1_sources else "",
                 name_reason=name_reason, source_bvh_frames="", source_g1_frames="",
                 source_duration_s="", packed_frames=0, xy_correlation="", xy_alignment_deg="",
                 median_yaw_difference_deg="", status="rejected", reason="")
      manifest.append(row)
      if clip not in g1_sources or name_reason:
        row["reason"] = "missing_g1_reference" if clip not in g1_sources else name_reason
        continue
      bvh_joints, bvh_root = read_lafan_bvh(bvh.read(member))
      robot = np.loadtxt(g1_sources[clip], delimiter=",", ndmin=2)
      if robot.shape[1] != 36 or len(robot) < 2 or not np.isfinite(robot).all() or not np.allclose(
        np.linalg.norm(robot[:, 3:7], axis=1), 1, atol=2e-3,
      ):
        raise ValueError(f"Invalid Unitree pose columns for {clip}")
      row.update(source_bvh_frames=len(bvh_joints), source_g1_frames=len(robot))
      if abs(len(bvh_joints) - len(robot)) > 1:
        row["reason"] = "duration_mismatch_gt_one_frame"
        continue
      robot_root = Rotation.from_quat(robot[:, 3:7])
      metrics = pair_diagnostics(bvh_joints, bvh_root, robot[:, :3], robot_root)
      row.update(metrics)
      if metrics["xy_correlation"] < .95 or abs(metrics["xy_alignment_deg"]) > 5 or (
        metrics["median_yaw_difference_deg"] > 10
      ):
        row["reason"] = "root_frame_mismatch"
        continue
      common_seconds = (min(len(robot), len(bvh_joints)) - 1) / SOURCE_FPS
      out_times = np.arange(int(np.floor(FPS * common_seconds + 1e-6)) + 1) / FPS
      row["source_duration_s"] = common_seconds
      sample = resample_g1(robot[:, :3], robot_root, robot[:, 7:][:, order],
                           np.arange(len(robot)) / SOURCE_FPS, out_times)
      reason = physics.rejection(sample)
      if reason:
        row["reason"] = reason
        continue
      sample["smpl_frames"] = pack_smpl(bvh_joints, bvh_root, out_times)
      names.append(clip)
      ends.append((ends[-1] if ends else 0) + len(out_times))
      row.update(status="kept", packed_frames=len(out_times))
      for field, array in sample.items():
        buffers.setdefault(field, []).append(array)
  if not ends:
    raise ValueError("The LaFAN1 feasibility filters yielded no evaluable pairs")
  output.mkdir(parents=True)
  for field, entries in buffers.items():
    np.save(output / f"{field}.npy", np.concatenate(entries), allow_pickle=False)
  np.save(output / "motion_ends.npy", np.asarray(ends, dtype=np.int64), allow_pickle=False)
  for filename, payload in (("motion_names.json", names), ("joint_names.json", physics.joint_names)):
    (output / filename).write_text(json.dumps(payload) + "\n", encoding="utf-8")
  with (output / "lafan_filter_manifest.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=tuple(manifest[0]))
    writer.writeheader()
    writer.writerows(manifest)
  counts = Counter(row["reason"] or row["status"] for row in manifest)
  metadata = dict(raw_bvh_clips=len(manifest), provider_g1_clips=len(g1_sources),
                  retained=len(names), frames=ends[-1], fps=FPS, counts=dict(counts),
                  smpl_representation="pelvis-local SMPL24 joint order from BVH FK with wrist End Sites",
                  name_exclusions=excluded, body_frame="x-forward y-left z-up; Hips rest corrected")
  (output / "preprocessing.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
  print("LAFAN_DATASET_READY " + json.dumps(metadata), flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--bvh-zip", type=Path, required=True)
  parser.add_argument("--g1-dir", type=Path, required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--exclude-keyword", action="append", default=[])
  args = parser.parse_args()
  make_dataset(args.bvh_zip, args.g1_dir, args.output_dir, ["obstacles", *args.exclude_keyword])


if __name__ == "__main__":
  main()
