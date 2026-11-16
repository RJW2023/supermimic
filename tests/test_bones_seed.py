import csv
import io
import tarfile

import joblib
import numpy as np

from supermimic.scripts.prepare_bones_seed import (
  FPS,
  FeasibilityFilter,
  prepare,
)


def _write_g1_archive(path, heights):
  names = FeasibilityFilter().joint_names
  columns = [
    "Frame",
    *[f"root_translate{axis}" for axis in "XYZ"],
    *[f"root_rotate{axis}" for axis in "XYZ"],
    *[f"{joint}_dof" for joint in names],
  ]
  with tarfile.open(path, "w:gz") as tar:
    for name, height_cm in heights.items():
      stream = io.StringIO()
      writer = csv.writer(stream)
      writer.writerow(columns)
      writer.writerows(
        [frame, 0, 0, height_cm, 0, 0, 0, *([0] * len(names))] for frame in range(120)
      )
      content = stream.getvalue().encode()
      member = tarfile.TarInfo(f"g1/csv/001/{name}.csv")
      member.size = len(content)
      tar.addfile(member, io.BytesIO(content))


def test_g1_csv_archive_filter(tmp_path):
  archive = tmp_path / "g1.tar.gz"
  _write_g1_archive(
    archive, {"walk": 79, "chair_pose": 79, "raised": 120, "sunken": 25, "floating": 84}
  )
  packed = tmp_path / "packed"
  prepare(archive, None, packed, csv_fps=120, workers=1)
  with (packed / "manifest.csv").open() as file:
    verdicts = {r["clip_id"]: r["filter_reason"] for r in csv.DictReader(file)}
  assert verdicts == {
    "walk": "",
    "chair_pose": "name:chair",
    "raised": "elevated_support",
    "sunken": "ground_penetration",
    "floating": "floating_feet",
  }
  assert np.load(packed / "motion_ends.npy").tolist() == [FPS]
  np.testing.assert_allclose(np.load(packed / "root_pos_w.npy")[:, 2], 0.79)


def test_missing_smpl_keeps_pairing_required_in_later_batches(tmp_path):
  archive = tmp_path / "g1.tar.gz"
  _write_g1_archive(archive, {f"walk_{i}": 79 for i in range(5)})
  smpl_archive = tmp_path / "smpl.tar"
  joints = np.zeros((FPS, 24, 3), dtype=np.float32)
  joints[:, 15, 2] = 0.6
  stream = io.BytesIO()
  joblib.dump(
    {"fps": FPS, "pose_aa": np.zeros((FPS, 72)), "smpl_joints": joints}, stream
  )
  member = tarfile.TarInfo("smpl_filtered/walk_4.pkl")
  member.size = stream.tell()
  stream.seek(0)
  with tarfile.open(smpl_archive, "w") as tar:
    tar.addfile(member, stream)

  cached = tmp_path / "cached_smpl.tar"
  cached.write_bytes(smpl_archive.read_bytes())
  packed = tmp_path / "packed"
  prepare(
    archive, smpl_archive, packed, csv_fps=120, workers=1, smpl_archive_cache=cached
  )
  with (packed / "manifest.csv").open() as file:
    rows = list(csv.DictReader(file))
    status = {r["clip_id"]: r["status"] for r in rows}
  assert status == {f"walk_{i}": "missing_smpl" for i in range(4)} | {
    "walk_4": "packed"
  }
  assert np.load(packed / "motion_ends.npy").tolist() == [FPS]
  assert np.load(packed / "smpl_frames.npy").shape == (FPS, 76)
  assert rows[-1]["smpl_source"].startswith(str(smpl_archive))
