"""Build a locally reproducible, feasibility-filtered slice of paired BONES-SEED."""

from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

FIELDS = (
  "joint_pos",
  "joint_vel",
  "root_ang_vel_w",
  "root_lin_vel_w",
  "root_pos_w",
  "root_quat_w",
  "smpl_frames",
)


def sha256(path: Path) -> str:
  with path.open("rb") as stream:
    return file_digest(stream, "sha256").hexdigest()


def stage(args) -> None:
  if args.output.exists():
    raise FileExistsError(args.output)
  receipt = json.loads(args.filter_receipt.read_bytes())
  for path, key in (
    (args.raw / "motion_names.json", "input_names_sha256"),
    (args.raw / "motion_ends.npy", "input_motion_ends_sha256"),
    (args.mask, "feasible_mask_sha256"),
  ):
    if sha256(path) != receipt[key]:
      raise ValueError(f"Feasibility filter lineage differs for {path.name}")

  names = json.loads((args.raw / "motion_names.json").read_bytes())
  encoded = np.fromfile(args.mask, dtype=np.uint8)
  eligible = np.unpackbits(encoded, count=len(names), bitorder="little").astype(bool)
  if len(names) != receipt["raw_clips"] or eligible.sum() != receipt["feasible_clips"]:
    raise ValueError("Feasibility mask does not describe the pinned raw corpus")
  passed = {name for name, include in zip(names, eligible, strict=True) if include}

  paired_names = json.loads((args.paired / "motion_names.json").read_bytes())
  ends = np.load(args.paired / "motion_ends.npy", allow_pickle=False)
  starts = np.r_[0, ends[:-1]]
  if len(ends) != len(set(paired_names)) or np.any(ends <= starts):
    raise ValueError("Invalid paired motion index")
  selected = [
    (int(start), int(end), name)
    for start, end, name in zip(starts, ends, paired_names, strict=True)
    if name in passed and end - start > 32
  ]
  if len(selected) < 2:
    raise ValueError("Insufficient feasible references in the paired source")
  lengths = np.asarray([end - start for start, end, _ in selected], dtype=np.int64)
  output_ends = lengths.cumsum()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with TemporaryDirectory(dir=args.output.parent, prefix=".bones-slice-") as temporary:
    output = Path(temporary) / "packed"
    output.mkdir()
    (output / "joint_names.json").write_bytes(
      (args.paired / "joint_names.json").read_bytes()
    )
    (output / "motion_names.json").write_text(
      json.dumps([name for _, _, name in selected]) + "\n", encoding="utf-8"
    )
    np.save(output / "motion_ends.npy", output_ends, allow_pickle=False)
    for field in FIELDS:
      source = np.load(args.paired / f"{field}.npy", mmap_mode="r", allow_pickle=False)
      if len(source) != ends[-1] or (
        field == "smpl_frames"
        and (source.shape[1:] != (76,) or source.dtype != np.float16)
      ):
        raise ValueError(f"Invalid paired source array {field}")
      np.save(
        output / f"{field}.npy",
        np.concatenate([source[start:end] for start, end, _ in selected]),
        allow_pickle=False,
      )
    manifest = {
      "selection": "Local paired validation split intersected with the pinned G1 feasibility mask; no LaFAN1 clips",
      "source_paired_clips": len(paired_names),
      "source_mask_feasible_clips": int(eligible.sum()),
      "filter_receipt_sha256": sha256(args.filter_receipt),
      "source_pair_manifest_sha256": sha256(args.paired.parent / "manifest.json"),
      "clips": len(selected),
      "frames": int(output_ends[-1]),
      "fps": 50,
      "sha256": {path.name: sha256(path) for path in sorted(output.iterdir())},
    }
    (output / "manifest.json").write_text(
      json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    output.rename(args.output)
  print("BONES_FILTERED_SLICE_READY", manifest["clips"], manifest["frames"], flush=True)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  for name in ("raw", "paired", "mask", "filter-receipt", "output"):
    parser.add_argument(f"--{name}", required=True, type=Path)
  stage(parser.parse_args())


if __name__ == "__main__":
  main()
