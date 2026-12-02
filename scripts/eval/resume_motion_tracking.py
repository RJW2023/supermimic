"""Plan a missing-clip run or assemble verified motion-tracking shards."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from summarize_motion_tracking import METRICS, read_rows, write_csv

FIELDS = (
  "label",
  "encoder",
  "dataset",
  "smpl_ori_mode",
  "clip",
  "category",
  "completion",
  "status",
  "survived_steps",
  "total_steps",
  "scored_steps",
  "norm_length",
  *METRICS,
)


def read_shard(path, label, dataset, expected):
  raw = path.read_bytes()
  committed = raw
  # The evaluator flushes one newline-terminated record at a time.
  if path.suffix == ".partial" and not raw.endswith(b"\n"):
    committed = raw[: raw.rfind(b"\n") + 1]
  text = committed.decode("utf-8")
  reader = csv.DictReader(io.StringIO(text, newline=""), strict=True)
  if text and reader.fieldnames != list(FIELDS):
    raise ValueError(f"Invalid tracking columns in {path}")
  rows = list(reader)
  clips = [row.get("clip") for row in rows]
  prefix = list(expected)[: len(rows)]
  if clips != prefix:
    raise ValueError(f"Unexpected, duplicate or reordered clips in {path}")
  if committed == raw:
    # Use the same outcome and finite-value rules as the main summarizer.
    rows = read_rows(path, label, dataset, prefix)
  elif rows:
    with TemporaryDirectory() as scratch:
      prefix_path = Path(scratch) / path.name
      prefix_path.write_bytes(committed)
      rows = read_rows(prefix_path, label, dataset, prefix)
  for row in rows:
    if (
      None in row
      or None in row.values()
      or int(row["total_steps"]) != expected[row["clip"]]
    ):
      raise ValueError(f"Invalid record or reference length in {path}: {row['clip']}")
  record = dict(
    path=str(path),
    sha256=hashlib.sha256(raw).hexdigest(),
    rows=len(rows),
    trailing_bytes_discarded=len(raw) - len(committed),
  )
  return rows, record


def read_clip_lengths(directory):
  clips = json.loads((directory / "motion_names.json").read_text(encoding="utf-8"))
  ends = np.load(directory / "motion_ends.npy", allow_pickle=False).tolist()
  lengths = dict(
    zip(
      clips,
      (b - a - 1 for a, b in zip([0, *ends[:-1]], ends, strict=True)),
      strict=True,
    )
  )
  if not lengths or len(lengths) != len(clips) or min(lengths.values()) <= 0:
    raise ValueError("Invalid packed motion names or reference boundaries")
  return lengths


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--motion-file", type=Path, required=True)
  parser.add_argument("--dataset-tag", choices=("smoke", "lafan"), required=True)
  parser.add_argument("--label", required=True)
  parser.add_argument(
    "--shard",
    type=Path,
    action="append",
    required=True,
    help="Ordered CSV or CSV.partial from the original run and its continuation(s)",
  )
  parser.add_argument(
    "--merge-dir", type=Path, help="New destination for a fully verified condition"
  )
  args = parser.parse_args()
  if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", args.label):
    parser.error("--label must contain only letters, digits and hyphens")
  expected = read_clip_lengths(args.motion_file)
  remaining = expected.copy()
  records, saved = [], []
  config = None
  for path in args.shard:
    run = json.loads((path.parent / f"{args.label}.json").read_text(encoding="utf-8"))
    if run["dataset"] != args.dataset_tag or run["label"] != args.label:
      raise ValueError(f"Shard belongs to a different condition: {path}")
    requested = int(run.pop("requested_clips"))
    if config is not None and run != config:
      raise ValueError(
        f"Shard differs in seed, checkpoint, simulator or evaluation settings: {path}"
      )
    config = run
    rows, receipt = read_shard(path, args.label, args.dataset_tag, remaining)
    if len(rows) > requested or (path.suffix == ".csv" and len(rows) != requested):
      raise ValueError(f"Unexpected number of rows for {path}")
    records.append(receipt)
    saved.extend(rows)
    for row in rows:
      del remaining[row["clip"]]
  plan = dict(
    label=args.label,
    dataset=args.dataset_tag,
    expected=len(expected),
    preserved=len(saved),
    missing=list(remaining),
    sources=records,
  )
  print(json.dumps(plan, indent=2), flush=True)
  if args.merge_dir is not None:
    if remaining:
      raise ValueError("Complete the missing clips before assembling the condition")
    args.merge_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.merge_dir / f"{args.label}.csv", saved)
    (args.merge_dir / f"{args.label}.json").write_text(
      json.dumps(dict(config, requested_clips=len(expected)), indent=2) + "\n",
      encoding="utf-8",
    )
    (args.merge_dir / f"{args.label}.receipt.json").write_text(
      json.dumps(plan, indent=2) + "\n",
      encoding="utf-8",
    )


if __name__ == "__main__":
  main()
