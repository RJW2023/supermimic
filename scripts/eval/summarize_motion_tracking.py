"""Verify and aggregate matching per-clip results from role B workers."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


METRICS = (
  "global_mpbpe_mm", "local_mpbpe_mm", "body_ori_err_rad", "mpjae_rad",
  "mean_tracking_reward",
)


def read_rows(path: Path, label: str, dataset: str, clips: list[str]) -> list[dict]:
  with path.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
  if [row["clip"] for row in rows] != clips:
    raise ValueError(f"{path.name} has missing, duplicate, or reordered clips")
  for row in rows:
    if row["label"] != label or row["dataset"] != dataset:
      raise ValueError(f"Wrong condition in {path.name}")
    completed = int(row["completion"])
    survived, total, scored = (int(row[k]) for k in ("survived_steps", "total_steps", "scored_steps"))
    if not 0 <= survived <= scored <= min(survived + 1, total) or total < 1:
      raise ValueError(f"Invalid step counters for {row['clip']} in {path.name}")
    if completed != int(survived == total) or completed != int(row["status"] == "complete"):
      raise ValueError(f"Invalid completion for {row['clip']} in {path.name}")
    if not math.isclose(float(row["norm_length"]), survived / total):
      raise ValueError(f"Invalid length fraction for {row['clip']} in {path.name}")
    for name in METRICS:
      value = row[name]
      if (scored == 0 and value) or (scored > 0 and (not value or not math.isfinite(float(value)))):
        raise ValueError(f"Invalid {name} for {row['clip']} in {path.name}")
  return rows


def describe(rows: list[dict]) -> dict:
  measured = [row for row in rows if int(row["scored_steps"]) > 0]
  return {
    "clips": len(rows),
    "completed_clips": sum(int(row["completion"]) for row in rows),
    "completion_rate": mean(int(row["completion"]) for row in rows),
    "mean_norm_length": mean(float(row["norm_length"]) for row in rows),
    "scored_clips": len(measured),
    "scored_steps": sum(int(row["scored_steps"]) for row in rows),
    **{name: mean(float(row[name]) for row in measured) if measured else None for name in METRICS},
  }


def write_csv(path: Path, rows: list[dict]) -> None:
  with path.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--motion-file", type=Path, required=True)
  parser.add_argument("--dataset-tag", choices=("smoke", "lafan"), required=True)
  parser.add_argument("--results-dir", type=Path, required=True)
  parser.add_argument("--labels", nargs="+", required=True)
  args = parser.parse_args()
  clips = json.loads((args.motion_file / "motion_names.json").read_text(encoding="utf-8"))
  if not clips or len(set(clips)) != len(clips) or len(set(args.labels)) != len(args.labels):
    raise ValueError("Expected unique, nonempty clip and condition lists")
  if args.dataset_tag == "smoke" and len(clips) != 91:
    raise ValueError("Expected the full 91-clip Smoke dataset")

  rows_by_label = {
    label: read_rows(args.results_dir / f"{label}.csv", label, args.dataset_tag, clips)
    for label in args.labels
  }
  totals = {
    tuple((row["clip"], row["total_steps"], row["category"]) for row in rows)
    for rows in rows_by_label.values()
  }
  if len(totals) != 1:
    raise ValueError("Conditions disagree about the clip lengths or categories")
  category_rows = []
  conditions = {}
  for label, rows in rows_by_label.items():
    conditions[label] = {
      **describe(rows),
      "statuses": dict(Counter(row["status"] for row in rows)),
      "run": json.loads((args.results_dir / f"{label}.json").read_text(encoding="utf-8")),
    }
    groups = defaultdict(list)
    for row in rows:
      groups[row["category"]].append(row)
    for category, group in sorted(groups.items()):
      category_rows.append({"dataset": args.dataset_tag, "label": label, "category": category,
                            **describe(group)})

  summary = {
    "dataset": args.dataset_tag,
    "unique_clips": len(clips),
    "error_aggregation": "unweighted mean of per-clip metrics over clips with measured steps",
    "conditions": conditions,
  }
  write_csv(args.results_dir / f"exp1_{args.dataset_tag}_per_clip.csv",
            [row for rows in rows_by_label.values() for row in rows])
  write_csv(args.results_dir / "exp1_category_breakdown.csv", category_rows)
  payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
  summary_path = args.results_dir / "exp1_summary.json"
  summary_path.write_text(payload, encoding="utf-8")
  print("EVAL_SUMMARY " + json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
  main()
