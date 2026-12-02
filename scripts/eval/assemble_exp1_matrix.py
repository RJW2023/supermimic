"""Assemble the formal four-condition Exp 1 matrix without replacing v1 inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from summarize_motion_tracking import describe, read_rows, write_csv

JOINT_ENCODERS = {"joint-motion": "motion", "joint-smpl": "smpl"}
SENSITIVITY = "smpl-only-3d"
PROTOCOL = {
  "seed": 42,
  "physics_dt_s": 0.005,
  "control_dt_s": 0.02,
  "history_length": 10,
  "reference_window": "offline_forward_window_clamped_to_clip",
}


def read_json(path):
  return json.loads(path.read_text(encoding="utf-8"))


def read_checkpoint_hashes(folder):
  names = {"actor.pt", "world_model.pt"}
  found = {}
  for line in (
    (folder / "checkpoint-files.sha256").read_text(encoding="utf-8").splitlines()
  ):
    value, filename = line.split(maxsplit=1)
    name = Path(filename.removeprefix("*")).name
    if name not in names or name in found or not re.fullmatch(r"[0-9a-f]{64}", value):
      raise ValueError(f"Invalid v2 checkpoint hashes in {folder}")
    found[name] = value
  if set(found) != names:
    raise ValueError(f"Expected actor and world-model hashes in {folder}")
  return found


def condition(folder, tag, clips, label, encoder, ori, context):
  run = read_json(folder / f"{label}.json")
  expected = dict(
    PROTOCOL,
    dataset=tag,
    label=label,
    encoder=encoder,
    smpl_ori_mode=ori,
    sim_ctx_dim=context,
    requested_clips=len(clips),
  )
  mismatches = [k for k, value in expected.items() if run.get(k) != value]
  if mismatches:
    raise ValueError(
      f"Inconsistent {tag}/{label} configuration in {folder}: {mismatches}"
    )
  rows = read_rows(folder / f"{label}.csv", label, tag, clips)
  if any(
    row["encoder"] != encoder or row["smpl_ori_mode"] != (ori or "") for row in rows
  ):
    raise ValueError(f"Unexpected encoder or orientation in {tag}/{label} rows")
  return rows, run


def baseline_conditions(folder, tag):
  clips = read_json(folder / "motion_names.json")
  if (
    not clips or len(clips) != len(set(clips)) or (tag == "smoke" and len(clips) != 91)
  ):
    raise ValueError(f"Invalid {tag} reference manifest in {folder}")
  motion = condition(folder, tag, clips, "g1-only", "motion", None, 33)
  smpl = condition(folder, tag, clips, "smpl-only-yaw", "smpl", "yaw", 33)
  sensitivity = condition(folder, tag, clips, SENSITIVITY, "smpl", "3d", 33)
  return clips, {"g1-only": motion, "smpl-only": smpl, SENSITIVITY: sensitivity}


def lengths(rows):
  return [(r["clip"], int(r["total_steps"]), r["category"]) for r in rows]


def aggregate(tag, label, rows):
  pooled = defaultdict(list)
  for row in rows:
    pooled[row["category"]].append(row)
  return [
    dict(dataset=tag, label=label, category=category, **describe(group))
    for category, group in sorted(pooled.items())
  ]


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument(
    "--smoke-v1", type=Path, required=True, help="Verified Smoke archive contents"
  )
  cli.add_argument(
    "--lafan-v1", type=Path, required=True, help="Verified LaFAN1 archive contents"
  )
  cli.add_argument("--smoke-joint", type=Path, required=True)
  cli.add_argument("--lafan-joint", type=Path, required=True)
  cli.add_argument(
    "--release", type=Path, required=True, help="Verified joint-release receipt"
  )
  cli.add_argument("--out", type=Path, required=True, help="New results directory")
  args = cli.parse_args()
  release = read_json(args.release)
  if release.get("tag") != "rl-project-assets-v2":
    raise ValueError("Formal matrix requires the rl-project-assets-v2 receipt")
  if not re.fullmatch(r"[0-9a-f]{64}", release.get("archive_sha256", "")):
    raise ValueError("Missing verified joint archive SHA-256")
  context, ori = release["sim_ctx_dim"], release["smpl_ori_mode"]
  if context not in (33, 36) or ori not in ("3d", "yaw"):
    raise ValueError("Unsupported joint configuration")
  formal, sensitivity, categories = {}, [], []
  datasets, ids = {}, {}
  for tag, v1_folder, joint_folder in (
    ("smoke", args.smoke_v1, args.smoke_joint),
    ("lafan", args.lafan_v1, args.lafan_joint),
  ):
    clips, cases = baseline_conditions(v1_folder, tag)
    if read_json(joint_folder / "motion_names.json") != clips:
      raise ValueError(f"The joint {tag} clip manifest changed")
    if read_checkpoint_hashes(joint_folder) != release["checkpoint_files"]:
      raise ValueError(f"The joint {tag} evaluator's checkpoint hashes differ")
    for label, enc in JOINT_ENCODERS.items():
      cases[label] = condition(
        joint_folder, tag, clips, label, enc, ori if enc == "smpl" else None, context
      )
    if any(lengths(rows) != lengths(cases["g1-only"][0]) for rows, _ in cases.values()):
      raise ValueError(f"Reference lengths or categories differ within {tag}")
    datasets[tag] = {}
    ids[tag] = len(clips)
    formal[tag] = []
    for label, (rows, run) in cases.items():
      if label == SENSITIVITY:
        sensitivity.extend(rows)
        continue
      data = [dict(row, label=label) for row in rows]
      formal[tag].extend(data)
      categories.extend(aggregate(tag, label, data))
      datasets[tag][label] = dict(
        **describe(data),
        statuses=dict(Counter(r["status"] for r in data)),
        checkpoint_run=run,
        source_label=run["label"],
      )

  if len(sensitivity) != sum(ids.values()) or any(
    len(formal[tag]) != 4 * count for tag, count in ids.items()
  ):
    raise RuntimeError("Formal primary or separate sensitivity coverage is incomplete")
  primary_rows = sum(len(rows) for rows in formal.values())
  args.out.mkdir(parents=True, exist_ok=False)
  for tag, rows in formal.items():
    write_csv(args.out / f"exp1_{tag}_per_clip.csv", rows)
  write_csv(args.out / "exp1_category_breakdown.csv", categories)
  write_csv(args.out / "exp1_smpl_3d_sensitivity.csv", sensitivity)
  artifacts = {
    p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for p in sorted(args.out.glob("*.csv"))
  }
  report = dict(
    release=release,
    clip_counts=ids,
    primary_rows=primary_rows,
    sensitivity_rows=len(sensitivity),
    statuses=datasets,
    error_aggregation="unweighted mean of per-clip metrics over clips with measured steps",
    artifact_sha256_line_endings="LF",
    artifact_sha256=artifacts,
  )
  (args.out / "exp1_summary.json").write_text(
    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
  )
  print(
    f"EXP1_FORMAL_VERIFIED primary_rows={primary_rows} sensitivity_rows={len(sensitivity)}"
  )


if __name__ == "__main__":
  main()
