"""Join the verified Fig. 3(a) LaFAN1 rollouts with the team's full BONES-SEED summaries."""

from __future__ import annotations

import argparse
import csv
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np

POLICIES = ("imitate-sonic-g1", "imitate-sonic-smpl", "sonic-g1", "sonic-smpl")
TEAM_LABELS = {
  "acp-g1": POLICIES[0],
  "acp-smpl": POLICIES[1],
  **{name: name for name in POLICIES[2:]},
}
RETURN_SCALE = 5.0 * 0.02
COUNTS = (
  "failed_clips",
  "total_clips",
  "played_control_steps",
  "reference_control_steps",
)
MEANS = (
  "mean_normalized_return",
  "mean_episode_reward",
  "frame_weighted_normalized_return",
)


def read_csv(path: Path) -> list[dict]:
  with path.open(encoding="utf-8", newline="") as stream:
    return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
  temporary = path.with_suffix(".csv.tmp")
  with temporary.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  temporary.replace(path)


def sha256(path: Path) -> str:
  with path.open("rb") as stream:
    return file_digest(stream, "sha256").hexdigest()


def read_rollouts(
  path: Path, names: list[str], lengths: np.ndarray, categories: dict[str, str]
) -> list[dict]:
  policy = path.stem
  native_log = path.with_suffix(".log").read_text(encoding="utf-8", errors="replace")
  if "broadphase overflow" in native_log or "narrowphase overflow" in native_log:
    raise ValueError(f"Contact allocation overflow in the official rollout log for {policy}")
  with np.load(path, allow_pickle=False) as archive:
    ids = archive["indices"]
    metadata = json.loads(archive["metadata"].item())
    if not np.array_equal(ids, np.arange(len(names))) or not np.array_equal(
      archive["lengths"], lengths
    ):
      raise ValueError(f"{policy} does not cover all frozen LaFAN1 clips")
    if (
      metadata["policy"],
      metadata["seed"],
      metadata["step_dt"],
      metadata["maximum_reward_rate"],
      metadata["foot_friction"],
    ) != (policy, 0, 0.02, 5.0, 1.0):
      raise ValueError(f"Unexpected Fig. 3(a) metadata for {policy}")
    played, failed, rewards = (
      archive[key][ids] for key in ("played_steps", "failed", "return_sum")
    )
    if (
      np.any((played < 1) | (played > lengths) | ((played < lengths) & ~failed))
      or not np.isfinite(rewards).all()
    ):
      raise ValueError(f"Missing or invalid native rollout rows for {policy}")
  return [
    {
      "policy": policy,
      "clip": name,
      "category": categories[name],
      "failed": int(fail),
      "played_control_steps": int(steps),
      "reference_control_steps": int(total),
      "episode_reward": float(reward),
      "normalized_return": float(reward / (RETURN_SCALE * total)),
    }
    for name, fail, steps, total, reward in zip(
      names, failed, played, lengths, rewards, strict=True
    )
  ]


def aggregate(rows: list[dict]) -> dict:
  rewards = [row["episode_reward"] for row in rows]
  frames = sum(row["reference_control_steps"] for row in rows)
  return {
    "mean_normalized_return": sum(row["normalized_return"] for row in rows) / len(rows),
    "mean_episode_reward": sum(rewards) / len(rows),
    "frame_weighted_normalized_return": sum(rewards) / (RETURN_SCALE * frames),
    "failed_clips": sum(row["failed"] for row in rows),
    "total_clips": len(rows),
    "played_control_steps": sum(row["played_control_steps"] for row in rows),
    "reference_control_steps": frames,
  }


def team_bones(paths: tuple[Path, ...]) -> list[dict]:
  results = []
  for path in paths:
    for row in read_csv(path):
      step = row.get("checkpoint_step")
      record = {
        "policy": TEAM_LABELS[row["policy"]],
        "checkpoint_step": int(step) if step else None,
        **{key: int(row[key]) for key in COUNTS},
        **{key: float(row[key]) for key in MEANS},
      }
      if (
        record["total_clips"] != 129484
        or not all(np.isfinite(record[key]) for key in MEANS)
        or not 0 <= record["failed_clips"] <= record["total_clips"]
        or not 0 < record["played_control_steps"] <= record["reference_control_steps"]
      ):
        raise ValueError(f"Invalid full BONES-SEED record in {path.name}")
      results.append(record)
  expected = {
    (policy, step) for policy in POLICIES[:2] for step in (20000, 40000, 70000)
  }
  expected.update((policy, None) for policy in POLICIES[2:])
  if (
    len(results) != len(expected)
    or {(r["policy"], r["checkpoint_step"]) for r in results} != expected
  ):
    raise ValueError("Missing or duplicate BONES-SEED baseline or checkpoint")
  if len({r["reference_control_steps"] for r in results}) != 1:
    raise ValueError("BONES-SEED compared different reference lengths")
  return results


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--rollouts", required=True, type=Path)
  p.add_argument("--lafan", required=True, type=Path)
  p.add_argument("--bones-summaries", required=True, type=Path)
  p.add_argument("--output", required=True, type=Path)
  args = p.parse_args()
  names = json.loads((args.lafan / "motion_names.json").read_bytes())
  lengths = np.diff(
    np.load(args.lafan / "motion_ends.npy", allow_pickle=False), prepend=0
  )
  rows = [
    r
    for r in read_csv(args.lafan / "lafan_filter_manifest.csv")
    if r["status"] == "kept"
  ]
  frames_by_name = {r["clip_id"]: int(r["packed_frames"]) for r in rows}
  categories = {r["clip_id"]: r["category"] for r in rows}
  if (
    len(names) != 38
    or len(rows) != len(names)
    or len(set(names)) != len(names)
    or (int(lengths.sum()) != 420398)
    or dict(zip(names, lengths, strict=True)) != frames_by_name
  ):
    raise ValueError(
      "The frozen 38-clip LaFAN1 manifest does not match the packed index"
    )
  nas = [args.rollouts / f"{policy}.npz" for policy in POLICIES]
  matrix = [
    row for archive in nas for row in read_rollouts(archive, names, lengths, categories)
  ]
  domains = [
    {"policy": policy, **aggregate([r for r in matrix if r["policy"] == policy])}
    for policy in POLICIES
  ]
  native = {row["policy"]: row for row in read_csv(args.rollouts / "summary.csv")}
  if set(native) != set(POLICIES) or any(
    not np.isclose(row[key], float(native[row["policy"]][key]), rtol=1e-10)
    for row in domains
    for key in COUNTS + MEANS
  ):
    raise ValueError("Assembled rollouts differ from the official summarize.py output")
  category_rows = [
    {
      "policy": policy,
      "category": category,
      **aggregate(
        [
          row
          for row in matrix
          if row["policy"] == policy and row["category"] == category
        ]
      ),
    }
    for policy in POLICIES
    for category in sorted(set(categories.values()))
  ]
  id_paths = tuple(
    args.bones_summaries / name
    for name in (
      "imitate_sonic_bones_seed_summary.csv",
      "sonic_public_bones_seed_summary.csv",
    )
  )
  id_runs = team_bones(id_paths)
  public_summary = {
    "protocol": {
      "control_rate_hz": 50,
      "first_reference_frame": True,
      "seed": 0,
      "foot_friction": 1.0,
      "maximum_reward_rate": 5.0,
      "domain_randomization": False,
    },
    "dataset": "lafan1_ood",
    "evaluated_clips": len(names),
    "results": domains,
    "rollout_sha256": {path.name: sha256(path) for path in nas},
  }
  combined = {
    "protocol": public_summary["protocol"],
    "bones_seed_id": {
      "source": "team full-corpus results/fig3a",
      "evaluated_clips": 129484,
      "source_sha256": {path.name: sha256(path) for path in id_paths},
      "results": id_runs,
    },
    "lafan1_ood": public_summary,
  }
  args.output.mkdir(parents=True, exist_ok=True)
  for suffix, data in (
    ("summary", domains),
    ("per_clip", matrix),
    ("category", category_rows),
  ):
    write_csv(args.output / f"exp1_fig3a_lafan_{suffix}.csv", data)
  for name, data in (("lafan_summary", public_summary), ("id_ood_summary", combined)):
    (args.output / f"exp1_fig3a_{name}.json").write_text(
      json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
  print("EXP1_FIG3A_VERIFIED", len(matrix), len(category_rows), flush=True)


if __name__ == "__main__":
  main()
