"""Evaluate each trained Exp 3 checkpoint with both Fig. 3(a) encoder entries."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from fig3a.summarize import summarize
from run_exp3_loss_ablation import ARMS, OVERFLOW_DIAGNOSTICS, sha256, write_csv

POLICIES = ("imitate-sonic-g1", "imitate-sonic-smpl")


def load_training(root: Path) -> tuple[dict, dict]:
  receipts = {}
  with (root / "exp3_train_speed_1xh100.csv").open(
    encoding="utf-8", newline=""
  ) as stream:
    speeds = {row["arm"]: row for row in csv.DictReader(stream)}
  if set(speeds) != set(ARMS):
    raise ValueError("All four same-device training speed records are required")
  common = (
    "hardware",
    "seed",
    "iterations",
    "num_envs",
    "wm_batch_size",
    "policy_batch_size",
    "njmax",
    "training_data",
  )
  for arm, weights in ARMS.items():
    receipt = json.loads((root / arm / "training_receipt.json").read_bytes())
    current = (
      receipt["arm"],
      tuple(receipt["weights"][key] for key in ("reconstruction", "latent", "cycle")),
    )
    if current != (arm, weights) or "H100" not in receipt["hardware"]:
      raise ValueError(f"Training protocol changed for {arm}")
    if receipts and any(receipt.get(key) != receipts["full"].get(key) for key in common):
      raise ValueError(f"Training controls changed for {arm}")
    checkpoint = Path(receipt["checkpoint"])
    for name, checksum in receipt["files_sha256"].items():
      if sha256(checkpoint / name) != checksum:
        raise ValueError(f"The {arm} checkpoint changed: {name}")
    for key, value in receipt["speed"].items():
      if speeds[arm][key] != str(value):
        raise ValueError(f"Training speed receipt differs for {arm}: {key}")
    receipts[arm] = receipt
  return receipts, speeds


def evaluate(args) -> None:
  training, speeds = load_training(args.training)
  datasets = {
    "bones_seed_id": (args.bones, 129484, 47236406),
    "lafan1_ood": (args.lafan, 38, 420398),
  }
  runner = Path(__file__).with_name("fig3a") / "evaluate.py"
  rows = []
  dataset_indices = {}
  rollout_hashes = {}
  for domain, (dataset, count, frames) in datasets.items():
    ends = np.load(dataset / "motion_ends.npy", allow_pickle=False)
    packed_names = json.loads((dataset / "motion_names.json").read_bytes())
    if (
      len(ends) != count
      or len(set(packed_names)) != count
      or int(ends[-1]) != frames
      or np.any(np.diff(ends, prepend=0) <= 0)
    ):
      raise ValueError(
        f"The formal {domain} dataset does not have the expected clip index"
      )
    dataset_indices[domain] = {
      name: sha256(dataset / name) for name in ("motion_ends.npy", "motion_names.json")
    }
    for arm, receipt in training.items():
      directory = args.output / domain / arm
      directory.mkdir(parents=True, exist_ok=True)
      for policy in POLICIES:
        result = directory / f"{policy}.npz"
        native_log = result.with_suffix(".log")
        if native_log.exists() and any(
          token in native_log.read_text(errors="replace").lower()
          for token in OVERFLOW_DIAGNOSTICS
        ):
          raise ValueError(
            f"Contact allocation overflow in a previous run: {native_log}"
          )
        command = [
          sys.executable,
          "-B",
          "-u",
          str(runner),
          policy,
          "--dataset",
          str(dataset),
          "--checkpoint",
          receipt["checkpoint"],
          "--output",
          str(directory),
          "--num-envs",
          str(args.num_envs),
          "--nconmax",
          str(args.nconmax),
          "--njmax",
          str(args.njmax),
          "--device",
          args.device,
        ]
        with native_log.open("a", encoding="utf-8", buffering=1) as log:
          with subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
          ) as process:
            for line in process.stdout:
              log.write(line)
              print(line, end="", flush=True)
              if any(token in line.lower() for token in OVERFLOW_DIAGNOSTICS):
                process.terminate()
                raise RuntimeError(
                  f"Contact allocation overflow in {domain}/{arm}/{policy}"
                )
            if process.wait() != 0:
              raise subprocess.CalledProcessError(process.returncode, command)
        rollout_hashes[f"{domain}/{arm}/{policy}"] = sha256(result)
      summarize(directory)
      result = json.loads((directory / "summary.json").read_bytes())
      if result["evaluated_clips"] != count or [
        row["policy"] for row in result["results"]
      ] != list(POLICIES):
        raise ValueError(f"Evaluation of {arm} is incomplete on {domain}")
      timing = {
        key: float(speeds[arm][key])
        for key in ("iter_per_s", "ms_per_iter", "wall_clock_min", "speed_ratio")
      }
      if not all(np.isfinite(value) and value > 0 for value in timing.values()):
        raise ValueError(f"The {arm} training speed contains an invalid result")
      rows.extend(
        {"domain": domain, "arm": arm, **metrics, **timing}
        for metrics in result["results"]
      )
  if len(rows) != 16:
    raise ValueError("Expected four arms, two encoders and two complete domains")
  write_csv(args.output / "exp3_loss_ablation.csv", rows)
  meta = {
    "results": rows,
    "training_arm_weights": {arm: proof["weights"] for arm, proof in training.items()},
    "training_hardware": training["full"]["hardware"],
    "training_iterations": training["full"]["iterations"],
    "training_njmax": training["full"].get("njmax"),
    "training_controls": {
      name: training["full"][name]
      for name in ("seed", "num_envs", "wm_batch_size", "policy_batch_size")
    },
    "training_checkpoint_sha256": {
      arm: proof["files_sha256"] for arm, proof in training.items()
    },
    "evaluation_nconmax": args.nconmax,
    "evaluation_njmax": args.njmax,
    "evaluation_num_envs": args.num_envs,
    "dataset_indices_sha256": dataset_indices,
    "rollout_sha256": rollout_hashes,
  }
  (args.output / "exp3_loss_ablation.json").write_text(
    json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8"
  )
  print("EXP3_FIG3A_COMPLETE", len(rows), flush=True)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  for name in ("training", "bones", "lafan", "output"):
    p.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
  p.add_argument("--num-envs", type=int, default=2048)
  p.add_argument("--nconmax", type=int, default=128)
  p.add_argument("--njmax", type=int, default=1024)
  p.add_argument("--device", default="cuda:0")
  args = p.parse_args()
  if min(args.num_envs, args.nconmax, args.njmax) < 1:
    p.error("The environment count and contact and constraint allocations must be positive")
  evaluate(args)


if __name__ == "__main__":
  main()
