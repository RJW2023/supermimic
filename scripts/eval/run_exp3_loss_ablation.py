"""Train the four matched SonicAuxLoss arms serially on one H100."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque
from hashlib import file_digest
from pathlib import Path

ARMS = {
  "full": (0.01, 1.0, 1.0),
  "wo_cycle": (0.01, 1.0, 0.0),
  "latent_only": (0.0, 1.0, 0.0),
  "no_align": (0.0, 0.0, 0.0),
}
TIMING_NAMES = {
  "Collection time": "collection_s",
  "WM Learning time": "wm_learning_s",
  "Policy Learning time": "policy_learning_s",
}
AUXILIARY_LOSSES = (
  "g1_recon_loss",
  "g1_smpl_latent_loss",
  "reencoded_smpl_g1_latent_loss",
)
METRIC_NAMES = (*AUXILIARY_LOSSES, "sonic_aux_loss", "Mean reward", "Mean episode length")
LOG_INTERVAL = 100
TASK = "SuperMimic-GenCoord-G1"
OVERFLOW_DIAGNOSTICS = ("broadphase overflow", "narrowphase overflow", "nefc overflow")


def sha256(path: Path) -> str:
  with path.open("rb") as stream:
    return file_digest(stream, "sha256").hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
  temporary = path.with_suffix(".csv.tmp")
  with temporary.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  temporary.replace(path)


def parse_log(log: Path, arm: str, steps: int, num_envs: int) -> list[dict]:
  required_losses = {
    name for name, weight in zip(AUXILIARY_LOSSES, ARMS[arm], strict=True) if weight > 0
  }
  if required_losses:
    required_losses.add("sonic_aux_loss")

  by_index = {}
  for line in log.read_text(encoding="utf-8").splitlines():
    match = re.search(r"Learning iteration (\d+)/\d+", line)
    if match:
      index = int(match[1])
      if index in by_index:
        raise ValueError(f"Repeated training log index {index} in {log}")
      by_index[index] = {}
      continue
    key, separator, value = line.strip().partition(":")
    key = key.removeprefix("Policy/")
    if by_index and separator and key in (*TIMING_NAMES, *METRIC_NAMES, "Total steps"):
      current = next(reversed(by_index.values()))
      current[key] = float(value.strip().removesuffix("s"))
  final_index = (steps - 1) // LOG_INTERVAL
  if list(by_index) != list(range(final_index + 1)):
    raise ValueError(f"The native training log does not cover all {steps} iterations")
  if int(by_index[final_index]["Total steps"]) != steps * num_envs:
    raise ValueError("The native training log contains the wrong transition count")
  rows = []
  last_end = 0
  for index, metrics in by_index.items():
    end = steps if index == final_index else index * LOG_INTERVAL + 1
    timing = {field: metrics[key] for key, field in TIMING_NAMES.items()}
    if any(not math.isfinite(value) or value < 0 for value in timing.values()):
      raise ValueError("The native training log contains an invalid timing")
    if timing["policy_learning_s"] > 0 and (missing := required_losses - metrics.keys()):
      raise ValueError(
        f"{log} is missing active losses at log index {index}: {', '.join(sorted(missing))}"
      )
    values = {key: metrics.get(key) for key in METRIC_NAMES}
    if any(value is not None and not math.isfinite(value) for value in values.values()):
      raise ValueError("The native training log contains a nonfinite loss or reward")
    rows.append(
      {
        "arm": arm,
        "iterations_start": last_end,
        "iterations_end": end,
        "environment_steps": int(metrics["Total steps"]),
        **timing,
        **values,
      }
    )
    last_end = end
  return rows


def run_arm(args, name: str, hardware: str, data: dict) -> tuple[dict, list[dict]]:
  weights = ARMS[name]
  group = args.output / name
  group.mkdir(exist_ok=True)
  receipt_file = group / "training_receipt.json"
  design = {
    "arm": name,
    "hardware": hardware,
    "seed": args.seed,
    "iterations": args.steps,
    "num_envs": args.num_envs,
    "wm_batch_size": args.wm_batch_size,
    "policy_batch_size": args.policy_batch_size,
    "njmax": args.njmax,
    "training_data": data,
    "weights": {
      "reconstruction": weights[0],
      "latent": weights[1],
      "cycle": weights[2],
    },
  }
  if receipt_file.is_file():
    existing = json.loads(receipt_file.read_bytes())
    if any(existing.get(key) != value for key, value in design.items()):
      raise ValueError(f"The saved {name} arm used a different experiment design")
    checkpoint = Path(existing["checkpoint"])
    for member, checksum in existing["files_sha256"].items():
      if sha256(checkpoint / member) != checksum:
        raise ValueError(f"The saved {name} checkpoint has changed: {member}")
    log = Path(existing["log"])
    if sha256(log) != existing["log_sha256"]:
      raise ValueError(f"The saved {name} log has changed")
    return existing["speed"], parse_log(log, name, args.steps, args.num_envs)
  attempt = 1 + max(
    (int(path.name.split("-")[-1]) for path in group.glob("attempt-[0-9][0-9]")),
    default=0,
  )
  root = group / f"attempt-{attempt:02d}"
  root.mkdir()
  command = [
    sys.executable,
    "-B",
    "-u",
    "-m",
    "supermimic.scripts.train",
    TASK,
    "--motion-file",
    str(args.train_data),
    "--device",
    "cuda:0",
    "--env.seed",
    str(args.seed),
    "--num-envs",
    str(args.num_envs),
    "--env.sim.nconmax",
    "128",
    "--runner.max-iterations",
    str(args.steps),
    "--runner.log-interval",
    str(LOG_INTERVAL),
    "--runner.slot-mix.motion",
    "0.5",
    "--runner.slot-mix.smpl",
    "0.5",
    "--runner.latent-bc-weight",
    "0.0",
    "--runner.wm.batch-size",
    str(args.wm_batch_size),
    "--runner.policy.batch-size",
    str(args.policy_batch_size),
    "--runner.sonic-g1-recon-weight",
    str(weights[0]),
    "--runner.sonic-g1-smpl-latent-weight",
    str(weights[1]),
    "--runner.sonic-reencoded-smpl-g1-latent-weight",
    str(weights[2]),
    "--runner.run-name",
    f"exp3-{name}-s{args.seed}",
  ]
  if args.njmax is not None:
    command.extend(("--env.sim.njmax", str(args.njmax)))
  print("EXP3_TRAIN_START", name, hardware, data["clips"], args.steps, flush=True)
  start = time.perf_counter()
  log = root / "training.log"
  tail = deque(maxlen=45)
  with log.open("x", encoding="utf-8") as stream:
    with subprocess.Popen(
      command,
      cwd=root,
      env={
        **os.environ,
        "WANDB_MODE": "offline",
        "SUPERMIMIC_LOG_ROOT": str(root / "logs"),
      },
      text=True,
      encoding="utf-8",
      errors="replace",
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
    ) as process:
      for line in process.stdout:
        stream.write(line)
        tail.append(line)
        if any(token in line.lower() for token in OVERFLOW_DIAGNOSTICS):
          process.terminate()
          print(line, end="", flush=True)
          raise RuntimeError(f"{name} invalidated by a MuJoCo Warp buffer overflow: {log}")
        if "Learning iteration" in line or "SONIC aux losses enabled" in line:
          stream.flush()
          print(name, line.strip(), flush=True)
      if process.wait() != 0:
        print("".join(tail), end="", flush=True)
        raise subprocess.CalledProcessError(process.returncode, process.args)
  wall_seconds = time.perf_counter() - start
  curves = parse_log(log, name, args.steps, args.num_envs)
  steady = [
    row for row in curves if row["iterations_start"] >= math.ceil(args.steps / 10)
  ]
  steady_seconds = sum(sum(row[key] for key in TIMING_NAMES.values()) for row in steady)
  steady_steps = sum(row["iterations_end"] - row["iterations_start"] for row in steady)
  if steady_seconds <= 0 or steady_steps <= 0:
    raise ValueError("Insufficient steady training measurements")
  terminal = list(
    (root / "logs" / TASK).glob(f"*/step_{(args.steps - 1) // LOG_INTERVAL}")
  )
  if len(terminal) != 1:
    raise ValueError(f"The {name} arm did not write one terminal checkpoint")
  speed = {
    "arm": name,
    "hardware": hardware,
    "seed": args.seed,
    "iterations": args.steps,
    "num_envs": args.num_envs,
    "wm_batch_size": args.wm_batch_size,
    "policy_batch_size": args.policy_batch_size,
    "steady_iterations": steady_steps,
    "iter_per_s": steady_steps / steady_seconds,
    "ms_per_iter": 1000 * steady_seconds / steady_steps,
    "wall_clock_min": wall_seconds / 60,
  }
  members = ["actor.pt", "world_model.pt", "critic.pt"]
  if weights[0]:
    members.append("sonic_aux.pt")
  proof = {
    **design,
    "checkpoint": str(terminal[0]),
    "log": str(log),
    "log_sha256": sha256(log),
    "command": command[1:],
    "speed": speed,
    "files_sha256": {role: sha256(terminal[0] / role) for role in members},
  }
  temporary = receipt_file.with_suffix(".json.tmp")
  temporary.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")
  temporary.replace(receipt_file)
  print("EXP3_TRAIN_COMPLETE", name, proof["files_sha256"]["actor.pt"], flush=True)
  return speed, curves


def main() -> None:
  import numpy as np
  import torch

  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--train-data", required=True, type=Path)
  p.add_argument("--output", required=True, type=Path)
  p.add_argument("--steps", type=int, default=10000)
  p.add_argument("--num-envs", type=int, default=2048)
  p.add_argument("--wm-batch-size", type=int, default=1024)
  p.add_argument("--policy-batch-size", type=int, default=2048)
  p.add_argument("--njmax", type=int, help="MuJoCo Warp constraint allocation per environment")
  p.add_argument("--seed", type=int, default=0)
  args = p.parse_args()
  if (
    args.steps < 3 * LOG_INTERVAL
    or min(args.num_envs, args.wm_batch_size, args.policy_batch_size) < 1
    or (args.njmax is not None and args.njmax < 1)
  ):
    p.error(
      "The matched run requires at least 300 iterations and positive environment and batch sizes"
    )
  if torch.cuda.device_count() != 1 or "H100" not in (
    hardware := torch.cuda.get_device_name(0)
  ):
    raise RuntimeError(
      "The formal speed comparison requires exactly one visible NVIDIA H100"
    )
  if torch.cuda.get_device_properties(0).total_memory < 75 * 2**30:
    raise RuntimeError(
      "The formal speed comparison requires the 80 GB H100 configuration"
    )
  args.train_data = args.train_data.resolve()
  args.output = args.output.resolve()
  ends = np.load(args.train_data / "motion_ends.npy", allow_pickle=False)
  frames = np.load(
    args.train_data / "smpl_frames.npy", mmap_mode="r", allow_pickle=False
  )
  if (
    ends.ndim != 1
    or not ends.size
    or (np.diff(ends, prepend=0) < 1).any()
    or frames.dtype != np.float16
    or frames.shape != (int(ends[-1]), 76)
  ):
    raise ValueError("A frame-aligned BONES-SEED G1/SMPL pair is required")
  assets = (
    "motion_names.json",
    "motion_ends.npy",
    "joint_names.json",
    "joint_pos.npy",
    "joint_vel.npy",
    "root_pos_w.npy",
    "root_quat_w.npy",
    "root_lin_vel_w.npy",
    "root_ang_vel_w.npy",
    "smpl_frames.npy",
  )
  data = {
    "clips": len(ends),
    "frames": len(frames),
    "files_sha256": {name: sha256(args.train_data / name) for name in assets},
  }
  args.output.mkdir(parents=True, exist_ok=True)
  records = [run_arm(args, name, hardware, data) for name in ARMS]
  baseline = records[-1][0]["iter_per_s"]
  write_csv(
    args.output / "exp3_train_speed_1xh100.csv",
    [{**speed, "speed_ratio": speed["iter_per_s"] / baseline} for speed, _ in records],
  )
  write_csv(
    args.output / "exp3_ablation_curves.csv",
    [row for _, curves in records for row in curves],
  )


if __name__ == "__main__":
  main()
