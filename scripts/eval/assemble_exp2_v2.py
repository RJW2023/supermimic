"""Verify and assemble the 70k joint checkpoint's Exp 2 data and fidelity figure."""

from __future__ import annotations

import argparse
import csv
import json
import math
from hashlib import file_digest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOMAINS = ("bones_seed_id", "lafan1_ood")
SIZES = (64, 128, 256, 512, 1024, 2048, 4096)
METRICS = {
  "root_pos_rmse_m": "Pelvis position RMSE (m)",
  "root_ori_err_rad": "Pelvis rotation RMSE (rad)",
  "joint_pos_rmse_rad": "Joint angle RMSE (rad)",
  "joint_vel_rmse_rads": "Joint velocity RMSE (rad/s)",
}
V2 = {
  "actor.pt": "3203c172b8a588740cb4dea54677cbb4afecf38a45d6bba4ed0f04b372983520",
  "world_model.pt": "47b060258b59177130146b9928c4d152226b47d8895aaf20f1afbaeff63bcfb3",
}


def digest(path: Path) -> str:
  with path.open("rb") as stream:
    return file_digest(stream, "sha256").hexdigest()


def read_csv(path: Path) -> list[dict]:
  with path.open(encoding="utf-8", newline="") as stream:
    return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
  with path.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


def check_horizon(
  directory: Path, dataset: Path, domain: str, population: Path | None = None
) -> tuple[list[dict], dict]:
  source = directory / f"{domain}.csv"
  samples_path = source.with_suffix(".samples.json")
  meta = json.loads(samples_path.read_bytes())
  if meta["seed"] != 0 or meta["encoder"] != "motion" or meta["checkpoint_files"] != V2:
    raise ValueError(f"Unexpected v2 horizon checkpoint, seed or encoder on {domain}")
  if meta["contact_capacity"] != {"nconmax": 128, "naconmax": 128}:
    raise ValueError(f"Expected the contact capacity checked for LaFAN1 on {domain}")
  log = (directory / f"{domain}.log").read_text(encoding="utf-8", errors="replace")
  if f"EXP2_HORIZON_COMPLETE {domain} imitate-sonic-70k 32 horizons" not in log or any(
    token in log.lower() for token in ("broadphase overflow", "narrowphase overflow")
  ):
    raise ValueError(f"Missing terminal evidence or contact allocation overflow on {domain}")
  if Path(meta["motion"]).resolve() != dataset:
    raise ValueError(f"The horizon run used a different packed dataset on {domain}")
  selected_library = population or dataset
  names = json.loads((selected_library / "motion_names.json").read_bytes())
  ends = np.load(selected_library / "motion_ends.npy", allow_pickle=False)
  starts = np.r_[0, ends[:-1]]
  if population is not None and meta["sampling_population"] != {
    "clips": len(names),
    "frames": int(ends[-1]),
    "names_sha256": digest(population / "motion_names.json"),
    "index_sha256": digest(population / "motion_ends.npy"),
  }:
    raise ValueError(f"The full sampling population changed on {domain}")
  packed_ends = np.load(dataset / "motion_ends.npy", allow_pickle=False)
  packed_starts = np.r_[0, packed_ends[:-1]]
  packed_names = json.loads((dataset / "motion_names.json").read_bytes())
  packed_clips = {name: index for index, name in enumerate(packed_names)}
  eligible = np.maximum(ends - starts - 32, 0)
  cumulative = np.cumsum(eligible)
  draws = np.random.default_rng(0).choice(int(cumulative[-1]), 256, replace=False)
  clip_positions = np.searchsorted(cumulative, draws, side="right")
  offsets = draws - np.r_[0, cumulative[:-1]][clip_positions]
  samples = meta["samples"]
  native_rows = read_csv(source)
  if len(samples) != 256 or [int(row["horizon"]) for row in native_rows] != list(
    range(1, 33)
  ):
    raise ValueError(f"Incomplete v2 horizons for {domain}")
  expected_frames = starts[clip_positions] + offsets
  for index, (sample, clip, frame) in enumerate(
    zip(samples, clip_positions, expected_frames, strict=True), 1
  ):
    name = names[clip]
    offset = frame - starts[clip]
    packed_clip = packed_clips[name]
    if population is not None and (
      sample["source_absolute_frame"] != frame
      or packed_ends[packed_clip] - packed_starts[packed_clip] != ends[clip] - starts[clip]
    ):
      raise ValueError(f"The local replay clip or global source frame changed on {domain}")
    if (
      sample["sample"],
      sample["clip"],
      sample["absolute_frame"],
      sample["clip_start_frame"],
    ) != (index, name, packed_starts[packed_clip] + offset, offset):
      raise ValueError(
        f"The seed-0 sampling record changed on {domain} at draw {index}"
      )
    if (
      not 1 <= sample["valid_native_steps"] <= 32 or len(sample["action_sha256"]) != 64
    ):
      raise ValueError(f"Missing native action trajectory on {domain}")
  for row in native_rows:
    measured = sum(
      sample["valid_native_steps"] >= int(row["horizon"]) for sample in samples
    )
    if (
      row["dataset"] != domain
      or int(row["sim_ctx_dim"]) != 36
      or int(row["requested_samples"]) != 256
      or measured < 1
      or int(row["measured_samples"]) != measured
      or not all(math.isfinite(float(row[metric])) for metric in METRICS)
    ):
      raise ValueError(f"Invalid native/world-model horizon row on {domain}")
  lineage = {
    "clips": len(names),
    "frames": int(ends[-1]),
    "sampled_starts": 256,
    "device": meta["device"],
    "motion_index_sha256": digest(selected_library / "motion_ends.npy"),
    "sample_receipt_sha256": digest(samples_path),
    "contact_capacity": meta["contact_capacity"],
  }
  if (selected_library / "manifest.json").is_file():
    lineage["dataset_manifest_sha256"] = digest(selected_library / "manifest.json")
  if population is not None:
    lineage.update(replay_clips=len(packed_names), replay_frames=int(packed_ends[-1]),
                   replay_manifest_sha256=digest(dataset / "manifest.json"))
  return [{"domain": domain, **row} for row in native_rows], lineage


def figure(directory: Path, rows: list[dict], records: dict) -> None:
  labels = {
    domain: f"{name} · {records[domain]['sampled_starts']} starts from {records[domain]['clips']:,} clips"
    for domain, name in zip(DOMAINS, ("BONES-SEED ID", "LaFAN1 OOD"), strict=True)
  }
  fig, axes = plt.subplots(2, 2, figsize=(9.1, 6.0), sharex=True, layout="constrained")
  for ax, (metric, title) in zip(axes.flat, METRICS.items(), strict=True):
    for domain, color in zip(DOMAINS, ("#245b8c", "#b14f2c"), strict=True):
      points = [row for row in rows if row["domain"] == domain]
      ax.plot(
        [int(r["horizon"]) for r in points],
        [float(r[metric]) for r in points],
        color=color,
        linewidth=2.0,
        label=labels[domain],
      )
    ax.set_ylabel(title)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e7edf0")
    ax.set_xticks((1, 8, 16, 24, 32))
  axes[0, 0].legend(frameon=False, loc="upper left", fontsize=8.5)
  for ax in axes[1, :]:
    ax.set_xlabel("Open-loop horizon (control steps at 50 Hz)")
  fig.suptitle(
    "World-model error by rollout horizon · Joint 70k checkpoint", fontsize=15
  )
  fig.savefig(directory / "exp2_wm_horizon.png", dpi=200)
  plt.close(fig)


def throughput_figure(output: Path, rows: list[dict]) -> None:
  fig, (rates, ratio) = plt.subplots(1, 2, figsize=(10.2, 4.0), layout="constrained")
  for domain, label, color in zip(DOMAINS, ("BONES-SEED ID", "LaFAN1 OOD"),
                                  ("#245b8c", "#b14f2c"), strict=True):
    points = [r for r in rows if r["domain"] == domain]
    size = [int(r["num_envs"]) for r in points]
    for column, method, style in (("native_steps_per_s", "MuJoCo", "--"),
                                  ("wm_steps_per_s", "World model", "-")):
      rates.plot(size, [float(r[column]) for r in points], style, color=color, marker="o",
                 markersize=3, label=f"{label} · {method}")
    ratio.plot(size, [float(r["speedup"]) for r in points], color=color, marker="o", markersize=3,
               label=label)
  for ax in (rates, ratio):
    ax.set_xscale("log", base=2)
    ax.set_xticks(SIZES, [str(n) for n in SIZES])
    ax.set_xlabel("Parallel environments")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e1e8ef", linewidth=0.7)
    ax.legend(frameon=False, fontsize=8)
  rates.set_yscale("log")
  rates.set_ylabel("Environment steps per second")
  ratio.set_ylabel("World-model speedup over MuJoCo")
  fig.suptitle(f"Joint 70k rollout throughput · {rows[0]['hardware']}", x=0.01, ha="left", fontsize=13)
  fig.savefig(output / "exp2_throughput.png", dpi=180)
  plt.close(fig)


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  for arg in ("horizon", "bones", "lafan", "output"):
    p.add_argument(f"--{arg}", required=True, type=lambda value: Path(value).resolve())
  p.add_argument("--throughput", type=Path)
  p.add_argument("--bones-population", type=lambda value: Path(value).resolve())
  p.add_argument("--throughput-bones", type=lambda value: Path(value).resolve())
  args = p.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  records, horizon = {}, []
  for domain, dataset in zip(DOMAINS, (args.bones, args.lafan), strict=True):
    population = args.bones_population if domain == "bones_seed_id" else None
    rows, records[domain] = check_horizon(args.horizon, dataset, domain, population)
    horizon.extend(rows)
  write_csv(args.output / "exp2_wm_horizon.csv", horizon)
  figure(args.output, horizon, records)
  result = {
    "checkpoint": "imitate_sonic/step_70000",
    "checkpoint_files_sha256": V2,
    "seed": 0,
    "control_rate_hz": 50,
    "sim_ctx_dim": 36,
    "horizons": [1, 32],
    "native_actor_input": "motion",
    "datasets": records,
  }
  if args.throughput:
    throughput = []
    for domain in DOMAINS:
      rows = read_csv(args.throughput / f"{domain}.csv")
      log = (args.throughput / f"{domain}.log").read_text(encoding="utf-8", errors="replace")
      if f"EXP2_THROUGHPUT_COMPLETE {domain} imitate-sonic-70k" not in log or any(
        token in log for token in ("broadphase overflow", "narrowphase overflow", "linesearch iterations limit reached")
      ):
        raise ValueError(f"Missing terminal evidence or benchmarking diagnostic overflow on {domain}")
      if tuple(int(row["num_envs"]) for row in rows) != SIZES or any(
        row["dataset"] != domain or row["sim_ctx_dim"] != "36" or row["contact_capacity"] != "128"
        or row["solver_iteration_messages"] != "False" for row in rows
      ):
        raise ValueError(f"Wrong v2 throughput grid on {domain}")
      for row in rows:
        if row["native_status"] != "ok" or row["wm_status"] != "ok":
          raise ValueError(f"Incomplete v2 throughput setting on {domain}")
        factors = [float(row[key]) for key in ("native_steps_per_s", "wm_steps_per_s", "speedup")]
        if any(not math.isfinite(value) or value <= 0 for value in factors):
          raise ValueError(f"Invalid throughput value on {domain}")
        if not math.isclose(factors[1] / factors[0], factors[2], rel_tol=1e-10):
          raise ValueError(f"Inconsistent throughput speedup on {domain}")
      throughput.extend({"domain": domain, **row} for row in rows)
    settings = ("hardware", "label", "device", "warmup_steps", "timed_steps", "repeats")
    if len({tuple(row[key] for key in settings) for row in throughput}) != 1:
      raise ValueError("The throughput controls changed across domains or environment counts")
    write_csv(args.output / "exp2_throughput.csv", throughput)
    throughput_figure(args.output, throughput)
    result["throughput_hardware_and_settings"] = {key: throughput[0][key] for key in settings}
    result["throughput_scope"] = "Sequential learned-dynamics rollout versus the native MuJoCo RL environment step"
    if args.throughput_bones is not None:
      performance_manifest = args.throughput_bones / "manifest.json"
      performance_data = json.loads(performance_manifest.read_bytes())
      result["throughput_datasets"] = {
        "bones_seed_id": {"clips": performance_data["clips"], "frames": performance_data["frames"],
                          "manifest_sha256": digest(performance_manifest)},
        "lafan1_ood": {"clips": records["lafan1_ood"]["clips"], "frames": records["lafan1_ood"]["frames"]},
      }
    result["throughput_status"] = {
      row["domain"] + ":" + row["num_envs"]: [row["native_status"], row["wm_status"]]
      for row in throughput
    }
  (args.output / "exp2_meta.json").write_text(
    json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
  )
  print(
    "EXP2_V2_VERIFIED",
    len(horizon),
    *[records[d]["clips"] for d in DOMAINS],
    flush=True,
  )


if __name__ == "__main__":
  main()
