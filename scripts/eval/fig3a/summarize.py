"""Summarize Fig 3(a) evaluation runs (imitate_sonic and public GEAR-SONIC) and render their bar plot."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ORDERED_POLICIES = (
    ("imitate-sonic-g1", "imitate_sonic G1", "#1e5493"),
    ("imitate-sonic-smpl", "imitate_sonic SMPL", "#4f8cc9"),
    ("sonic-g1", "SONIC G1", "#ad5229"),
    ("sonic-smpl", "SONIC SMPL", "#db8e58"),
)


def summarize(output: Path, *, allow_subset: bool = False) -> None:
    found = [(name, label, color) for name, label, color in ORDERED_POLICIES if (output / f"{name}.npz").is_file()]
    if not found:
        names = ", ".join(name for name, _, _ in ORDERED_POLICIES)
        raise FileNotFoundError(f"No Fig 3(a) result .npz found in {output} (expected any of: {names})")

    results = []
    provenance = {}
    common_indices = None
    common_lengths = None
    dataset_path = None
    labels = []
    colors = []

    for policy, label, color in found:
        with np.load(output / f"{policy}.npz") as data:
            ids = data["indices"]
            lengths = data["lengths"][ids]
            if common_indices is None:
                common_indices, common_lengths = ids, lengths
            if not np.array_equal(ids, common_indices) or not np.array_equal(lengths, common_lengths):
                raise ValueError(f"{policy} did not evaluate the same reference clips")
            if not allow_subset and len(ids) != len(data["lengths"]):
                raise ValueError(f"{policy} is a subset ({len(ids)}/{len(data['lengths'])}); pass --allow-subset")
            metadata = json.loads(data["metadata"].item())
            if metadata["step_dt"] != 0.02 or metadata["maximum_reward_rate"] != 5.0:
                raise ValueError(f"{policy} uses a different control period or reward scale")
            dataset_path = dataset_path or metadata.get("dataset")
            played = data["played_steps"][ids]
            reward = data["return_sum"][ids]
            if np.any(played < 1) or np.any(played > lengths) or not np.isfinite(reward).all():
                raise ValueError(f"{policy} has missing or invalid rollout results")
            failed = data["failed"][ids]
            if np.any((played < lengths) & ~failed):
                raise ValueError(f"{policy} has an unclassified early stop")
            max_rewards = lengths * metadata["step_dt"] * metadata["maximum_reward_rate"]
            normalized = reward / max_rewards
            results.append(
                {
                    "policy": policy,
                    "mean_normalized_return": float(normalized.mean()),
                    "mean_episode_reward": float(reward.mean()),
                    "frame_weighted_normalized_return": float(reward.sum() / max_rewards.sum()),
                    "failed_clips": int(failed.sum()),
                    "total_clips": len(ids),
                    "played_control_steps": int(played.sum()),
                    "reference_control_steps": int(lengths.sum()),
                }
            )
            labels.append(label)
            colors.append(color)

            entry = {
                "checkpoint": metadata["checkpoint"],
                "vector_envs": metadata["num_envs"],
            }
            log_path = output / f"{policy}.log"
            if log_path.is_file():
                lines = log_path.read_text(errors="replace").splitlines()
                entry.update(
                    {
                        "broadphase_overflow_messages": sum(
                            line.startswith("broadphase overflow") for line in lines
                        ),
                        "narrowphase_overflow_messages": sum(
                            line.startswith("narrowphase overflow") for line in lines
                        ),
                        "line_search_limit_messages": sum(
                            line.startswith("linesearch iterations limit reached") for line in lines
                        ),
                    }
                )
            provenance[policy] = entry

    info = {
        "dataset": dataset_path,
        "control_rate_hz": 50,
        "foot_friction": 1.0,
        "evaluated_clips": int(len(common_indices)),
        "normalization": "For each clip, divide its undiscounted return by 5 * 0.02 * reference_frames, then average over clips.",
        "provenance": provenance,
        "results": results,
    }
    (output / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    plt.rcParams.update(
        {"font.size": 11, "axes.labelsize": 12, "axes.spines.top": False, "axes.spines.right": False}
    )
    fig, ax = plt.subplots(figsize=(max(5.6, 1.95 * len(results)), 4.2), layout="constrained")
    values = [row["mean_normalized_return"] for row in results]
    bars = ax.bar(labels, values, color=colors, width=0.6)
    ax.bar_label(bars, labels=[f"{value:.4f}" for value in values], padding=4)
    ax.set_ylim(max(0.0, min(values) - 0.10), min(1.06, max(1.02, max(values) + 0.06)))
    ax.set_ylabel("Mean normalized return")
    ax.set_title(f"Fig 3(a) tracking · {len(common_indices):,} paired clips", loc="left", fontsize=13, pad=12)
    ax.grid(axis="y", color="#e8edf2", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(output / "fig3a_returns.png", dpi=180)
    plt.close(fig)
    print(json.dumps(info, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory containing <policy>.npz outputs from evaluate.py")
    parser.add_argument(
        "--allow-subset",
        action="store_true",
        help="Allow summarizing runs evaluated with --limit (subset of clips)",
    )
    args = parser.parse_args()
    summarize(args.output, allow_subset=args.allow_subset)


if __name__ == "__main__":
    main()
