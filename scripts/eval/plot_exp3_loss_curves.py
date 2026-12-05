"""Plot the auxiliary losses recorded in an Exp 3 training-curve CSV."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from run_exp3_loss_ablation import AUXILIARY_LOSSES

matplotlib.use("Agg")
plt.rcParams["pdf.fonttype"] = 42

STYLES = {
  "full": ("Full", "#245b8c", "-"),
  "wo_cycle": ("w/o Cycle", "#b14f2c", "--"),
  "latent_only": ("Latent-Only", "#6d4e8a", "-."),
}
PANELS = (
  "G1 reconstruction loss",
  "G1–SMPL latent loss",
  "Re-encoded SMPL–G1 latent loss",
  "Weighted auxiliary loss",
)


def plot_losses(curves: Path, output: list[Path]) -> None:
  with curves.open(encoding="utf-8", newline="") as stream:
    rows = list(csv.DictReader(stream))
  fields = (*AUXILIARY_LOSSES, "sonic_aux_loss")
  figure, axes = plt.subplots(2, 2, figsize=(9.5, 5.9), sharex=True, layout="constrained")
  for axis, field, title in zip(axes.flat, fields, PANELS, strict=True):
    for arm, (label, color, style) in STYLES.items():
      points = sorted(
        (int(row["iterations_end"]), float(row[field]))
        for row in rows
        if row["arm"] == arm and row[field]
      )
      if points:
        if any(not math.isfinite(value) or value < 0 for _, value in points):
          raise ValueError(f"Invalid auxiliary loss for {label}: {field}")
        steps, losses = zip(*points, strict=True)
        axis.plot(steps, losses, label=label, color=color, linestyle=style, linewidth=1.7)
    if not axis.lines:
      raise ValueError(f"No measured values for {field}")
    axis.set_title(title, loc="left", fontsize=10)
    axis.set_ylabel("Loss")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e2e8f0", linewidth=0.8)
    axis.legend(frameon=False, fontsize=8)
  for axis in axes[-1, :]:
    axis.set_xlabel("Training updates")
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
  figure.suptitle("Exp 3 auxiliary loss curves", fontsize=14)
  for path in output:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)
  plt.close(figure)


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("curves", type=Path)
  parser.add_argument("output", type=Path, nargs="+")
  args = parser.parse_args()
  plot_losses(args.curves, args.output)


if __name__ == "__main__":
  main()
