from pathlib import Path
from runpy import run_path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/eval/run_exp3_loss_ablation.py"
parse_log = run_path(str(SCRIPT))["parse_log"]


def training_log(path: Path, losses: str) -> Path:
  path.write_text(
    "Learning iteration 0/2\n"
    "Total steps: 128\n"
    "Collection time: 1.0s\n"
    "WM Learning time: 0.0s\n"
    "Policy Learning time: 0.0s\n"
    "Learning iteration 1/2\n"
    "Total steps: 12928\n"
    "Collection time: 5.0s\n"
    "WM Learning time: 2.0s\n"
    "Policy Learning time: 3.0s\n"
    "Mean reward: 17.5\n"
    f"{losses}",
    encoding="utf-8",
  )
  return path


@pytest.mark.parametrize("prefix", ["Policy/", ""])
def test_exports_active_losses_from_console_log(tmp_path, prefix):
  log = training_log(
    tmp_path / "training.log",
    f"{prefix}g1_recon_loss: 2.5\n"
    f"{prefix}g1_smpl_latent_loss: 0.3\n"
    f"{prefix}reencoded_smpl_g1_latent_loss: 0.1\n"
    f"{prefix}sonic_aux_loss: 0.425\n",
  )
  warmup, trained = parse_log(log, "full", 101, 128)
  assert warmup["sonic_aux_loss"] is None
  assert trained["g1_recon_loss"] == 2.5
  assert trained["g1_smpl_latent_loss"] == 0.3
  assert trained["reencoded_smpl_g1_latent_loss"] == 0.1
  assert trained["sonic_aux_loss"] == 0.425
  assert trained["Mean reward"] == 17.5


def test_rejects_a_missing_active_loss_but_allows_no_alignment(tmp_path):
  log = training_log(tmp_path / "training.log", "")
  with pytest.raises(ValueError, match="missing active losses.*g1_smpl_latent_loss"):
    parse_log(log, "latent_only", 101, 128)
  assert parse_log(log, "no_align", 101, 128)[-1]["sonic_aux_loss"] is None
