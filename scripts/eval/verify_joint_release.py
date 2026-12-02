"""Verify the course's published joint checkpoint before starting new evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
from pathlib import Path, PurePosixPath

import torch

from supermimic.runners.run_config import (
  check_representation_matches,
  load_play_runner_cfg,
)

TAG = "rl-project-assets-v2"
TASK = "SuperMimic-GenCoord-G1"


def digest(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_release_archive(archive, checksum_file):
  candidates = []
  for line in checksum_file.read_text(encoding="utf-8-sig").splitlines():
    value, separator, filename = line.strip().partition(" ")
    if separator and filename.strip().removeprefix("*") == archive.name:
      candidates.append(value)
  actual = digest(archive)
  if candidates != [actual]:
    raise ValueError("Joint archive does not match the published checksum")
  return actual


def checkpoint_hashes(archive, archive_dir, extracted):
  parent = PurePosixPath(archive_dir)
  if parent.is_absolute() or ".." in parent.parts or str(parent) == ".":
    raise ValueError(
      "Use the checkpoint directory path relative to the release archive"
    )
  names = ("actor.pt", "world_model.pt")
  paths = (
    [*names, "runner_cfg.json"] if (extracted / "runner_cfg.json").exists() else names
  )
  received = {}
  with tarfile.open(archive, "r:gz") as bundle:
    for item in bundle:
      name = PurePosixPath(item.name)
      if name.parent != parent or name.name not in paths:
        continue
      if name.name in received or not item.isfile():
        raise ValueError(f"Unexpected archive member {name}")
      with bundle.extractfile(item) as stream:
        received[name.name] = hashlib.file_digest(stream, "sha256").hexdigest()
  if set(received) != set(paths) or any(
    digest(extracted / name) != value for name, value in received.items()
  ):
    raise ValueError("Selected checkpoint files do not match the verified archive")
  return received


def read_joint_models(extracted, context):
  actor = torch.load(extracted / "actor.pt", map_location="cpu", weights_only=True)
  bundle = torch.load(
    extracted / "world_model.pt", map_location="cpu", weights_only=True
  )
  encoders = {key.split(".")[1] for key in actor if key.startswith("encoders.")}
  if not {"motion", "smpl"} <= encoders:
    raise ValueError(
      "Published checkpoint must provide a single actor with motion and SMPL encoders"
    )
  normalizer = bundle["sim_context"]
  for key in ("mean", "scale"):
    value = normalizer[key]
    if value.shape != (context,) or not value.isfinite().all().item():
      raise ValueError(f"Invalid {key} for the announced {context}-column SimContext")
  if not (normalizer["scale"] > 0).all().item():
    raise ValueError("SimContext checkpoint scale must be positive")
  cfg = load_play_runner_cfg(TASK, extracted, actor, bundle["dynamics"])
  check_representation_matches(TASK, cfg.representation)
  if cfg.history_length != 10 or not all(
    cfg.slot_mix.get(key, 0) > 0 for key in ("motion", "smpl")
  ):
    raise ValueError("Runner does not enable both encoders with 10-frame history")
  return sorted(encoders)


def main():
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--archive", type=Path, required=True)
  cli.add_argument(
    "--checksums", type=Path, required=True, help="SHA256SUMS_v2.txt from the release"
  )
  cli.add_argument(
    "--archive-dir",
    required=True,
    help="Relative in-archive path to the selected checkpoint",
  )
  cli.add_argument(
    "--checkpoint-dir",
    type=Path,
    required=True,
    help="Already extracted local checkpoint directory",
  )
  cli.add_argument(
    "--runs-meta",
    type=Path,
    required=True,
    help="Training metadata from the merged course branch",
  )
  cli.add_argument(
    "--training-commit",
    required=True,
    help="Full training commit from the published metadata",
  )
  cli.add_argument("--sim-ctx-dim", type=int, choices=(33, 36), required=True)
  cli.add_argument("--smpl-ori-mode", choices=("yaw", "3d"), required=True)
  cli.add_argument("--out", type=Path, required=True, help="New verification receipt")
  args = cli.parse_args()
  if not re.fullmatch(r"[0-9a-f]{40}", args.training_commit):
    cli.error("Pass the full training commit recorded in runs_meta.json")
  metadata = json.loads(args.runs_meta.read_text(encoding="utf-8-sig"))
  if args.training_commit not in json.dumps(metadata):
    raise ValueError("Selected training commit is absent from runs_meta.json")
  archive_sha = assert_release_archive(args.archive, args.checksums)
  received = checkpoint_hashes(args.archive, args.archive_dir, args.checkpoint_dir)
  encoders = read_joint_models(args.checkpoint_dir, args.sim_ctx_dim)
  evidence = dict(
    tag=TAG,
    archive=args.archive.name,
    archive_sha256=archive_sha,
    training_commit=args.training_commit,
    runs_meta_sha256=digest(args.runs_meta),
    sim_ctx_dim=args.sim_ctx_dim,
    smpl_ori_mode=args.smpl_ori_mode,
    checkpoint_files={k: received[k] for k in ("actor.pt", "world_model.pt")},
    runner_cfg_sha256=received.get("runner_cfg.json"),
    encoders=encoders,
    selected_archive_checkpoint=args.archive_dir,
  )
  with args.out.open("x", encoding="utf-8") as stream:
    json.dump(evidence, stream, indent=2, allow_nan=False)
    stream.write("\n")
  print(
    f"Verified published joint checkpoint {archive_sha} with {args.sim_ctx_dim} context columns"
  )


if __name__ == "__main__":
  main()
