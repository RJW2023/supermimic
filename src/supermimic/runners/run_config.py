"""Rebuild and validate a runner config from a wandb run's serialized config."""

from __future__ import annotations

import dataclasses
import json
import types
from pathlib import Path
from typing import Any, Union, get_args, get_origin, get_type_hints

import torch

from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg
from supermimic.tasks.smpl import SMPL_GOAL_DIM, SMPL_WRIST_GOAL_DIM

DEFAULT_DEPLOY_CHECKPOINT_REL = Path(
  "checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000"
)
DEFAULT_DEPLOY_CHECKPOINT = (
  Path(__file__).resolve().parents[3] / DEFAULT_DEPLOY_CHECKPOINT_REL
)


def _infer_smpl_include_wrist(
  actor: dict[str, torch.Tensor], default: bool = False
) -> bool:
  smpl_weights = _linear_weights(actor, "encoders.smpl")
  if not smpl_weights:
    return default
  in_dim = int(smpl_weights[0].shape[1])
  if in_dim == SMPL_WRIST_GOAL_DIM:
    return True
  if in_dim == SMPL_GOAL_DIM:
    return False
  return default


def load_runner_cfg(run_config: dict[str, Any]) -> SuperMimicRunnerCfg:
  """Reconstruct ``SuperMimicRunnerCfg`` from ``run_config["runner_cfg"]``.

  JSON round-tripping turns tuples into lists and erases the ``policy`` union's
  variant; both are recovered structurally. Unknown keys are ignored and missing
  fields take today's default with a warning, so runs written by older configs
  still load; a missing or empty ``runner_cfg`` raises.
  """
  raw = run_config.get("runner_cfg")
  if not raw:
    raise ValueError("run has no serialized runner_cfg; cannot rebuild its config")
  defaulted: list[str] = []
  cfg = _rebuild(SuperMimicRunnerCfg, raw, defaulted, "")
  if defaulted:
    print(f"[WARN] run cfg missing fields, using current defaults: {defaulted}")
  return cfg


def check_representation_matches(task_id: str, representation_name: str) -> None:
  """The task fixes the env's obs layout; a run trained with the other
  representation would rebuild — and fail to load — at the wrong shapes."""
  expected = "maxcoord" if "MaxCoord" in task_id else "gencoord"
  if representation_name != expected:
    raise ValueError(
      f"{task_id} is a {expected} task but the run was trained with "
      f"{representation_name}; pass a matching task id"
    )


def load_play_runner_cfg(
  task_id: str,
  checkpoint: Path,
  actor: dict[str, torch.Tensor],
  dynamics: dict[str, torch.Tensor],
) -> SuperMimicRunnerCfg:
  config = checkpoint / "runner_cfg.json"
  if config.is_file():
    cfg = load_runner_cfg(json.loads(config.read_text()))
    cfg.smpl_include_wrist = _infer_smpl_include_wrist(actor, cfg.smpl_include_wrist)
    return cfg
  return infer_play_runner_cfg(task_id, actor, dynamics)


def infer_play_runner_cfg(
  task_id: str,
  actor: dict[str, torch.Tensor],
  dynamics: dict[str, torch.Tensor],
) -> SuperMimicRunnerCfg:
  """Recover the network layout of a local checkpoint without a W&B config."""
  decoder = _linear_weights(actor, "decoder")
  world_model = _linear_weights(dynamics, "mlp")
  if not decoder or not world_model:
    raise ValueError("Checkpoint has no SuperMimic decoder or dynamics MLP")
  encoders = {key.split(".")[1] for key in actor if key.startswith("encoders.")}
  if encoders == {"smpl"}:
    slot_mix = {"smpl": 1.0}
  elif encoders == {"motion", "velocity", "smpl"}:
    slot_mix = {"motion": 0.5, "smpl": 0.5}
  elif encoders == {"motion", "velocity"}:
    slot_mix = {"motion": 1.0}
  else:
    raise ValueError(f"Unsupported checkpoint encoders: {sorted(encoders)}")

  latent_dim = _linear_weights(actor, f"encoders.{min(encoders)}")[-1].shape[0]
  obs_dim = actor["obs_normalizer._mean"].shape[-1]
  history_length, extra = divmod(decoder[0].shape[1] - latent_dim, obs_dim)
  if history_length < 1 or extra:
    raise ValueError("Checkpoint decoder does not match its observation normalizer")

  return SuperMimicRunnerCfg(
    representation="maxcoord" if "MaxCoord" in task_id else "gencoord",
    actor_obs=(
      "rep_state"
      if obs_dim == dynamics["state_normalizer._mean"].shape[-1]
      else "proprio"
    ),
    history_length=history_length,
    latent_dim=latent_dim,
    actor_hidden_dims=tuple(weight.shape[0] for weight in decoder[:-1]),
    dynamics_hidden_dims=tuple(weight.shape[0] for weight in world_model[:-1]),
    slot_mix=slot_mix,
    smpl_include_wrist=_infer_smpl_include_wrist(actor, default=False),
  )


def _linear_weights(state: dict[str, torch.Tensor], prefix: str) -> list[torch.Tensor]:
  weights = {
    int(key.removeprefix(f"{prefix}.").removesuffix(".weight")): value
    for key, value in state.items()
    if key.startswith(f"{prefix}.") and key.endswith(".weight") and value.ndim == 2
  }
  return [weights[index] for index in sorted(weights)]


def _rebuild(cls: type, raw: dict[str, Any], defaulted: list[str], prefix: str) -> Any:
  hints = get_type_hints(cls)
  kwargs: dict[str, Any] = {}
  for field in dataclasses.fields(cls):
    if not field.init:
      continue
    if field.name not in raw:
      defaulted.append(f"{prefix}{field.name}")
      continue
    kwargs[field.name] = _coerce(
      hints[field.name], raw[field.name], defaulted, f"{prefix}{field.name}."
    )
  return cls(**kwargs)


def _coerce(hint: Any, value: Any, defaulted: list[str], prefix: str) -> Any:
  origin = get_origin(hint)
  if origin is tuple and isinstance(value, list):
    # Flat tuple fields only: a tuple nested inside another hint stays a list.
    return tuple(value)
  is_union = origin is Union or origin is types.UnionType
  candidates = get_args(hint) if is_union else (hint,)
  variants = [c for c in candidates if _is_cfg_type(c)]
  if variants and isinstance(value, dict):
    return _rebuild(_pick_variant(variants, value), value, defaulted, prefix)
  return value


def _is_cfg_type(hint: Any) -> bool:
  return isinstance(hint, type) and dataclasses.is_dataclass(hint)


def _pick_variant(variants: list[type], raw: dict[str, Any]) -> type:
  """Best field overlap with the serialized keys; ties go to the smallest
  variant, which is the exact match when a subclass merely extends it."""

  def score(variant: type) -> tuple[int, int]:
    names = {f.name for f in dataclasses.fields(variant)}
    return (len(names & raw.keys()), -len(names))

  return max(variants, key=score)
