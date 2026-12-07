from __future__ import annotations

import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import torch
import torch.nn as nn
import tyro
import wandb
from rsl_rl.models import MLPModel
from tensordict import TensorDict

from supermimic.distributed import broadcast_module, is_primary, world_size
from supermimic.envs.motion_tracking_env import MotionTrackingEnv
from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv
from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
)
from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
from supermimic.models import Dynamics, MultiEncoderAE, SonicAuxLoss, build_mlp
from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import StateRepresentation, create_representation
from supermimic.runners.exporter import export_actor_as_onnx
from supermimic.runners.posture_oversampling import (
  build_high_value_posture_prior,
  format_posture_prior_summary,
)
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.sim_context import SimContext
from supermimic.tasks.smpl import (
  SMPL_GOAL_NOISE,
  load_smpl_frames,
  load_smpl_wrist_frames,
  make_smpl_task,
)
from supermimic.tasks.task_spec import (
  TasksCfg,
  build_actor_obs_td,
  resolve_task_specs,
)
from supermimic.utils.helpers import (
  extract_action_scale_offset,
  unpack_obs_dims,
)
from supermimic.utils.logger import Logger
from supermimic.utils.wandb_artifacts import download_model_dir, log_model_artifact


@dataclass
class BaseRunnerCfg:
  """Shared configuration fields for all runners."""

  wandb_project: str = "supermimic"
  run_name: str | None = None
  wandb_run_path: str | None = None
  headless: bool = True
  buffer_size: int = 1000
  representation: str = "gencoord"  # "gencoord" or "maxcoord"
  actor_obs: str = "rep_state"  # "rep_state" or "proprio"
  log_interval: int = 10
  save_interval: int = 1000
  history_length: int = 1
  termination_softness: float = 0.05
  dynamics_hidden_dims: tuple[int, ...] = (2048, 2048, 2048)
  wm: WorldModelLearnerCfg = field(default_factory=WorldModelLearnerCfg)


BpttCfg = Annotated[BpttPolicyLearnerCfg, tyro.conf.subcommand(name="bptt")]
ActorCriticCfg = Annotated[
  ActorCriticPolicyLearnerCfg, tyro.conf.subcommand(name="actor-critic")
]


@dataclass
class SuperMimicRunnerCfg(BaseRunnerCfg):
  max_iterations: int = 1000000
  save_interval: int = 10_000
  """Number of logged steps between checkpoint snapshots."""
  replay_ratio: int = 16
  latent_dim: int = 32
  actor_hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256)
  critic_hidden_dims: tuple[int, ...] = (256, 128)
  latent_bc_weight: float = 0.0
  """Weight on the legacy post-tanh latent BC loss pulling non-anchor encoders
  toward the stop-grad anchor encoder on the same state. 0 disables."""
  sonic_g1_recon_weight: float = 0.01
  """Weight on SONIC's G1 kinematic reconstruction loss (G1ReconLoss) when
  training multiple encoders. 0 disables."""
  sonic_g1_smpl_latent_weight: float = 1.0
  """Weight on SONIC's cross-modal pre-tanh latent alignment loss
  (G1SmplLatentLoss) when training multiple encoders. 0 disables."""
  sonic_reencoded_smpl_g1_latent_weight: float = 1.0
  """Weight on SONIC's SMPL->G1 recon->G1 re-encode cycle consistency loss
  (ReencodedSmplG1LatentLoss) when training multiple encoders. 0 disables."""
  sonic_detach_anchor: bool = False
  """If True, stop-grad the anchor (G1) latent targets in SONIC's latent
  alignment and cycle losses. Default False matches SONIC release."""
  kin_decoder_hidden_dims: tuple[int, ...] = (512, 1024, 1024)
  """Hidden layer widths for SONIC's training-only G1 kinematic decoder."""
  tasks: TasksCfg = field(default_factory=TasksCfg)
  """Per-task hyperparameters."""
  slot_mix: dict[str, float] = field(
    default_factory=lambda: {"motion": 1.0, "velocity": 0.0, "smpl": 0.0}
  )
  """Fractional slot allocation per task. Must sum to 1.0."""
  smpl_goal_noise: float = SMPL_GOAL_NOISE
  """Additive uniform noise half-width on SMPL training goals (SONIC ±0.05)."""
  smpl_include_wrist: bool = True
  """Append SONIC-style 6-DOF G1 wrist joint targets per frame to SMPL goals (780 -> 840)."""
  freeze_frame_prob: float = 0.1
  """Fraction of WM rollouts with SONIC-style freeze-frame augmentation."""
  policy: BpttCfg | ActorCriticCfg = field(default_factory=ActorCriticCfg)

  sampling_mode: Literal["uniform", "adaptive", "start", "return"] = "return"
  """RSI reset distribution: 'return' (concentrate resets on the bins where the
  policy earns low return; see ReturnSampler) or one of mjlab's native modes.
  train.py resolves this into the motion command's cfg before the env is built
  ('return' drives mjlab's 'external' mode)."""
  return_sampler: ReturnSamplerCfg = field(default_factory=ReturnSamplerCfg)


@dataclass
class WorldModel:
  """The world model plus the env dimensions that sized it."""

  representation: StateRepresentation
  dynamics: Dynamics
  sim_context: SimContext
  num_goals: int
  num_actions: int

  def bundle(self) -> dict:
    """The ``world_model.pt`` contents."""
    return {
      "dynamics": self.dynamics.state_dict(),
      "sim_context": self.sim_context.state_dict(),
    }

  def load_bundle(self, bundle: dict) -> None:
    """Load a ``world_model.pt`` bundle."""
    self.dynamics.load_state_dict(bundle["dynamics"])
    self.sim_context.load_state_dict(bundle["sim_context"])


def build_world_model(cfg: BaseRunnerCfg, env, device: str) -> WorldModel:
  """Construct the representation and dynamics for ``env`` sized by ``cfg``.

  Resets ``env`` to read its observation dimensions.
  """
  if cfg.history_length > 1 and cfg.actor_obs != "proprio":
    raise RuntimeError(
      "history_length > 1 requires actor_obs='proprio' (--runner.actor-obs proprio)"
    )

  obs, _ = env.reset()
  num_full_state, num_goals = unpack_obs_dims(obs)
  num_actions = env.num_actions

  print(f"[INFO] State Dim: {num_full_state}, Goal Dim: {num_goals}")

  sim_context = SimContext.from_env(env.unwrapped)
  sim_ctx_dim = sim_context.output_dim
  print(
    f"[INFO] Sim Context: {sim_ctx_dim} dim ({[s.name for s in sim_context.specs]})"
  )

  default_joint_pos = env.unwrapped.scene["robot"].data.default_joint_pos[0].to(device)
  representation = create_representation(
    cfg.representation,
    num_full_state,
    num_actions,
    env.unwrapped.step_dt,
    env.unwrapped.cfg.decimation,
    default_joint_pos,
    actor_obs_mode=cfg.actor_obs,
  ).to(device)

  representation.bind(env.unwrapped, sim_context)

  print(
    f"[INFO] Representation: {cfg.representation} "
    f"(full={representation.full_state_dim}, rep={representation.rep_state_dim}, "
    f"pred={representation.prediction_dim})"
  )

  action_scale, action_offset = extract_action_scale_offset(env)
  dynamics = Dynamics(
    representation,
    num_actions,
    sim_ctx_dim,
    action_scale,
    action_offset,
    hidden_dims=cfg.dynamics_hidden_dims,
  ).to(device)

  return WorldModel(
    representation=representation,
    dynamics=dynamics,
    sim_context=sim_context,
    num_goals=num_goals,
    num_actions=num_actions,
  )


def build_actor(
  cfg: SuperMimicRunnerCfg,
  wm: WorldModel,
  device: str,
  smpl_frames: torch.Tensor | None = None,
  *,
  smpl_wrist_frames: torch.Tensor | None = None,
  training: bool = True,
) -> MultiEncoderAE:
  """Actor sized by ``cfg``; the resolved task specs live on ``actor.task_specs``."""
  return build_actor_from_layout(
    cfg,
    wm.representation,
    wm.num_goals,
    wm.num_actions,
    device,
    smpl_frames,
    smpl_wrist_frames=smpl_wrist_frames,
    training=training,
  )


def build_actor_from_layout(
  cfg: SuperMimicRunnerCfg,
  representation: StateRepresentation,
  num_goals: int,
  num_actions: int,
  device: str,
  smpl_frames: torch.Tensor | None = None,
  *,
  smpl_wrist_frames: torch.Tensor | None = None,
  training: bool = True,
) -> MultiEncoderAE:
  obs_dim = (
    representation.rep_state_dim
    if cfg.actor_obs == "rep_state"
    else representation.proprio_obs_dim(num_actions)
  )
  task_specs = resolve_task_specs(cfg.tasks, representation, num_goals, device)
  slot_mix = dict(cfg.slot_mix)
  if slot_mix.get("smpl", 0.0) != 0.0:
    smpl_task = make_smpl_task(
      smpl_frames,
      goal_noise=cfg.smpl_goal_noise if training else 0.0,
      include_wrist=cfg.smpl_include_wrist,
      wrist_frames=smpl_wrist_frames,
    )
    if all(slot_mix.get(spec.name, 0.0) == 0.0 for spec in task_specs):
      for spec in task_specs:
        slot_mix.pop(spec.name, None)
      task_specs = [smpl_task]
    else:
      task_specs.append(smpl_task)
  else:
    slot_mix.pop("smpl", None)
  return MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=num_actions,
    task_specs=task_specs,
    slot_mix=slot_mix,
    latent_dim=cfg.latent_dim,
    hidden_dims=cfg.actor_hidden_dims,
    latent_bc_weight=cfg.latent_bc_weight if len(task_specs) > 1 else 0.0,
    history_length=cfg.history_length,
  ).to(device)


def load_wandb_checkpoint(wandb_run_path: str, wm: WorldModel, device: str) -> None:
  """Warm-start ``wm`` from another W&B run's world-model bundle."""
  print(f"[INFO] Loading World Model from W&B: {wandb_run_path}")
  run = wandb.Api().run(wandb_run_path)
  wm.load_bundle(
    torch.load(download_model_dir(run) / "world_model.pt", map_location=device)
  )


class Ratio:
  def __init__(self, ratio: float) -> None:
    self._ratio = ratio
    self._prev: int | None = None

  def __call__(self, step: int) -> int:
    step = int(step)
    if self._ratio == 0:
      return 0
    if self._ratio < 0:
      return 1
    if self._prev is None:
      self._prev = step
      return 1
    repeats = int((step - self._prev) * self._ratio)
    self._prev += repeats / self._ratio
    return repeats


def _finite_rows_td(td: TensorDict) -> torch.Tensor:
  """Return a 1-D bool mask of batch rows where every floating tensor is finite."""
  batch = int(td.batch_size[0])
  valid = torch.ones(batch, dtype=torch.bool, device=td.device)
  for tensor in td.values(include_nested=True, leaves_only=True):
    if tensor.is_floating_point():
      row_ok = torch.isfinite(tensor.reshape(batch, -1)).all(dim=-1)
      valid = valid & row_ok.to(valid.device)
  return valid


def _sanitize_extras(extras: dict[str, object]) -> dict[str, object]:
  """Drop non-finite scalar/tensor values from nested log dicts in ``extras``."""
  cleaned: dict[str, object] = {}
  for key, val in extras.items():
    if isinstance(val, dict):
      sub: dict[object, object] = {}
      for sk, sv in val.items():
        if isinstance(sv, torch.Tensor):
          if not sv.is_floating_point() or torch.isfinite(sv).all():
            sub[sk] = sv
        elif isinstance(sv, float):
          if sv == sv and abs(sv) != float("inf"):
            sub[sk] = sv
        else:
          sub[sk] = sv
      cleaned[key] = sub
    else:
      cleaned[key] = val
  return cleaned


class BaseRunner[CfgT: BaseRunnerCfg]:
  """Base class with shared initialization for all runners.

  Handles: env dimension extraction, representation creation, world model
  setup, replay buffer, action manager, and logger. Subclasses implement
  ``_init_policy()`` for their specific policy setup.
  """

  cfg: CfgT

  def __init__(
    self,
    env,
    cfg: CfgT,
    task_id: str,
    registry_name: str | None = None,
    device: str = "cuda:0",
  ):
    self.env = env
    self.cfg = cfg
    self.task_id = task_id
    self.registry_name = registry_name
    self.device = device

    self._init_common()
    self._init_policy()

    self.logger = Logger(
      run_name=cfg.run_name,
      num_envs=env.num_envs,
      max_episode_length=env.max_episode_length,
      device=device,
    )

  def _init_common(self) -> None:
    wm = build_world_model(self.cfg, self.env, self.device)
    self._wm = wm
    self._representation = wm.representation
    self._dynamics = wm.dynamics
    self._sim_context = wm.sim_context
    self._num_goals = wm.num_goals
    self._num_actions = wm.num_actions

    if self.cfg.wandb_run_path is not None and is_primary():
      load_wandb_checkpoint(self.cfg.wandb_run_path, wm, self.device)

    self.action_manager = self.env.unwrapped.action_manager
    self.motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    self.motion = self.motion_cmd.motion

    self.replay_buffer = ReplayBuffer(
      schema=self._buffer_schema(),
      buffer_size=self.cfg.buffer_size,
      num_envs=self.env.num_envs,
      device=self.device,
    )
    self.world_model_learner = WorldModelLearner(
      self._dynamics, self._representation, self.cfg.wm, device=self.device
    )

    self._pending_norm_updates: list[tuple] = []
    self._sim_history: torch.Tensor | None = None
    self._nan_env_resets = 0
    self._nan_guard_warnings = 0

  def _seed_sim_history(self) -> None:
    """Seed the real-sim obs-history ring with the noised current sensor."""
    if self.cfg.history_length == 1:
      return
    seed = self._representation.add_proprio_noise(
      self.env.get_observations()["actor"].to(self.device)
    )
    self._sim_history = seed.unsqueeze(1).repeat(1, self.cfg.history_length, 1)

  def _collection_history(self, sensor: torch.Tensor) -> torch.Tensor:
    """The ``(B, history_length, sensor_dim)`` window for a real-sim actor step.
    history_length > 1 needs ``_seed_sim_history()`` first."""
    if self.cfg.history_length == 1:
      return sensor.unsqueeze(1)
    assert self._sim_history is not None
    return self._sim_history

  def _advance_sim_history(self, next_actor: torch.Tensor, dones: torch.Tensor) -> None:
    """Append the noised next sensor; rows whose episode just reset repeat that
    single realization, matching the warm-start padding."""
    if self.cfg.history_length == 1:
      return
    assert self._sim_history is not None
    next_sensor = self._representation.add_proprio_noise(next_actor)
    shifted = torch.cat([self._sim_history[:, 1:], next_sensor.unsqueeze(1)], dim=1)
    reset = dones.bool().view(-1, 1, 1)
    self._sim_history = torch.where(reset, next_sensor.unsqueeze(1), shifted)

  def _policy_input_dims(self) -> tuple[int, int]:
    """Compute actor and critic input dimensions from the representation."""
    actor_dim = self._representation.actor_obs_dim(
      self._num_actions, self._num_goals, self.cfg.history_length
    )
    critic_dim = (
      self._representation.rep_state_dim
      + self._num_goals
      + self._sim_context.output_dim
    )
    return actor_dim, critic_dim

  def _build_mlp(
    self,
    name: str,
    input_dim: int,
    output_dim: int,
    hidden_dims: tuple[int, ...],
    **kwargs: object,
  ) -> nn.Module:
    """Build an MLPModel with input obs normalization."""
    obs = TensorDict(
      {name: torch.zeros(1, input_dim, device=self.device)},
      batch_size=[1],
      device=self.device,
    )
    return MLPModel(
      obs=obs,
      obs_groups={name: [name]},
      obs_set=name,
      output_dim=output_dim,
      hidden_dims=hidden_dims,
      obs_normalization=True,
      **kwargs,
    ).to(self.device)

  def _create_wm_env(self, batch_size: int) -> MotionTrackingEnv:
    """Create a :class:`MotionTrackingEnv` bound to this runner's world model and buffer."""
    return MotionTrackingEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=batch_size,
      replay_buffer=self.replay_buffer,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
    )

  @property
  def _stores_actor_obs(self) -> bool:
    """The buffer carries the real sensor only for its sole reader, the
    history warm-start (``WorldModelEnv.sample_initial_states``)."""
    return (
      self._representation.actor_obs_mode == "proprio" and self.cfg.history_length > 1
    )

  def _buffer_schema(self) -> dict[str, FieldSpec]:
    """Override to customize the replay buffer schema (e.g. extra fields)."""
    schema = {
      "state": FieldSpec(self._representation.full_state_dim),
      "action": FieldSpec(self._num_actions),
      "prev_action": FieldSpec(self._num_actions),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    }
    if self._stores_actor_obs:
      schema["actor_obs"] = FieldSpec(
        self._representation.proprio_obs_dim(self._num_actions)
      )
    schema["sim_ctx"] = FieldSpec(self._sim_context.output_dim)
    return schema

  def _init_policy(self) -> None:
    """Subclasses implement this to create their policy learner."""
    raise NotImplementedError

  def _step_and_store(
    self,
    actions: torch.Tensor,
    curr_states: torch.Tensor,
    actor_td: TensorDict | None = None,
    extra_fields: dict[str, torch.Tensor] | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, object]]:
    """Step the env and write the transition to the replay buffer.

    Guards against non-finite actions or simulation states so a single physics
    divergence can never poison the replay buffer or running normalizers.
    When given, finite rows of ``actor_td`` are queued for the actor-normalizer
    update.
    """
    motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
    motion_times = motion_cmd.time_steps.clone()

    bad_act = ~torch.isfinite(actions).all(dim=-1)
    safe_actions = torch.where(bad_act.unsqueeze(-1), 0.0, actions)
    raw_actions = safe_actions.detach().clone()
    prev_action = self.action_manager.action.clone()

    next_obs, rewards, dones, extras = self.env.step(safe_actions)

    truncated = extras.get(
      "time_outs",
      torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device),
    ).to(self.device, dtype=torch.bool)
    terminated = dones.bool().to(self.device) & ~truncated

    bad_pre = bad_act | ~torch.isfinite(curr_states).all(dim=-1)
    bad_pre = bad_pre | ~torch.isfinite(prev_action).all(dim=-1)
    if extra_fields:
      for field_val in extra_fields.values():
        if field_val.is_floating_point():
          bad_pre = bad_pre | ~torch.isfinite(field_val).all(dim=-1)
    bad_post = ~torch.isfinite(rewards.to(self.device))
    for key in ("full_state", "actor"):
      if key in next_obs:
        bad_post = bad_post | ~torch.isfinite(next_obs[key].to(self.device)).all(dim=-1)
    bad_any = bad_pre | bad_post

    store_states = curr_states
    store_extra = dict(extra_fields) if extra_fields else {}
    good_norm_mask: torch.Tensor | None = None

    if bad_any.any():
      num_bad = int(bad_any.sum().item())
      self._nan_env_resets = getattr(self, "_nan_env_resets", 0) + num_bad
      self._nan_guard_warnings = getattr(self, "_nan_guard_warnings", 0) + 1
      if self._nan_guard_warnings <= 5 or self._nan_guard_warnings % 100 == 0:
        print(
          f"[WARN] Non-finite transition detected in {num_bad} env(s) "
          f"(total={self._nan_env_resets}); sanitizing transition, skipping "
          "normalizer update for affected envs, and resetting diverged envs."
        )
      if bad_pre.any():
        store_states = torch.nan_to_num(curr_states, nan=0.0, posinf=0.0, neginf=0.0)
        prev_action = torch.nan_to_num(prev_action, nan=0.0, posinf=0.0, neginf=0.0)
        store_extra = {
          k: (
            torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)
            if v.is_floating_point()
            else v
          )
          for k, v in store_extra.items()
        }
      truncated = truncated | bad_any
      terminated = terminated & ~bad_any
      dones = dones | bad_any.to(dones.device, dtype=dones.dtype)
      rewards = torch.where(bad_any.to(rewards.device), 0.0, rewards)
      extras = _sanitize_extras(extras)
      extras["time_outs"] = truncated
      good_norm_mask = ~bad_any

      if bad_post.any():
        unwrapped = getattr(self.env, "unwrapped", None)
        reset_fn = getattr(unwrapped, "reset", None)
        if callable(reset_fn):
          bad_ids = bad_post.nonzero(as_tuple=False).squeeze(-1)
          reset_obs, _ = reset_fn(env_ids=bad_ids)
          next_obs = TensorDict(reset_obs, batch_size=[self.env.num_envs])
        else:
          for key in ("full_state", "actor"):
            if key in next_obs:
              next_obs[key] = torch.nan_to_num(
                next_obs[key], nan=0.0, posinf=0.0, neginf=0.0
              )

    fields: dict[str, torch.Tensor] = {
      "state": store_states,
      "action": raw_actions,
      "prev_action": prev_action,
      "motion_time": motion_times,
      "terminated": terminated,
      "truncated": truncated,
    }
    if store_extra:
      fields.update(store_extra)
    self.replay_buffer.insert(TensorDict(fields, batch_size=[self.env.num_envs]))

    if actor_td is not None:
      if good_norm_mask is None:
        self._pending_norm_updates.append(
          (
            store_states.clone(),
            raw_actions.clone(),
            actor_td.detach().clone(),
          )
        )
      elif good_norm_mask.any():
        self._pending_norm_updates.append(
          (
            store_states[good_norm_mask].clone(),
            raw_actions[good_norm_mask].clone(),
            actor_td.detach()[good_norm_mask].clone(),
          )
        )
    return next_obs, rewards, dones, extras

  def _flush_normalization(self) -> None:
    """Apply queued normalizer updates. Call outside ``inference_mode()``."""
    if not self._pending_norm_updates:
      return
    states, actions, actor_inputs = zip(*self._pending_norm_updates, strict=True)
    cat_states = torch.cat(states)
    cat_actions = torch.cat(actions)
    valid = torch.isfinite(cat_states).all(dim=-1) & torch.isfinite(cat_actions).all(
      dim=-1
    )
    if valid.all():
      self.world_model_learner.update_normalization(cat_states, cat_actions)
    elif valid.any():
      self.world_model_learner.update_normalization(
        cat_states[valid], cat_actions[valid]
      )
    self._update_actor_normalization(actor_inputs)
    self._pending_norm_updates.clear()

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    """Subclasses override to update the actor obs normalizer."""
    raise NotImplementedError

  def _create_log_dir(self, *extra_parts: str) -> Path:
    """Create and return a timestamped log directory."""
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    root = Path(os.environ.get("SUPERMIMIC_LOG_ROOT", "logs"))
    log_dir = root.joinpath(self.task_id, *extra_parts, timestamp)
    suffix = 1
    while True:
      try:
        log_dir.mkdir(parents=True)
        break
      except FileExistsError:
        suffix += 1
        log_dir = log_dir.with_name(f"{timestamp}-{suffix}")
    print(f"[INFO] Logging to {log_dir}")
    return log_dir

  def _init_wandb(self, log_dir: Path, name_suffix: str = "") -> None:
    """Initialize the W&B run and link the registry artifacts."""
    wandb_config = {
      "env_cfg": asdict(self.env.cfg),
      "runner_cfg": asdict(self.cfg),
    }

    if world_size() > 1:
      wandb_config["distributed"] = {
        "world_size": world_size(),
        "global_num_envs": self.env.num_envs * world_size(),
        "global_wm_batch_size": self.cfg.wm.batch_size * world_size(),
        "global_policy_batch_size": self.cfg.policy.batch_size * world_size(),
      }

    default_name = f"{self.task_id}{name_suffix}-{log_dir.name}"
    wandb.init(
      project=self.cfg.wandb_project,
      name=self.cfg.run_name or default_name,
      config=wandb_config,
    )

    if self.registry_name:
      api = wandb.Api()
      for name in self.registry_name.split(","):
        name = name.strip()
        if ":" not in name:
          name = name + ":latest"
        print(f"[INFO] Linking registry artifact: {name}")
        artifact = api.artifact(name)
        wandb.run.use_artifact(artifact)

  def _cleanup(self) -> None:
    """Close environment and finish W&B run."""
    env_close_fn = getattr(self.env, "close", None)
    if env_close_fn:
      env_close_fn()
    if is_primary():
      wandb.finish()


class SuperMimicRunner(BaseRunner[SuperMimicRunnerCfg]):
  """Trains WM + multi-encoder actor end-to-end via BPTT/AC.

  Slots are contiguous blocks of the env batch; each block routes through its
  task's encoder. Motion-tracking reward is the only reward path; tasks differ
  only in what goal modality their encoder consumes.
  """

  def _init_policy(self) -> None:
    smpl_frames = None
    smpl_wrist_frames = None
    if self.cfg.slot_mix.get("smpl", 0.0) > 0.0:
      if (
        self.cfg.slot_mix.get("velocity", 0.0) > 0.0
        and self.cfg.slot_mix.get("motion", 0.0) <= 0.0
      ):
        raise ValueError(
          "Mixing SMPL and velocity requires a positive motion slot fraction"
        )
      smpl_frames = load_smpl_frames(
        self.motion_cmd.cfg.motion_file, self.motion, self.device
      )
      if self.cfg.smpl_include_wrist:
        smpl_wrist_frames = load_smpl_wrist_frames(
          self.motion_cmd.cfg.motion_file, self.motion, self.device
        )
    self._smpl_frames = smpl_frames
    actor = build_actor(
      self.cfg,
      self._wm,
      self.device,
      smpl_frames,
      smpl_wrist_frames=smpl_wrist_frames,
    )
    if smpl_frames is not None:
      for size in (self.env.num_envs, self.cfg.policy.batch_size):
        for spec, (lo, hi) in zip(
          actor.task_specs, actor.slot_ranges(size), strict=True
        ):
          if lo == hi and self.cfg.slot_mix.get(spec.name, 0.0) > 0.0:
            raise ValueError(f"Batch size {size} leaves no slots for {spec.name}")
    self._active_task_specs = [
      ts for ts in actor.task_specs if self.cfg.slot_mix.get(ts.name, 0.0) > 0.0
    ]

    print("[INFO] Sim slot ranges:")
    for ts, (lo, hi) in zip(
      actor.task_specs, actor.slot_ranges(self.env.num_envs), strict=True
    ):
      print(f"  {ts.name}: [{lo}, {hi}) — goal_dim={ts.goal_dim}")
    _, critic_input_dim = self._policy_input_dims()
    critic = build_mlp(
      critic_input_dim,
      self.cfg.critic_hidden_dims,
      output_dim=1,
    ).to(self.device)

    sonic_aux: SonicAuxLoss | None = None
    has_sonic_aux_weights = (
      self.cfg.sonic_g1_recon_weight > 0.0
      or self.cfg.sonic_g1_smpl_latent_weight > 0.0
      or self.cfg.sonic_reencoded_smpl_g1_latent_weight > 0.0
    )
    if (
      len(self._active_task_specs) > 1
      and has_sonic_aux_weights
      and any(ts.name == actor._anchor for ts in self._active_task_specs)
    ):
      anchor_spec = next(ts for ts in actor.task_specs if ts.name == actor._anchor)
      sonic_aux = SonicAuxLoss(
        latent_dim=self.cfg.latent_dim,
        anchor_goal_dim=anchor_spec.goal_dim,
        kin_hidden_dims=self.cfg.kin_decoder_hidden_dims,
        g1_recon_weight=self.cfg.sonic_g1_recon_weight,
        g1_smpl_latent_weight=self.cfg.sonic_g1_smpl_latent_weight,
        reencoded_smpl_g1_latent_weight=self.cfg.sonic_reencoded_smpl_g1_latent_weight,
        detach_anchor=self.cfg.sonic_detach_anchor,
      ).to(self.device)
      print(
        "[INFO] SONIC aux losses enabled: "
        f"g1_recon={self.cfg.sonic_g1_recon_weight}, "
        f"g1_smpl_latent={self.cfg.sonic_g1_smpl_latent_weight}, "
        f"reencoded_smpl_g1_latent={self.cfg.sonic_reencoded_smpl_g1_latent_weight}, "
        f"detach_anchor={self.cfg.sonic_detach_anchor}, "
        f"kin_hidden_dims={self.cfg.kin_decoder_hidden_dims}"
      )

    # Each rank samples independently but begins with the same policy and world model.
    modules_to_broadcast: list[nn.Module] = [
      self._dynamics,
      self._sim_context,
      actor,
      critic,
    ]
    if sonic_aux is not None:
      modules_to_broadcast.append(sonic_aux)
    for module in modules_to_broadcast:
      broadcast_module(module)

    policy_cfg = self.cfg.policy

    self.wm_env = MultiTaskWorldModelEnv(
      dynamics=self._dynamics,
      representation=self._representation,
      env=self.env,
      batch_size=policy_cfg.batch_size,
      replay_buffer=self.replay_buffer,
      task_specs=self._active_task_specs,
      history_length=self.cfg.history_length,
      termination_softness=self.cfg.termination_softness,
      device=self.device,
      freeze_frame_prob=self.cfg.freeze_frame_prob,
      freeze_horizon=policy_cfg.horizon,
    )
    if torch.cuda.is_available():
      self.wm_env.step = torch.compile(self.wm_env.step)
      self.wm_env.reset = torch.compile(self.wm_env.reset)

    self._configure_reset_sampling()

    if isinstance(policy_cfg, ActorCriticPolicyLearnerCfg):
      self.policy_learner = ActorCriticPolicyLearner(
        actor, critic, self.wm_env, policy_cfg, device=self.device, sonic_aux=sonic_aux
      )
    else:
      self.policy_learner = BpttPolicyLearner(
        actor, self.wm_env, policy_cfg, device=self.device, sonic_aux=sonic_aux
      )

  def _build_sim_obs_td(
    self,
    rep_state: torch.Tensor,
    aux_state: torch.Tensor,
    sim_actor_obs: torch.Tensor,
    motion_times: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> TensorDict:
    proprio = self.cfg.actor_obs == "proprio"
    sensor = self._representation.compute_actor_sensor(
      rep_state,
      sim_ctx,
      aux_state=aux_state,
      sim_actor_obs=sim_actor_obs if proprio else None,
      noisy=proprio,
    )
    goals = {
      ts.name: ts.extract_training_goal(self.motion, motion_times, aux_state)
      for ts in self._active_task_specs
    }
    return build_actor_obs_td(goals, self._collection_history(sensor))

  def _configure_reset_sampling(self) -> None:
    self._sampler: ReturnSampler | None = None
    env_mode = self.motion_cmd.cfg.sampling_mode
    expected = (
      "external" if self.cfg.sampling_mode == "return" else self.cfg.sampling_mode
    )
    if env_mode != expected:
      raise RuntimeError(
        f"runner sampling_mode='{self.cfg.sampling_mode}' needs the motion command "
        f"in '{expected}' mode but the env was built with '{env_mode}'; resolve it "
        "into the env cfg before env creation ('external' also needs an mjlab with "
        "MotionCommand external-mode support)"
      )
    if self.cfg.sampling_mode != "return":
      if self.cfg.return_sampler.high_value_share > 0.0:
        raise ValueError(
          "return_sampler.high_value_share > 0 requires sampling_mode='return', "
          f"got '{self.cfg.sampling_mode}'"
        )
      return

    prior_probs = None
    high_value_mask = None
    rs_cfg = self.cfg.return_sampler
    if rs_cfg.high_value_share > 0.0:
      prior_result = build_high_value_posture_prior(
        self.motion,
        self.motion_cmd.bin_count,
        smpl_frames=getattr(self, "_smpl_frames", None),
        category_weights=rs_cfg.high_value_weights,
        lead_in_bins=rs_cfg.high_value_lead_in_bins,
        lead_in_weight=rs_cfg.high_value_lead_in_weight,
        device=self.device,
      )
      if prior_result is None:
        if is_primary():
          print(
            "[WARN] High-value posture oversampling matched 0 bins; "
            "falling back to standard ReturnSampler."
          )
      else:
        prior_probs = prior_result.prior_probs
        high_value_mask = prior_result.support_mask
        if is_primary():
          print(
            format_posture_prior_summary(
              prior_result,
              rs_cfg.high_value_share,
              rs_cfg.high_value_lead_in_bins,
            )
          )

    self._sampler = ReturnSampler(
      cfg=rs_cfg,
      bin_count=self.motion_cmd.bin_count,
      frame_count=self.motion.time_step_total,
      num_envs=self.env.num_envs,
      max_step_reward=self.wm_env.max_step_reward,
      device=self.device,
      prior_probs=prior_probs,
      high_value_mask=high_value_mask,
    )
    if prior_probs is not None:
      self.motion_cmd.set_sampling_distribution(self._sampler.initial_distribution())

  def step(self) -> int:
    with torch.inference_mode():
      obs = self.env.get_observations()
      curr_states = obs["full_state"].to(self.device)
      sim_actor_obs = obs["actor"].to(self.device)

      # Pre-step frames; env.step() advances time_steps in place.
      motion_times = self.motion_cmd.time_steps.to(self.device).clone()

      rep_state = self._representation.represent(curr_states)
      aux_state = self._representation.extract_aux_state(curr_states)
      sim_ctx = self._sim_context.read(self.env.unwrapped)
      actor_td = self._build_sim_obs_td(
        rep_state, aux_state, sim_actor_obs, motion_times, sim_ctx
      )

      actions = self.policy_learner.actor(actor_td)

      extra_fields = {"sim_ctx": sim_ctx}
      if self._stores_actor_obs:
        extra_fields["actor_obs"] = sim_actor_obs

      next_obs, rewards, dones, extras = self._step_and_store(
        actions,
        curr_states,
        actor_td=actor_td,
        extra_fields=extra_fields,
      )
      self._advance_sim_history(next_obs["actor"].to(self.device), dones)
      terminated = self.env.unwrapped.termination_manager.terminated
      self.logger.process_env_step(rewards, terminated, extras)

      if self._sampler is not None:
        # A failure on a step that also times out counts as the time-out.
        manager = self.env.unwrapped.termination_manager
        truncated = extras.get("time_outs", manager.time_outs).to(
          self.device, torch.bool
        )
        clip_end = manager.get_term("motion_end").to(self.device, torch.bool)
        weights = self._sampler.record(
          motion_times,
          rewards,
          terminated.to(self.device, torch.bool) & ~truncated,
          clip_end,
          truncated & ~clip_end,
        )
        if weights is not None:
          self.motion_cmd.set_sampling_distribution(weights)

    self._flush_normalization()
    return self.env.num_envs

  def _update_actor_normalization(self, actor_inputs: tuple[TensorDict, ...]) -> None:
    self.policy_learner.actor.train()
    for actor_td in actor_inputs:
      valid = _finite_rows_td(actor_td)
      if valid.all():
        self.policy_learner.actor.update_normalization(actor_td)
      elif valid.any():
        self.policy_learner.actor.update_normalization(actor_td[valid])

  def release_update_graphs(self) -> None:
    """Destroy CUDA graphs while their NCCL communicator is still active."""
    self.policy_learner._captured_update.close()
    self.world_model_learner._captured_update.close()

  def _save_checkpoint(self, checkpoint_dir: Path) -> list[str]:
    assert wandb.run is not None  # _init_wandb ran before the loop
    with TemporaryDirectory(prefix=".checkpoint-", dir=checkpoint_dir.parent) as tmp:
      staging = Path(tmp)
      files = ["world_model.pt", "actor.pt"]
      torch.save(self._wm.bundle(), staging / "world_model.pt")
      torch.save(self.policy_learner.actor.state_dict(), staging / "actor.pt")
      critic = getattr(self.policy_learner, "critic", None)
      if critic is not None:
        torch.save(critic.state_dict(), staging / "critic.pt")
        files.append("critic.pt")
      sonic_aux = getattr(self.policy_learner, "sonic_aux", None)
      if sonic_aux is not None and any(True for _ in sonic_aux.parameters()):
        torch.save(sonic_aux.state_dict(), staging / "sonic_aux.pt")
        files.append("sonic_aux.pt")
      # Skip ONNX export on huge datasets.
      if (
        self._representation.actor_obs_mode == "proprio"
        and self.motion.time_step_total <= 15_000
      ):
        onnx_files = export_actor_as_onnx(
          actor=self.policy_learner.actor,
          env=self.env.unwrapped,
          path=str(staging),
          run_name=wandb.run.name,
          term_widths=self._representation.proprio_term_widths(self._num_actions),
        )
        files.extend(Path(path).name for path in onnx_files)
      staging.rename(checkpoint_dir)
    print(f"[INFO] Saved checkpoint: {checkpoint_dir}")
    return [str(checkpoint_dir / name) for name in files]

  def run(self) -> None:
    if self.cfg.log_interval <= 0 or self.cfg.save_interval <= 0:
      raise ValueError("log_interval and save_interval must be positive")
    log_dir = self._create_log_dir() if is_primary() else None
    if log_dir is not None:
      self._init_wandb(log_dir)

    self.env.reset()
    self._seed_sim_history()

    print(f"[INFO] Starting training loop for {self.cfg.max_iterations} iterations...")

    should_train = Ratio(
      self.env.num_envs
      / self.cfg.wm.num_batches
      / self.cfg.wm.batch_size
      / self.cfg.wm.horizon
      * self.cfg.replay_ratio
    )

    num_collected_steps = 0
    start_time = time.time()
    wm_learn_time = 0.0
    policy_learn_time = 0.0
    loss_dict: dict[str, float | torch.Tensor] = {}
    last_step = self.cfg.max_iterations - 1
    last_log_step = last_step // self.cfg.log_interval
    uploader = ThreadPoolExecutor(max_workers=1)
    upload: Future | None = None

    for step in range(self.cfg.max_iterations):
      num_collected_steps += self.step()

      for _ in range(should_train(step)):
        if self.replay_buffer.num_transitions < self.cfg.wm.horizon:
          continue

        data = self.replay_buffer.sample_batches(
          self.cfg.wm.horizon,
          self.cfg.wm.batch_size,
          self.cfg.wm.num_batches,
          fields=("state", "action", "sim_ctx"),
        )

        start_wm_time = time.time()
        wm_logs = self.world_model_learner.update(data)
        wm_learn_time += time.time() - start_wm_time

        start_policy_time = time.time()
        policy_logs = self.policy_learner.update()
        policy_learn_time += time.time() - start_policy_time

        loss_dict.update(wm_logs)
        loss_dict.update(policy_logs)

      log_step, offset = divmod(step, self.cfg.log_interval)
      final_step = step == last_step
      # Emit the last log step after the final update so it matches the snapshot.
      if not final_step and (offset != 0 or log_step == last_log_step):
        continue

      elapsed_time = time.time() - start_time
      total_train_time = wm_learn_time + policy_learn_time
      collect_time = elapsed_time - total_train_time
      if self._sampler is not None and self._sampler.last_high_value_prob is not None:
        loss_dict["Sampling/high_value_prob"] = self._sampler.last_high_value_prob
      if self._nan_env_resets > 0:
        loss_dict["Perf/nan_env_resets"] = float(self._nan_env_resets)
      self.logger.log(
        it=log_step,
        total_it=last_log_step + 1,
        collect_time=collect_time,
        wm_learn_time=wm_learn_time,
        policy_learn_time=policy_learn_time,
        loss_dict=loss_dict,
        num_collected_steps=num_collected_steps,
      )
      start_time = time.time()
      wm_learn_time = 0.0
      policy_learn_time = 0.0
      num_collected_steps = 0

      save_checkpoint = final_step or (
        log_step > 0 and log_step % self.cfg.save_interval == 0
      )
      if log_dir is not None and save_checkpoint:
        if upload is not None:
          upload.result()
        files = self._save_checkpoint(log_dir / f"step_{log_step}")
        upload = uploader.submit(log_model_artifact, files)

    uploader.shutdown()
    self._cleanup()
