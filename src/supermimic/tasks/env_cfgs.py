"""Environment configurations for SuperMimic representations."""

from __future__ import annotations

from dataclasses import replace
from typing import cast

import mjlab.envs.mdp as mdp
import torch
from mjlab.asset_zoo.robots import G1_ACTION_SCALE
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.tasks.tracking.mdp.commands import MotionCommand
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from supermimic.representations import (
  PROPRIO_NOISE_HALF_WIDTHS,
  assemble_anchor_window,
  motion_anchor_window,
  motion_goal_window,
)
from supermimic.utils.g1_dds_bridge import G1_JOINTS
from supermimic.utils.g1_dex3 import HandModel, get_g1_dex3_robot_cfg
from supermimic.utils.sonic_idle_policy import (
  SONIC_ACTION_SCALE,
  SONIC_ARMATURE,
  SONIC_KD,
  SONIC_KP,
)

_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")


def _make_asset_obs_fn(attr_name: str, *, subtract_origins: bool = False):
  """Factory for observation terms that read a single asset data attribute."""

  def fn(
    env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
  ) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    val = getattr(asset.data, attr_name)
    return val - env.scene.env_origins if subtract_origins else val

  return fn


root_pos = _make_asset_obs_fn("root_link_pos_w", subtract_origins=True)
root_ori = _make_asset_obs_fn("root_link_quat_w")
root_lin_vel = _make_asset_obs_fn("root_link_lin_vel_w")
root_ang_vel = _make_asset_obs_fn("root_link_ang_vel_w")
joint_pos = _make_asset_obs_fn("joint_pos")
joint_vel = _make_asset_obs_fn("joint_vel")


# ---------------------------------------------------------------------------
# Maximal coordinate observation terms
# ---------------------------------------------------------------------------


def _make_body_obs_fn(attr_name: str, *, subtract_origins: bool = False):
  """Factory for observation terms that read a MotionCommand body attribute."""

  def fn(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    command = cast(MotionCommand, env.command_manager.get_term(command_name))
    val = getattr(command, attr_name)
    if subtract_origins:
      val = val - env.scene.env_origins.unsqueeze(1)
    return val.reshape(env.num_envs, -1)

  return fn


body_pos_w = _make_body_obs_fn("robot_body_pos_w", subtract_origins=True)
body_quat_w = _make_body_obs_fn("robot_body_quat_w")
body_lin_vel_w = _make_body_obs_fn("robot_body_lin_vel_w")
body_ang_vel_w = _make_body_obs_fn("robot_body_ang_vel_w")


def motion_command_window(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Goal command: joint targets over a future window of reference frames."""
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  return motion_goal_window(command.motion, command.time_steps)


def _motion_anchor_rel(
  env: ManagerBasedRlEnv, command_name: str
) -> tuple[torch.Tensor, torch.Tensor]:
  """Windowed motion anchor as ``(rel_pos, rel_ori)`` in the robot root frame.

  ``env_origins`` is added so the motion anchor shares ``robot_anchor_pos_w``'s
  world frame before the relative transform.
  """
  command = cast(MotionCommand, env.command_manager.get_term(command_name))
  target_pos, target_quat = motion_anchor_window(command.motion, command.time_steps)
  target_pos = target_pos + env.scene.env_origins[:, None, :]
  return assemble_anchor_window(
    command.robot_anchor_pos_w, command.robot_anchor_quat_w, target_pos, target_quat
  )


def motion_anchor_pos_b(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Windowed anchor translation relative to the robot root (world-model only)."""
  return _motion_anchor_rel(env, command_name)[0]


def motion_anchor_ori_b(
  env: ManagerBasedRlEnv, command_name: str = "motion"
) -> torch.Tensor:
  """Windowed anchor orientation (rot6d) relative to the robot root."""
  return _motion_anchor_rel(env, command_name)[1]


# ---------------------------------------------------------------------------
# Configuration factories
# ---------------------------------------------------------------------------


def _add_term(terms: dict[str, ObservationTermCfg], name: str, func, **params) -> None:
  """Insert a proprio term keyed by ``name``; noise pulled from the shared spec."""
  half = PROPRIO_NOISE_HALF_WIDTHS[name]
  kwargs: dict = {"func": func}
  if params:
    kwargs["params"] = params
  if half > 0:
    kwargs["noise"] = Unoise(n_min=-half, n_max=half)
  terms[name] = ObservationTermCfg(**kwargs)


def _sensor_actor_group() -> ObservationGroupCfg:
  """Sensor-only proprio for the actor — what the deployed robot reads.

  Layout: ``[projected_gravity(3), base_ang_vel(3), joint_pos_rel(N),
  joint_vel(N), actions(A)]``. Motion targets live in the ``goal`` group.
  ``enable_corruption=False``: noise is owned by
  ``representations.proprio_noise_bounds`` so train and BPTT rollout
  share one noise spec.
  """
  terms: dict[str, ObservationTermCfg] = {}
  _add_term(terms, "projected_gravity", mdp.projected_gravity)
  _add_term(terms, "base_ang_vel", mdp.builtin_sensor, sensor_name="robot/imu_ang_vel")
  _add_term(terms, "joint_pos", mdp.joint_pos_rel, biased=True)
  _add_term(terms, "joint_vel", mdp.joint_vel_rel)
  _add_term(terms, "actions", mdp.last_action)
  return ObservationGroupCfg(
    terms=terms, concatenate_terms=True, enable_corruption=False
  )


def _goal_obs_group() -> ObservationGroupCfg:
  """Goal group, layout ``[command, rel_pos, rel_ori]`` matching wm_goal.

  ``motion_anchor_pos_b`` (rel_pos) is world-model only; the deployed actor drops
  it by name (see the exporter), so pos and ori stay separate terms.
  """
  return ObservationGroupCfg(
    terms={
      "command": ObservationTermCfg(func=motion_command_window),
      "motion_anchor_pos_b": ObservationTermCfg(func=motion_anchor_pos_b),
      "motion_anchor_ori_b": ObservationTermCfg(func=motion_anchor_ori_b),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )


SONIC_MASS_DR_BODIES = (
  "torso_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
)
# Matches SONIC sonic_release/config.yaml randomize_rigid_body_mass on
# ``.*wrist_yaw.*|torso_link`` (scale in [0.8, 1.5]).
SONIC_MASS_DR_RANGE = (0.8, 1.5)
SONIC_PUSH_INTERVAL_RANGE_S = (4.0, 6.0)
G1_TORSO_COM_X_RANGE = (-0.04, 0.06)

# MuJoCo Warp's ``implicitfast`` integrator drops d(qfrc_bias)/d(qvel); with
# heavier Dex3-1 hands (0.781 kg, 4x inertia) downstream of the light 0.085 kg
# wrist_roll_link, fast arm swings destabilize at dt=5 ms. Using 2.5 ms x 8
# preserves the exact 50 Hz control rate while eliminating Coriolis blow-ups.
# Dex3-1 also adds 6 hand collision capsules (+40% candidate collision pairs
# over rubber hands: 707 vs 506); raising both nconmax (35 -> 64) and njmax
# (250 -> 512, raising sparse njmax_nnz from 9229 -> 11805) prevents
# BROADPHASE/NARROWPHASE/NEFC/NJMAX_NNZ overflows during contact-heavy squat,
# bend, and fall states (and avoids mujoco_warp 3.16's stale-rownnz sparse
# constraint bug on NEFC/NJMAX_NNZ overflow).
DEX3_PHYSICS_DT = 0.0025
DEX3_DECIMATION = 8
DEX3_NCONMAX = 64
DEX3_NJMAX = 512
RUBBER_PHYSICS_DT = 0.005
RUBBER_DECIMATION = 4
RUBBER_NCONMAX = 35
RUBBER_NJMAX = 250


@requires_model_fields("body_mass", "body_inertia", recompute=RecomputeLevel.set_const)
def body_mass_and_inertia(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  ranges: tuple[float, float],
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  operation: str = "scale",
) -> None:
  """Uniformly scale body mass and inertia together without touching body_ipos.

  Matches SONIC level0_4.yaml ``randomize_rigid_body_mass`` (scale in [0.8, 2.5],
  inertia scaled proportionally with mass) while keeping ``body_ipos`` untouched
  so it composes cleanly with ``base_com`` in any startup order.
  """
  if operation != "scale":
    raise ValueError(f"Unsupported body_mass_and_inertia operation: {operation!r}")

  asset = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.long)

  body_ids = asset_cfg.body_ids
  if isinstance(body_ids, slice):
    local_ids = torch.arange(len(asset.body_names), device=env.device, dtype=torch.long)
  else:
    local_ids = torch.as_tensor(body_ids, device=env.device, dtype=torch.long)
  entity_indices = asset.indexing.body_ids[local_ids].to(
    device=env.device, dtype=torch.long
  )

  env_grid, entity_grid = torch.meshgrid(env_ids, entity_indices, indexing="ij")

  def _default_values(field: str) -> torch.Tensor:
    default_field = env.sim.get_default_field(field)
    if field in env.sim.per_world_default_fields:
      return default_field[env_grid, entity_grid]
    values = default_field[entity_indices].unsqueeze(0)
    return values.expand((env_ids.numel(),) + values.shape[1:])

  def_mass = _default_values("body_mass")
  def_inertia = _default_values("body_inertia")
  lo, hi = ranges
  scale = torch.empty(
    (env_ids.numel(), entity_indices.numel()),
    device=env.device,
    dtype=def_mass.dtype,
  ).uniform_(lo, hi)

  env.sim.model.body_mass[env_grid, entity_grid] = def_mass * scale
  env.sim.model.body_inertia[env_grid, entity_grid] = def_inertia * scale.unsqueeze(-1)


def _align_hip_pitch_pd(cfg: ManagerBasedRlEnvCfg) -> None:
  """Align G1 thigh (hip_pitch) PD, armature, and action scale with SONIC."""
  robot = cfg.scene.entities["robot"]
  assert robot.articulation is not None
  hip_pitch_target = ".*_hip_pitch_joint"
  hip_pitch_idx = G1_JOINTS.index("left_hip_pitch_joint")
  hp_kp = SONIC_KP[hip_pitch_idx]
  hp_kd = SONIC_KD[hip_pitch_idx]
  hp_armature = SONIC_ARMATURE[hip_pitch_idx]
  hp_scale = SONIC_ACTION_SCALE[hip_pitch_idx]
  updated = []
  for actuator in robot.articulation.actuators:
    if hip_pitch_target not in actuator.target_names_expr:
      updated.append(actuator)
      continue
    other_targets = tuple(
      target for target in actuator.target_names_expr if target != hip_pitch_target
    )
    if other_targets:
      updated.append(replace(actuator, target_names_expr=other_targets))
    updated.append(
      replace(
        actuator,
        target_names_expr=(hip_pitch_target,),
        stiffness=hp_kp,
        damping=hp_kd,
        armature=hp_armature,
      )
    )
  robot.articulation = replace(robot.articulation, actuators=tuple(updated))

  joint_pos_action = cfg.actions.get("joint_pos")
  if isinstance(joint_pos_action, JointPositionActionCfg) and isinstance(
    joint_pos_action.scale, dict
  ):
    joint_pos_action.scale = {
      **joint_pos_action.scale,
      hip_pitch_target: hp_scale,
    }


def configure_g1_hand_model(
  cfg: ManagerBasedRlEnvCfg, hand_model: HandModel = "dex3"
) -> None:
  """Select G1's end-effector hand model (``'dex3'`` or legacy ``'rubber'``)."""
  cfg.scene.entities["robot"] = get_g1_dex3_robot_cfg(hand_model)
  if hand_model == "dex3":
    _align_hip_pitch_pd(cfg)
    cfg.sim.mujoco.timestep = DEX3_PHYSICS_DT
    cfg.decimation = DEX3_DECIMATION
    cfg.sim.nconmax = max(cfg.sim.nconmax or 0, DEX3_NCONMAX)
    cfg.sim.njmax = max(cfg.sim.njmax or 0, DEX3_NJMAX)
  else:
    joint_pos_action = cfg.actions.get("joint_pos")
    if isinstance(joint_pos_action, JointPositionActionCfg):
      joint_pos_action.scale = dict(G1_ACTION_SCALE)
    cfg.sim.mujoco.timestep = RUBBER_PHYSICS_DT
    cfg.decimation = RUBBER_DECIMATION
    cfg.sim.nconmax = RUBBER_NCONMAX
    cfg.sim.njmax = RUBBER_NJMAX


def gencoord_env_cfg(
  play: bool = False, *, hand_model: HandModel = "dex3"
) -> ManagerBasedRlEnvCfg:
  """Create generalized-coordinate world model environment configuration based on G1 tracking."""
  cfg = unitree_g1_flat_tracking_env_cfg(play=play)
  configure_g1_hand_model(cfg, hand_model)

  cfg.commands["motion"].anchor_body_name = "pelvis"

  cfg.observations["actor"] = _sensor_actor_group()

  # Add full state observation group
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "root_pos": ObservationTermCfg(func=root_pos),
      "root_ori": ObservationTermCfg(func=root_ori),
      "joint_pos": ObservationTermCfg(func=joint_pos),
      "root_lin_vel": ObservationTermCfg(func=root_lin_vel),
      "root_ang_vel": ObservationTermCfg(func=root_ang_vel),
      "joint_vel": ObservationTermCfg(func=joint_vel),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  # Add goal observation group
  cfg.observations["goal"] = _goal_obs_group()

  cfg.events = {
    name: term
    for name, term in cfg.events.items()
    if name in {"foot_friction", "base_com", "encoder_bias", "push_robot"}
  }
  if "base_com" in cfg.events:
    cfg.events["base_com"].params["ranges"] = {
      **cfg.events["base_com"].params["ranges"],
      0: G1_TORSO_COM_X_RANGE,
    }
  if "push_robot" in cfg.events:
    cfg.events["push_robot"].interval_range_s = SONIC_PUSH_INTERVAL_RANGE_S
  cfg.events["body_mass"] = EventTermCfg(
    mode="startup",
    func=body_mass_and_inertia,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=SONIC_MASS_DR_BODIES),
      "ranges": (1.0, 1.0) if play else SONIC_MASS_DR_RANGE,
      "operation": "scale",
    },
  )

  cfg.rewards.pop("self_collisions", None)
  # The self_collision ContactSensor is unused once its reward is removed;
  # dropping it avoids running per-substep _contact_match/_contact_sort kernels
  # and eliminates CONTACT_MATCH overflows (>64) on crumpled Dex3 poses.
  cfg.scene.sensors = tuple(
    sensor for sensor in cfg.scene.sensors if sensor.name != "self_collision"
  )
  cfg.rewards["joint_limit"].weight = -2.0
  # cfg.rewards.pop("motion_global_root_pos", None)
  # cfg.rewards.pop("motion_global_root_ori", None)

  cfg.terminations.pop("ee_body_pos", None)

  return cfg


def maxcoord_env_cfg(
  play: bool = False, *, hand_model: HandModel = "dex3"
) -> ManagerBasedRlEnvCfg:
  """Create maximal-coordinate world model environment configuration.

  Extends the base gencoord_env_cfg by replacing the full_state and goal
  observation groups with per-body maximal coordinate versions.
  """
  cfg = gencoord_env_cfg(play=play, hand_model=hand_model)

  # Override full state: per-body maximal coordinates
  # Layout: [body_pos(B*3), body_quat(B*4), body_lin_vel(B*3), body_ang_vel(B*3)]
  cfg.observations["full_state"] = ObservationGroupCfg(
    terms={
      "body_pos_w": ObservationTermCfg(
        func=body_pos_w,
        params={"command_name": "motion"},
      ),
      "body_quat_w": ObservationTermCfg(
        func=body_quat_w,
        params={"command_name": "motion"},
      ),
      "body_lin_vel_w": ObservationTermCfg(
        func=body_lin_vel_w,
        params={"command_name": "motion"},
      ),
      "body_ang_vel_w": ObservationTermCfg(
        func=body_ang_vel_w,
        params={"command_name": "motion"},
      ),
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  cfg.observations["goal"] = _goal_obs_group()

  return cfg
