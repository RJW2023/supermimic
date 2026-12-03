"""Shared 50 Hz SuperMimic controller for the simulated and physical G1."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply_inverse, quat_inv, quat_mul, yaw_quat

from supermimic.models import MultiEncoderAE
from supermimic.representations import (
  GOAL_REL_ORI_DIM,
  GOAL_REL_POS_DIM,
  NUM_GOAL_FRAMES,
  create_representation,
)
from supermimic.runners.run_config import (
  check_representation_matches,
  load_play_runner_cfg,
)
from supermimic.runners.supermimic_runner import build_actor_from_layout
from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_JOINT_DIM,
  SMPL_WRIST_FRAME_DIM,
  SMPL_WRIST_GOAL_DIM,
  build_smpl_goal,
)
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_JOINTS, NUM_MOTORS
from supermimic.utils.g1_dex3 import get_g1_dex3_robot_cfg, infer_checkpoint_hand_model
from supermimic.utils.helpers import quat_to_rot6d
from supermimic.utils.pico_input import PicoControl
from supermimic.utils.pico_protocol import PicoMode
from supermimic.utils.real_deploy_logger import TOKEN_DIM, StepDiagnostics
from supermimic.utils.sonic_idle_policy import (
  SONIC_KD,
  SONIC_KP,
  SonicIdlePolicy,
  has_sonic_release_policy,
)

NUM_STANDING_ACTIONS = G1_JOINTS.index("left_shoulder_pitch_joint")
_REAL_SONIC_ALIGNED_JOINTS = (
  "left_hip_pitch_joint",
  "right_hip_pitch_joint",
)
_POSE_INERTIAL_LINKS = (
  "waist_yaw_link",
  "waist_roll_link",
  "torso_link",
  "left_wrist_yaw_link",
  "right_wrist_yaw_link",
)


@dataclass(frozen=True)
class G1State:
  stamp: float
  quat: np.ndarray
  gyro: np.ndarray
  q: np.ndarray
  dq: np.ndarray
  robot_tick_ms: int = -1

  @property
  def upright(self) -> float:
    """Cosine between the pelvis up axis and world up."""
    return float(1.0 - 2.0 * np.dot(self.quat[1:3], self.quat[1:3]))

  @classmethod
  def from_values(
    cls, values: tuple[float, ...], *, robot_tick_ms: int = -1
  ) -> G1State | None:
    stamp, *state = values
    state_array = np.asarray(state, dtype=np.float32)
    quat = state_array[:4]
    norm = np.linalg.norm(quat)
    if not np.isfinite(state_array).all() or not 0.5 < norm < 1.5:
      return None
    return cls(
      stamp,
      quat / norm,
      state_array[4:7],
      *np.split(state_array[7:], 2),
      robot_tick_ms=robot_tick_ms,
    )


@dataclass(frozen=True)
class G1Targets:
  q: np.ndarray
  kp: np.ndarray
  kd: np.ndarray


def _load_pose_actor(
  directory: Path,
  default_joint_pos: torch.Tensor,
  device: str,
  *,
  encoder: str = "smpl",
) -> tuple[MultiEncoderAE, torch.Tensor]:
  if encoder not in ("smpl", "g1"):
    raise ValueError(f"Unsupported pose encoder {encoder!r}; expected 'smpl' or 'g1'")
  task_name = "motion" if encoder == "g1" else "smpl"
  state = torch.load(directory / "actor.pt", map_location="cpu", weights_only=True)
  bundle = torch.load(
    directory / "world_model.pt", map_location="cpu", weights_only=True
  )
  dynamics = bundle["dynamics"]
  task_id = "SuperMimic-GenCoord-G1"
  cfg = load_play_runner_cfg(task_id, directory, state, dynamics)
  check_representation_matches(task_id, cfg.representation)
  if cfg.actor_obs != "proprio":
    raise ValueError(f"{directory} needs a G1 proprioceptive actor")
  offsets = dynamics["action_offset"].flatten().to(device)
  if offsets.shape != default_joint_pos.shape or not offsets.allclose(
    default_joint_pos
  ):
    raise ValueError(f"{directory} action offsets do not match the G1 standing pose")
  scale = dynamics["action_scale"].flatten().to(device)
  if (
    scale.shape != default_joint_pos.shape or not (scale.isfinite() & (scale > 0)).all()
  ):
    raise ValueError(f"Invalid action scales in {directory}")

  rep = create_representation(
    cfg.representation,
    13 + 2 * NUM_MOTORS,
    NUM_MOTORS,
    CONTROL_DT,
    4,
    default_joint_pos,
    cfg.actor_obs,
  )
  num_goals = 2 * NUM_MOTORS * NUM_GOAL_FRAMES + GOAL_REL_ORI_DIM + GOAL_REL_POS_DIM
  actor = build_actor_from_layout(
    cfg, rep, num_goals, NUM_MOTORS, device, training=False
  )
  actor.load_state_dict(state)
  if task_name not in actor.encoders:
    raise ValueError(
      f"{directory} has no {encoder!r} ({task_name!r}) encoder "
      f"(available: {sorted(actor.encoders)})"
    )
  actor.set_slot_mix({task_name: 1.0})
  return actor.eval(), scale


def _load_smpl_actor(
  directory: Path, default_joint_pos: torch.Tensor, device: str
) -> tuple[MultiEncoderAE, torch.Tensor]:
  return _load_pose_actor(directory, default_joint_pos, device, encoder="smpl")


def build_motion_goal(
  window: torch.Tensor, robot_quat: torch.Tensor, pose_yaw: torch.Tensor
) -> torch.Tensor:
  """Build the 640-dim G1 ``motion`` encoder goal matching ``assemble_anchor_window``."""
  content = window[..., : 2 * NUM_MOTORS].reshape(window.shape[0], -1)
  target_quat = window[..., 2 * NUM_MOTORS :]
  aligned_quat = quat_mul(pose_yaw.unsqueeze(1).expand_as(target_quat), target_quat)
  rel_ori_q = quat_mul(
    quat_inv(robot_quat).unsqueeze(1).expand_as(aligned_quat), aligned_quat
  )
  rel_ori = quat_to_rot6d(rel_ori_q).reshape(window.shape[0], -1)
  return torch.cat((content, rel_ori), dim=-1)


class _G1StandingPolicy:
  """SONIC's decoupled standing policy with zero velocity and neutral arms."""

  name = "decoupled_wbc Balance.onnx"
  direct_init_handoff = False

  def __init__(self, sonic_root: Path, *, simulation: bool = False) -> None:
    import onnxruntime as ort
    import yaml

    robot_dir = sonic_root / "decoupled_wbc/sim2mujoco/resources/robots/g1"
    config = yaml.safe_load((robot_dir / "g1_gear_wbc.yaml").read_text())
    model = robot_dir / "policy/GR00T-WholeBodyControl-Balance.onnx"
    if not model.is_file():
      raise FileNotFoundError(f"SONIC's G1 standing model is missing: {model}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    self._session = ort.InferenceSession(
      str(model), options, providers=["CPUExecutionProvider"]
    )
    (model_input,) = self._session.get_inputs()
    self._input_name = model_input.name
    self._simulation = simulation

    self._offset = np.zeros(NUM_MOTORS, dtype=np.float32)
    self._offset[:NUM_STANDING_ACTIONS] = config["default_angles"]
    self._target = self._offset.copy()
    # Keep real-robot shoulder roll outside g1_supplemental_info's +/-0.19 torso limit.
    shoulder_roll = 0.12 if simulation else 0.20
    self._target[NUM_STANDING_ACTIONS:] = [
      0,
      shoulder_roll,
      0,
      0.05,
      0,
      0,
      0,
      0,
      -shoulder_roll,
      0,
      0.05,
      0,
      0,
      0,
    ]
    # Upper-body PD gains use SONIC's G1 simulator settings.
    self.kp = np.asarray([*config["kps"], *([100, 100, 40, 40, 20, 20, 20] * 2)])
    self.kd = np.asarray([*config["kds"], *([5, 5, 2, 2, 2, 2, 2] * 2)])
    self._action_scale = config["action_scale"]
    self._gyro_scale = config["ang_vel_scale"]
    self._pos_scale = config["dof_pos_scale"]
    self._vel_scale = config["dof_vel_scale"]

    # The SONIC Balance model observes 29 joints and predicts legs and waist.
    frame_size = 13 + 2 * NUM_MOTORS + NUM_STANDING_ACTIONS
    self._history = np.empty((config["obs_history_len"], frame_size), dtype=np.float32)
    (model_output,) = self._session.get_outputs()
    if (
      model_input.shape[-1] != self._history.size
      or model_output.shape[-1] != NUM_STANDING_ACTIONS
    ):
      raise ValueError(f"Unexpected G1 standing policy layout in {model}")
    self._frame = np.zeros(frame_size, dtype=np.float32)
    self._frame[3] = config["height_cmd"]
    self.reset()

  def reset(self) -> None:
    self._action = np.zeros(NUM_STANDING_ACTIONS, dtype=np.float32)
    self._history_ready = False

  def step(self, state: G1State, gravity: np.ndarray) -> np.ndarray:
    # [velocity command, height, torso RPY, gyro, gravity, q, dq, last action].
    self._frame[7:10] = state.gyro * self._gyro_scale
    self._frame[10:13] = gravity
    self._frame[13 : 13 + NUM_MOTORS] = (state.q - self._offset) * self._pos_scale
    self._frame[13 + NUM_MOTORS : 13 + 2 * NUM_MOTORS] = state.dq * self._vel_scale
    self._frame[-NUM_STANDING_ACTIONS:] = self._action
    if self._history_ready:
      self._history[:-1] = self._history[1:]
      self._history[-1] = self._frame
    elif self._simulation:
      self._history[:] = self._frame
      self._history_ready = True
    else:
      # Match decoupled_wbc G1GearWbcPolicy: zero-pad prior history slots on startup.
      self._history[:-1] = 0.0
      self._history[-1] = self._frame
      self._history_ready = True
    (action,) = self._session.run(
      None, {self._input_name: self._history.reshape(1, -1)}
    )
    self._action = np.asarray(action, dtype=np.float32).reshape(NUM_STANDING_ACTIONS)
    self._target[:NUM_STANDING_ACTIONS] = (
      self._offset[:NUM_STANDING_ACTIONS] + self._action * self._action_scale
    )
    return self._target


class G1TeleopPolicy:
  def __init__(
    self,
    sonic_root: Path,
    smpl_checkpoint: Path,
    device: str,
    *,
    action_noise: float = 0.0,
    simulation: bool = False,
    pose_encoder: str = "smpl",
    backend: str = "cpu",
    use_fp16: bool = False,
  ):
    if not isfinite(action_noise) or action_noise < 0.0:
      raise ValueError("action noise must be finite and nonnegative")
    if pose_encoder not in ("smpl", "g1"):
      raise ValueError(
        f"Unsupported pose_encoder {pose_encoder!r}; expected 'smpl' or 'g1'"
      )
    if backend not in ("auto", "trt", "cpu"):
      raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'trt', or 'cpu'")
    if simulation and backend == "trt":
      raise ValueError("TensorRT backend is only supported for real deployment")
    self._action_noise = action_noise
    self._simulation = simulation
    self._pose_encoder = pose_encoder
    self._pose_task = "motion" if pose_encoder == "g1" else "smpl"
    self.device = device
    self._pose_trt = None
    self._use_fp16 = use_fp16
    use_trt = False
    if not simulation and backend in ("auto", "trt"):
      from supermimic.utils.trt_runtime import is_trt_available

      if is_trt_available():
        use_trt = True
      elif backend == "trt":
        raise RuntimeError(
          "TensorRT GPU backend requested (--backend trt), but libsupermimic_trt.so "
          "or a CUDA GPU is unavailable. Run deploy/build-trt on the Jetson Orin G1."
        )
    self._inference_backend = (
      f"tensorrt_{'fp16' if use_fp16 else 'fp32'}" if use_trt else device
    )
    wm_path = smpl_checkpoint / "world_model.pt"
    wm_bundle = (
      torch.load(wm_path, map_location="cpu", weights_only=True)
      if wm_path.is_file()
      else None
    )
    self._hand_model = infer_checkpoint_hand_model(wm_bundle)
    robot = get_g1_dex3_robot_cfg(self._hand_model).build()
    model = robot.spec.compile()
    self.joint_names = names = robot.joint_names
    self._from_dds = [G1_JOINTS.index(name) for name in names]
    self._to_dds = [names.index(name) for name in G1_JOINTS]
    joint_ids = [model.joint(name).id for name in names]
    actuator_ids = [
      int(np.flatnonzero(model.actuator_trnid[:, 0] == joint_id).item())
      for joint_id in joint_ids
    ]
    self._default = self._tensor(
      model.keyframe("init_state").qpos[model.jnt_qposadr[joint_ids]]
    )
    self._encoder_bias = torch.zeros_like(self._default)
    if simulation:
      from supermimic.tasks.env_cfgs import gencoord_env_cfg

      # CCI playback disables per-step corruption but retains startup calibration.
      event = gencoord_env_cfg(play=True).events["encoder_bias"]
      self._encoder_bias.uniform_(*event.params["bias_range"])
    self._pose_gains = self._tensor(
      np.stack(
        (
          model.actuator_gainprm[actuator_ids, 0],
          -model.actuator_biasprm[actuator_ids, 2],
        )
      )
    )
    # Align thigh (hip pitch) PD gains with SONIC policy_parameters.hpp
    # (7520_22: Kp=99.098, Kd=6.309) for both real and simulated Pose deployment.
    for joint_name in _REAL_SONIC_ALIGNED_JOINTS:
      mj_idx = names.index(joint_name)
      dds_idx = G1_JOINTS.index(joint_name)
      self._pose_gains[0, mj_idx] = SONIC_KP[dds_idx]
      self._pose_gains[1, mj_idx] = SONIC_KD[dds_idx]
    # These links differ between the SONIC scene and the SMPL training model.
    self.pose_sim_inertials: dict[str, list[float]] = {}
    for name in _POSE_INERTIAL_LINKS:
      body = model.body(name)
      self.pose_sim_inertials[name] = np.concatenate(
        (body.mass, body.ipos, body.inertia, body.iquat)
      ).tolist()
    self.pose_sim_ankle_inertia = {
      name: float(model.dof_M0[model.jnt_dofadr[joint_id]])
      for name, joint_id in zip(names, joint_ids, strict=True)
      if "_ankle_" in name
    }
    self._effort = self._tensor(model.actuator_forcerange[actuator_ids, 1])
    self.pose_sim_effort_limits = dict(
      zip(names, model.actuator_forcerange[actuator_ids, 1].tolist(), strict=True)
    )
    self._lower, self._upper = self._tensor(model.jnt_range[joint_ids].T)
    if not simulation and has_sonic_release_policy(sonic_root):
      self._standing: _G1StandingPolicy | SonicIdlePolicy = SonicIdlePolicy(
        sonic_root, use_trt=use_trt, use_fp16=use_fp16
      )
    else:
      self._standing = _G1StandingPolicy(sonic_root, simulation=simulation)
    self._standing_gains = self._tensor(
      np.stack((self._standing.kp, self._standing.kd))[:, self._from_dds]
    )
    if pose_encoder == "smpl":
      self._pose_actor, self._scale = _load_smpl_actor(
        smpl_checkpoint, self._default, device
      )
    else:
      self._pose_actor, self._scale = _load_pose_actor(
        smpl_checkpoint, self._default, device, encoder=pose_encoder
      )
    encoders = getattr(self._pose_actor, "encoders", None)
    self._smpl_include_wrist = (
      pose_encoder == "smpl"
      and encoders is not None
      and "smpl" in encoders
      and encoders["smpl"][0].in_features == SMPL_WRIST_GOAL_DIM
    )
    self._smpl_frame_dim = (
      SMPL_WRIST_FRAME_DIM if self._smpl_include_wrist else SMPL_FRAME_DIM
    )
    if use_trt:
      if not isinstance(self._pose_actor, MultiEncoderAE):
        raise RuntimeError(
          "TensorRT backend requires a MultiEncoderAE checkpoint for pose inference"
        )
      from supermimic.utils.trt_runtime import TrtEngine, export_pose_actor_onnx

      onnx_path = export_pose_actor_onnx(
        self._pose_actor, self._pose_task, smpl_checkpoint
      )
      self._pose_trt = TrtEngine(onnx_path, use_fp16=use_fp16)
      if (
        self._pose_trt.input_names != ("goal", "history")
        or self._pose_trt.output_numel != NUM_MOTORS
      ):
        self._pose_trt.close()
        self._pose_trt = None
        raise RuntimeError(
          f"Unexpected TensorRT pose I/O layout for {onnx_path.name}"
        )
    self._gravity = self._tensor([[0.0, 0.0, -1.0]])
    self._history: deque[torch.Tensor] = deque(maxlen=self._pose_actor.history_length)
    if not simulation:
      # Trigger @torch.jit.script and runtime warmup before live control
      # starts so tick 0 on Jetson Orin does not stall.
      unit_q = self._tensor([[1.0, 0.0, 0.0, 0.0]])
      quat_apply_inverse(unit_q, self._gravity)
      quat_mul(yaw_quat(unit_q), quat_inv(yaw_quat(unit_q)))
      if pose_encoder == "g1":
        dummy_motion = torch.zeros(
          (1, NUM_GOAL_FRAMES, 2 * NUM_MOTORS + 4),
          dtype=torch.float32,
          device=self.device,
        )
        dummy_motion[..., 2 * NUM_MOTORS] = 1.0
        dummy_goal = build_motion_goal(dummy_motion, unit_q, unit_q)
      else:
        dummy_ref = torch.zeros(
          (1, NUM_GOAL_FRAMES, self._smpl_frame_dim),
          dtype=torch.float32,
          device=self.device,
        )
        dummy_ref[..., SMPL_JOINT_DIM] = 1.0
        dummy_goal = build_smpl_goal(dummy_ref, unit_q)
      if self._pose_trt is not None:
        dummy_hist = np.zeros(
          (1, self._pose_actor.history_length, 6 + 3 * NUM_MOTORS),
          dtype=np.float32,
        )
        self._pose_trt.run(dummy_goal.detach().cpu().numpy(), dummy_hist)
      elif isinstance(self._pose_actor, MultiEncoderAE):
        with torch.inference_mode():
          dummy_hist = torch.zeros(
            (1, self._pose_actor.history_length, 6 + 3 * NUM_MOTORS),
            dtype=torch.float32,
            device=self.device,
          )
          self._pose_actor(build_actor_obs_td({self._pose_task: dummy_goal}, dummy_hist))
    self.reset()

  def _tensor(self, value) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32, device=self.device)

  def reset(self) -> None:
    self._standing.reset()
    self._history.clear()
    self._last_action = torch.zeros_like(self._default)
    self._last_command: torch.Tensor | None = None
    self._smpl_reference: torch.Tensor | None = None
    self._mode = PicoMode.OFF
    self._pose_revision = None
    self._last_step_info: StepDiagnostics | None = None

  def seed_command(self, q, kp, kd) -> None:
    """Seed the handoff command from SONIC InitControl before entering Planner."""
    self.reset()
    q_dds = np.asarray(q, dtype=np.float32)
    kp_dds = np.asarray(kp, dtype=np.float32)
    kd_dds = np.asarray(kd, dtype=np.float32)
    self._last_command = self._tensor(
      np.stack((q_dds, kp_dds, kd_dds))[:, self._from_dds]
    )

  @property
  def standing_policy_name(self) -> str:
    return self._standing.name

  @property
  def inference_backend(self) -> str:
    return self._inference_backend

  @property
  def smpl_include_wrist(self) -> bool:
    return self._smpl_include_wrist

  @property
  def smpl_frame_dim(self) -> int:
    return self._smpl_frame_dim

  @property
  def hand_model(self) -> str:
    return self._hand_model

  def close(self) -> None:
    if self._pose_trt is not None:
      self._pose_trt.close()
      self._pose_trt = None
    if isinstance(self._standing, SonicIdlePolicy):
      self._standing.close()

  @property
  def last_step_info(self) -> StepDiagnostics | None:
    return self._last_step_info

  @property
  def smpl_reference(self) -> np.ndarray | None:
    if self._smpl_reference is not None:
      return self._smpl_reference.to(dtype=torch.float16, device="cpu").numpy()
    return None

  @torch.inference_mode()
  def step(self, state: G1State, control: PicoControl, now: float) -> G1Targets:
    q = self._tensor(state.q[self._from_dds])
    dq = self._tensor(state.dq[self._from_dds])
    root = self._tensor(state.quat).unsqueeze(0)
    window = None
    if control.mode == PicoMode.POSE:
      assert control.window is not None
      window = self._tensor(control.window).unsqueeze(0)
    gains = self._pose_gains if window is not None else self._standing_gains
    new_pose = window is not None and control.pose_revision != self._pose_revision
    if control.mode != self._mode or new_pose:
      self._blend_from = (
        torch.cat((q.unsqueeze(0), gains))
        if self._last_command is None
        else self._last_command
      )
      direct_handoff = (
        window is None
        and self._mode == PicoMode.OFF
        and self._last_command is not None
        and self._standing.direct_init_handoff
        and torch.allclose(self._last_command[1:], gains, atol=1e-2)
      )
      if direct_handoff:
        self._blend_time = 0.0
      elif self._mode == PicoMode.OFF and self._last_command is None:
        self._blend_time = 0.6
      else:
        self._blend_time = 0.25
      self._switched_at = now
      if window is not None:
        self._history.clear()
        self._last_action = torch.zeros_like(self._default)
        quat_offset = SMPL_JOINT_DIM if self._pose_encoder == "smpl" else 2 * NUM_MOTORS
        self._pose_yaw = quat_mul(
          yaw_quat(root), quat_inv(yaw_quat(window[:, 0, quat_offset : quat_offset + 4]))
        )
        self._pose_revision = control.pose_revision
      else:
        self._standing.reset()
      self._mode = control.mode

    gravity = quat_apply_inverse(root, self._gravity).squeeze(0)
    if window is not None:
      sensor = torch.cat(
        (
          gravity,
          self._tensor(state.gyro),
          (q + self._encoder_bias) - self._default,
          dq,
          self._last_action,
        )
      )
      if self._history:
        self._history.append(sensor)
      else:
        self._history.extend([sensor] * self._pose_actor.history_length)
      history = torch.stack(list(self._history)).unsqueeze(0)
      if self._pose_encoder == "g1":
        self._smpl_reference = None
        goal = build_motion_goal(window, root, self._pose_yaw)
      else:
        roots = window[..., SMPL_JOINT_DIM:SMPL_FRAME_DIM]
        roots = quat_mul(self._pose_yaw.unsqueeze(1).expand_as(roots), roots)
        parts = [window[..., :SMPL_JOINT_DIM], roots]
        if self._smpl_include_wrist:
          if window.shape[-1] != SMPL_WRIST_FRAME_DIM:
            raise ValueError(
              f"SMPL checkpoint requires {SMPL_WRIST_FRAME_DIM}-dim frames "
              f"(including 6-DOF wrist targets), got {window.shape[-1]}"
            )
          parts.append(window[..., SMPL_FRAME_DIM:SMPL_WRIST_FRAME_DIM])
        reference = torch.cat(parts, dim=-1)
        self._smpl_reference = reference[0, 0]
        goal = build_smpl_goal(reference, root)
      if self._pose_trt is not None:
        action_np = self._pose_trt.run(
          goal.detach().cpu().numpy(),
          history.detach().cpu().numpy(),
        )
        action = torch.from_numpy(action_np).to(dtype=torch.float32, device=self.device)
      else:
        action = self._pose_actor(build_actor_obs_td({self._pose_task: goal}, history))[0]
      if self._action_noise > 0.0:
        action = action + torch.randn_like(action) * self._action_noise
      # Play observes the simulator action before PD target interpolation.
      self._last_action = action
      target = (self._default + self._scale * action) - self._encoder_bias
    else:
      self._smpl_reference = None
      standing = self._standing.step(state, gravity.cpu().numpy())
      target = self._tensor(standing[self._from_dds])

    blend = (
      1.0
      if self._blend_time <= 0.0
      else min(1.0, (now - self._switched_at) / self._blend_time)
    )
    command = self._blend_from.lerp(torch.cat((target.unsqueeze(0), gains)), blend)
    if not command.isfinite().all():
      raise RuntimeError("SuperMimic produced a non-finite G1 target")
    # In simulated Pose, the actuator enforces effort limits at each physics step.
    # On real G1, keep joint-range clamping without dynamically scaling Kp/Kd.
    effort_scale_min = 1.0
    if window is None or not self._simulation:
      target, kp, kd = command
      target = target.clamp(self._lower, self._upper)
      if self._simulation:
        effort = kp * (target - q) - kd * dq
        gain = (self._effort / effort.abs().clamp_min(1e-6)).clamp_max(1.0)
        effort_scale_min = float(gain.min().item())
        kp = kp * gain
        kd = kd * gain
      command = torch.stack((target, kp, kd))
    self._last_command = command
    if not self._simulation:
      if window is not None:
        raw_action = self._last_action.detach().cpu().numpy()
        token_state = np.zeros(TOKEN_DIM, dtype=np.float32)
        ori6 = np.zeros(6, dtype=np.float32)
        init_heading = np.zeros(4, dtype=np.float32)
      elif isinstance(self._standing, SonicIdlePolicy):
        raw_action = self._standing.last_action
        token_state = self._standing.last_token
        ori6 = self._standing.last_ori6
        init_heading = (
          np.zeros(4, dtype=np.float32)
          if self._standing.init_heading is None
          else self._standing.init_heading.astype(np.float32)
        )
      else:
        raw_action = np.zeros(NUM_MOTORS, dtype=np.float32)
        raw_action[:NUM_STANDING_ACTIONS] = self._standing._action
        token_state = np.zeros(TOKEN_DIM, dtype=np.float32)
        ori6 = np.zeros(6, dtype=np.float32)
        init_heading = np.zeros(4, dtype=np.float32)
      self._last_step_info = StepDiagnostics(
        raw_action=raw_action.copy(),
        token_state=token_state.copy(),
        ori6=ori6.copy(),
        init_heading=init_heading.copy(),
        gravity=gravity.detach().cpu().numpy().copy(),
        blend=float(blend),
        effort_scale_min=effort_scale_min,
      )
    return G1Targets(*command[:, self._to_dds].cpu().numpy())
