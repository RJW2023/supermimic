"""SONIC native Idle standing policy for real Unitree G1 deployment.

Mirrors ``gear_sonic_deploy/src/g1/g1_deploy_onnx_ref``:
- Motor constants, default standing angles, PID gains, joint permutations, and
  action scales from ``include/policy_parameters.hpp``.
- Mode-0 (``g1``) encoder + decoder observation layout from
  ``policy/release/observation_config.yaml`` and ``src/g1_deploy_onnx_ref.cpp``.
- Heading-aligned static standing reference (``SONIC_DEFAULT_Q``, zero joint
  velocities, upright root orientation aligned to the robot's entry yaw).
"""

from __future__ import annotations

import os
from math import pi
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
  from supermimic.utils.g1_teleop_policy import G1State

NUM_MOTORS = 29
SONIC_INIT_DURATION = 3.0

# Exact motor constants and PID gains from SONIC policy_parameters.hpp (DDS / MuJoCo order).
_ARMATURE_5020 = 0.003609725
_ARMATURE_7520_14 = 0.010177520
_ARMATURE_7520_22 = 0.025101925
_ARMATURE_4010 = 0.00425
_NATURAL_FREQ = 10.0 * 2.0 * pi
_DAMPING_RATIO = 2.0

_STIFFNESS_5020 = _ARMATURE_5020 * _NATURAL_FREQ**2
_STIFFNESS_7520_14 = _ARMATURE_7520_14 * _NATURAL_FREQ**2
_STIFFNESS_7520_22 = _ARMATURE_7520_22 * _NATURAL_FREQ**2
_STIFFNESS_4010 = _ARMATURE_4010 * _NATURAL_FREQ**2

_EFFORT_5020 = 25.0
_EFFORT_7520_14 = 88.0
_EFFORT_7520_22 = 139.0
_EFFORT_4010 = 5.0

_SONIC_ARMATURE = (
  (
    _ARMATURE_7520_22,
    _ARMATURE_7520_22,
    _ARMATURE_7520_14,
    _ARMATURE_7520_22,
    2.0 * _ARMATURE_5020,
    2.0 * _ARMATURE_5020,
  )
  * 2
  + (_ARMATURE_7520_14, 2.0 * _ARMATURE_5020, 2.0 * _ARMATURE_5020)
  + ((_ARMATURE_5020,) * 5 + (_ARMATURE_4010,) * 2) * 2
)
SONIC_ARMATURE: tuple[float, ...] = _SONIC_ARMATURE

SONIC_DEFAULT_Q: tuple[float, ...] = (
  (-0.312, 0.0, 0.0, 0.669, -0.363, 0.0) * 2
  + (0.0, 0.0, 0.0)
  + (0.2, 0.2, 0.0, 0.6, 0.0, 0.0, 0.0)
  + (0.2, -0.2, 0.0, 0.6, 0.0, 0.0, 0.0)
)
SONIC_KP: tuple[float, ...] = tuple(a * _NATURAL_FREQ**2 for a in _SONIC_ARMATURE)
SONIC_KD: tuple[float, ...] = tuple(
  2.0 * _DAMPING_RATIO * a * _NATURAL_FREQ for a in _SONIC_ARMATURE
)

_SCALE_5020 = 0.25 * _EFFORT_5020 / _STIFFNESS_5020
_SCALE_7520_14 = 0.25 * _EFFORT_7520_14 / _STIFFNESS_7520_14
_SCALE_7520_22 = 0.25 * _EFFORT_7520_22 / _STIFFNESS_7520_22
_SCALE_4010 = 0.25 * _EFFORT_4010 / _STIFFNESS_4010

# Note: ankle & waist roll/pitch intentionally use STIFFNESS_5020 (not 2*STIFFNESS_5020),
# matching g1_action_scale in SONIC policy_parameters.hpp lines 109-139.
SONIC_ACTION_SCALE: tuple[float, ...] = (
  (
    _SCALE_7520_22,
    _SCALE_7520_22,
    _SCALE_7520_14,
    _SCALE_7520_22,
    _SCALE_5020,
    _SCALE_5020,
  )
  * 2
  + (_SCALE_7520_14, _SCALE_5020, _SCALE_5020)
  + ((_SCALE_5020,) * 5 + (_SCALE_4010,) * 2) * 2
)

# Joint order permutations from SONIC policy_parameters.hpp lines 100-104.
# isaaclab_to_mujoco[hw_i] gives the IsaacLab action index for hardware motor hw_i.
# mujoco_to_isaaclab[il_i] gives the hardware motor index for IsaacLab joint il_i.
ISAACLAB_TO_MUJOCO = np.asarray(
  (
    0,
    3,
    6,
    9,
    13,
    17,
    1,
    4,
    7,
    10,
    14,
    18,
    2,
    5,
    8,
    11,
    15,
    19,
    21,
    23,
    25,
    27,
    12,
    16,
    20,
    22,
    24,
    26,
    28,
  ),
  dtype=np.intp,
)
MUJOCO_TO_ISAACLAB = np.asarray(
  (
    0,
    6,
    12,
    1,
    7,
    13,
    2,
    8,
    14,
    3,
    9,
    15,
    22,
    4,
    10,
    16,
    23,
    5,
    11,
    17,
    24,
    18,
    25,
    19,
    26,
    20,
    27,
    21,
    28,
  ),
  dtype=np.intp,
)

# Exact observation registry dimensions from g1_deploy_onnx_ref.cpp lines 1707-1792.
_HISTORY_LEN = 10
_FUTURE_FRAMES = 10
_OBS_REGISTRY_DIMS: dict[str, int] = {
  "token_state": 64,
  "encoder_mode": 3,
  "encoder_mode_4": 4,
  "motion_joint_positions": 29,
  "motion_joint_velocities": 29,
  "motion_anchor_orientation": 6,
  "motion_root_z_position": 1,
  "motion_root_z_position_10frame_step5": 10,
  "motion_root_z_position_10frame_step1": 10,
  "motion_root_z_position_3frame_step1": 3,
  "motion_anchor_orientation_10frame_step5": 60,
  "motion_anchor_orientation_10frame_step1": 60,
  "motion_anchor_orientation_heading": 6,
  "motion_anchor_orientation_heading_10frame_step5": 60,
  "motion_anchor_orientation_heading_10frame_step1": 60,
  "motion_anchor_orientation_refheading": 6,
  "motion_anchor_orientation_refheading_10frame_step5": 60,
  "motion_anchor_orientation_refheading_10frame_step1": 60,
  "motion_joint_positions_10frame_step5": 290,
  "motion_joint_velocities_10frame_step5": 290,
  "motion_joint_positions_10frame_step1": 290,
  "motion_joint_velocities_10frame_step1": 290,
  "motion_joint_positions_3frame_step1": 87,
  "motion_joint_velocities_3frame_step1": 87,
  "motion_joint_positions_lowerbody_10frame_step5": 120,
  "motion_joint_velocities_lowerbody_10frame_step5": 120,
  "motion_joint_positions_lowerbody_10frame_step1": 120,
  "motion_joint_velocities_lowerbody_10frame_step1": 120,
  "motion_joint_positions_wrists_10frame_step1": 60,
  "motion_joint_positions_wrists_2frame_step1": 12,
  "motion_joint_velocities_wrists_10frame_step1": 60,
  "motion_joint_positions_5frame_step5": 145,
  "motion_joint_velocities_5frame_step5": 145,
  "smpl_joints": 72,
  "smpl_joints_5frame_step5": 360,
  "smpl_joints_10frame_step5": 720,
  "smpl_joints_10frame_step1": 720,
  "smpl_joints_lower_10frame_step1": 270,
  "smpl_joints_2frame_step1": 144,
  "smpl_pose": 63,
  "smpl_pose_5frame_step5": 315,
  "smpl_pose_10frame_step5": 630,
  "smpl_pose_10frame_step1": 630,
  "smpl_elbow_wrist_poses_10frame_step1": 120,
  "smpl_root_z_10frame_step1": 10,
  "smpl_anchor_orientation_10frame_step1": 60,
  "smpl_anchor_orientation_2frame_step1": 12,
  "smpl_anchor_orientation_heading_10frame_step1": 60,
  "smpl_anchor_orientation_heading_2frame_step1": 12,
  "smpl_anchor_orientation_refheading_10frame_step1": 60,
  "smpl_anchor_orientation_refheading_2frame_step1": 12,
  "heading_diff_robot_ref": 6,
  "vr_3point_local_target": 9,
  "vr_3point_local_target_compliant": 9,
  "vr_3point_local_orn_target": 12,
  "vr_3point_compliance": 3,
  "vr_5point_local_target": 15,
  "vr_5point_local_orn_target": 20,
  "base_angular_velocity": 3,
  "body_joint_positions": 29,
  "body_joint_velocities": 29,
  "last_actions": 29,
  "gravity_dir": 3,
  "his_body_joint_positions_4frame_step1": 116,
  "his_body_joint_velocities_4frame_step1": 116,
  "his_last_actions_4frame_step1": 116,
  "his_base_angular_velocity_4frame_step1": 12,
  "his_gravity_dir_4frame_step1": 12,
  "his_body_joint_positions_10frame_step1": 290,
  "his_body_joint_velocities_10frame_step1": 290,
  "his_last_actions_10frame_step1": 290,
  "his_base_angular_velocity_10frame_step1": 30,
  "his_gravity_dir_10frame_step1": 30,
}

_EXPECTED_DECODER_OBS = (
  "token_state",
  "his_base_angular_velocity_10frame_step1",
  "his_body_joint_positions_10frame_step1",
  "his_body_joint_velocities_10frame_step1",
  "his_last_actions_10frame_step1",
  "his_gravity_dir_10frame_step1",
)
_DEFAULT_ENCODER_DIM = 1762
_DEFAULT_TOKEN_DIM = 64
_DEFAULT_DECODER_DIM = 994
_DEFAULT_MODE_OFFSET = 0
_DEFAULT_REF_Q_OFFSET = 4
_DEFAULT_REF_ORI_OFFSET = 601


def _quat_conj(q: np.ndarray) -> np.ndarray:
  return np.array((q[0], -q[1], -q[2], -q[3]), dtype=np.float64)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array(
    (
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ),
    dtype=np.float64,
  )


def _quat_rotate_x(q: np.ndarray) -> tuple[float, float]:
  """Rotate unit +X vector by wxyz quaternion q and return (x, y)."""
  w, x, y, z = q
  return (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z))


def _calc_heading_quat(q: np.ndarray) -> np.ndarray:
  """Match SONIC math_utils.hpp calc_heading_quat_d (yaw-only wxyz quaternion)."""
  rx, ry = _quat_rotate_x(q)
  half_yaw = 0.5 * float(np.arctan2(ry, rx))
  return np.array((np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)), dtype=np.float64)


def _quat_to_6d(q: np.ndarray) -> np.ndarray:
  """First two columns of R(q), flattened row-wise (matches GatherMotionAnchorOrientation)."""
  norm = float(np.linalg.norm(q))
  w, x, y, z = q / max(norm, 1e-12)
  return np.array(
    (
      1.0 - 2.0 * (y * y + z * z),
      2.0 * (x * y - w * z),
      2.0 * (x * y + w * z),
      1.0 - 2.0 * (x * x + z * z),
      2.0 * (x * z - w * y),
      2.0 * (y * z + w * x),
    ),
    dtype=np.float32,
  )


def sonic_release_dir(sonic_root: Path) -> Path:
  return sonic_root / "gear_sonic_deploy/policy/release"


def has_sonic_release_policy(sonic_root: Path) -> bool:
  release = sonic_release_dir(sonic_root)
  return (release / "model_encoder.onnx").is_file() and (
    release / "model_decoder.onnx"
  ).is_file()


def _parse_observation_layout(
  config_path: Path,
) -> tuple[int, int, int, int, int, int, int]:
  """Parse SONIC observation_config.yaml and return validated offsets and sizes."""
  import yaml

  config = yaml.safe_load(config_path.read_text())
  encoder_cfg = config.get("encoder") or {}
  token_dim = int(encoder_cfg.get("dimension", _DEFAULT_TOKEN_DIM))

  decoder_names = [
    entry["name"] for entry in config.get("observations", ()) if entry.get("enabled")
  ]
  if tuple(decoder_names) != _EXPECTED_DECODER_OBS:
    raise ValueError(
      f"Unsupported SONIC decoder observations in {config_path}: {decoder_names}"
    )
  decoder_dim = token_dim + sum(
    _OBS_REGISTRY_DIMS[name] for name in decoder_names[1:]
  )

  encoder_offsets: dict[str, int] = {}
  offset = 0
  for entry in encoder_cfg.get("encoder_observations", ()):
    if not entry.get("enabled"):
      continue
    name = entry["name"]
    if name not in _OBS_REGISTRY_DIMS:
      raise ValueError(f"Unknown SONIC encoder observation '{name}' in {config_path}")
    encoder_offsets[name] = offset
    offset += _OBS_REGISTRY_DIMS[name]
  encoder_dim = offset

  g1_mode = next(
    (m for m in encoder_cfg.get("encoder_modes", ()) if m.get("name") == "g1"),
    None,
  )
  mode_id = int(g1_mode["mode_id"]) if g1_mode is not None else 0
  mode_obs = "encoder_mode_4" if "encoder_mode_4" in encoder_offsets else "encoder_mode"
  required = (
    mode_obs,
    "motion_joint_positions_10frame_step5",
    "motion_anchor_orientation_10frame_step5",
  )
  missing = [name for name in required if name not in encoder_offsets]
  if missing:
    raise ValueError(
      f"SONIC encoder config {config_path} is missing required observations: {missing}"
    )

  return (
    encoder_dim,
    token_dim,
    decoder_dim,
    mode_id,
    encoder_offsets[mode_obs],
    encoder_offsets["motion_joint_positions_10frame_step5"],
    encoder_offsets["motion_anchor_orientation_10frame_step5"],
  )


class SonicIdlePolicy:
  """SONIC gear_sonic_deploy native Idle policy (model_encoder + model_decoder).

  Uses the exact same default angles and PD gains as SONIC ``InitControl``
  (``policy_parameters.hpp``), eliminating gain, damping, and posture jumps on
  the ``Init Done -> Planner Idle`` handoff.
  """

  name = "SONIC release (model_encoder + model_decoder)"
  direct_init_handoff = True

  def __init__(
    self,
    sonic_root: Path,
    *,
    use_trt: bool = False,
    use_fp16: bool = False,
  ) -> None:
    release = sonic_release_dir(sonic_root)
    encoder_path = release / "model_encoder.onnx"
    decoder_path = release / "model_decoder.onnx"
    if not encoder_path.is_file() or not decoder_path.is_file():
      raise FileNotFoundError(
        f"SONIC release encoder/decoder models are missing under {release}"
      )

    config_path = release / "observation_config.yaml"
    if config_path.is_file():
      (
        encoder_dim,
        token_dim,
        decoder_dim,
        mode_id,
        mode_offset,
        ref_q_offset,
        ref_ori_offset,
      ) = _parse_observation_layout(config_path)
    else:
      encoder_dim = _DEFAULT_ENCODER_DIM
      token_dim = _DEFAULT_TOKEN_DIM
      decoder_dim = _DEFAULT_DECODER_DIM
      mode_id = 0
      mode_offset = _DEFAULT_MODE_OFFSET
      ref_q_offset = _DEFAULT_REF_Q_OFFSET
      ref_ori_offset = _DEFAULT_REF_ORI_OFFSET

    self._trt_encoder = None
    self._trt_decoder = None
    self._encoder = None
    self._decoder = None
    self._enc_input_name = ""
    self._dec_input_name = ""
    if use_trt:
      from supermimic.utils.trt_runtime import TrtEngine

      self._trt_encoder = TrtEngine(encoder_path, use_fp16=use_fp16)
      self._trt_decoder = TrtEngine(decoder_path, use_fp16=use_fp16)
      if (
        self._trt_encoder.input_numels != (encoder_dim,)
        or self._trt_encoder.output_numel != token_dim
        or self._trt_decoder.input_numels != (decoder_dim,)
        or self._trt_decoder.output_numel != NUM_MOTORS
      ):
        self.close()
        raise ValueError(
          f"Unexpected SONIC release TRT shapes in {release}: "
          f"encoder {self._trt_encoder.input_numels}->{self._trt_encoder.output_numel}, "
          f"decoder {self._trt_decoder.input_numels}->{self._trt_decoder.output_numel}"
        )
      prec = "FP16" if use_fp16 else "FP32"
      self.name = f"SONIC release (TensorRT {prec})"
    else:
      import onnxruntime as ort

      options = ort.SessionOptions()
      options.intra_op_num_threads = min(4, os.cpu_count() or 1)
      options.inter_op_num_threads = 1
      self._encoder = ort.InferenceSession(
        str(encoder_path), options, providers=["CPUExecutionProvider"]
      )
      self._decoder = ort.InferenceSession(
        str(decoder_path), options, providers=["CPUExecutionProvider"]
      )
      (enc_in,) = self._encoder.get_inputs()
      (enc_out,) = self._encoder.get_outputs()
      (dec_in,) = self._decoder.get_inputs()
      (dec_out,) = self._decoder.get_outputs()
      if (
        enc_in.shape[-1] != encoder_dim
        or enc_out.shape[-1] != token_dim
        or dec_in.shape[-1] != decoder_dim
        or dec_out.shape[-1] != NUM_MOTORS
      ):
        raise ValueError(
          f"Unexpected SONIC release ONNX shapes in {release}: "
          f"encoder {enc_in.shape}->{enc_out.shape}, decoder {dec_in.shape}->{dec_out.shape}"
        )
      self._enc_input_name = enc_in.name
      self._dec_input_name = dec_in.name
    self._token_dim = token_dim
    self._ref_ori_offset = ref_ori_offset

    self._default_q = np.asarray(SONIC_DEFAULT_Q, dtype=np.float32)
    self._action_scale = np.asarray(SONIC_ACTION_SCALE, dtype=np.float32)
    self.kp = np.asarray(SONIC_KP, dtype=np.float32)
    self.kd = np.asarray(SONIC_KD, dtype=np.float32)

    # Pre-populate static standing encoder slots (mode, default joint positions, zero velocities).
    self._enc_buf = np.zeros((1, encoder_dim), dtype=np.float32)
    self._enc_buf[0, mode_offset] = float(mode_id)
    ref_q_isaac = self._default_q[MUJOCO_TO_ISAACLAB]
    self._enc_buf[0, ref_q_offset : ref_q_offset + _FUTURE_FRAMES * NUM_MOTORS] = (
      np.tile(ref_q_isaac, _FUTURE_FRAMES)
    )
    self._dec_buf = np.zeros((1, decoder_dim), dtype=np.float32)

    # Pre-allocate 10-frame history buffers (oldest -> newest, matching StateLogger::GetLatest).
    self._gyro_hist = np.zeros((_HISTORY_LEN, 3), dtype=np.float32)
    self._q_hist = np.zeros((_HISTORY_LEN, NUM_MOTORS), dtype=np.float32)
    self._dq_hist = np.zeros((_HISTORY_LEN, NUM_MOTORS), dtype=np.float32)
    self._act_hist = np.zeros((_HISTORY_LEN, NUM_MOTORS), dtype=np.float32)
    self._grav_hist = np.zeros((_HISTORY_LEN, 3), dtype=np.float32)

    # Warm up runtime once at startup to eliminate first-tick allocation jitter.
    self._enc_buf[0, ref_ori_offset : ref_ori_offset + _FUTURE_FRAMES * 6] = np.tile(
      np.array((1.0, 0.0, 0.0, 1.0, 0.0, 0.0), dtype=np.float32), _FUTURE_FRAMES
    )
    token = self._run_encoder(self._enc_buf)
    self._dec_buf[0, :token_dim] = token
    self._run_decoder(self._dec_buf)
    self.reset()

  def _run_encoder(self, enc_buf: np.ndarray) -> np.ndarray:
    if self._trt_encoder is not None:
      return self._trt_encoder.run(enc_buf).reshape(self._token_dim)
    assert self._encoder is not None
    (token,) = self._encoder.run(None, {self._enc_input_name: enc_buf})
    return np.asarray(token, dtype=np.float32).reshape(self._token_dim)

  def _run_decoder(self, dec_buf: np.ndarray) -> np.ndarray:
    if self._trt_decoder is not None:
      return self._trt_decoder.run(dec_buf).reshape(NUM_MOTORS)
    assert self._decoder is not None
    (action,) = self._decoder.run(None, {self._dec_input_name: dec_buf})
    return np.asarray(action, dtype=np.float32).reshape(NUM_MOTORS)

  def close(self) -> None:
    if self._trt_encoder is not None:
      self._trt_encoder.close()
      self._trt_encoder = None
    if self._trt_decoder is not None:
      self._trt_decoder.close()
      self._trt_decoder = None

  def reset(self) -> None:
    self._init_heading: np.ndarray | None = None
    self._last_action = np.zeros(NUM_MOTORS, dtype=np.float32)
    self._last_token = np.zeros(self._token_dim, dtype=np.float32)
    self._last_ori6 = np.zeros(6, dtype=np.float32)
    # Match SONIC C++ StateLogger::makeZeroEntry_(): prior unseen history slots are zero.
    self._gyro_hist.fill(0.0)
    self._q_hist.fill(0.0)
    self._dq_hist.fill(0.0)
    self._act_hist.fill(0.0)
    self._grav_hist.fill(0.0)

  @property
  def last_action(self) -> np.ndarray:
    return self._last_action

  @property
  def last_token(self) -> np.ndarray:
    return self._last_token

  @property
  def last_ori6(self) -> np.ndarray:
    return self._last_ori6

  @property
  def init_heading(self) -> np.ndarray | None:
    return self._init_heading

  def step(self, state: G1State, gravity: np.ndarray) -> np.ndarray:
    base_quat = np.asarray(state.quat, dtype=np.float64)
    base_quat = base_quat / max(float(np.linalg.norm(base_quat)), 1e-12)
    if self._init_heading is None:
      self._init_heading = _calc_heading_quat(base_quat)

    gyro = np.asarray(state.gyro, dtype=np.float32)
    q_isaac = (np.asarray(state.q, dtype=np.float32) - self._default_q)[
      MUJOCO_TO_ISAACLAB
    ]
    dq_isaac = np.asarray(state.dq, dtype=np.float32)[MUJOCO_TO_ISAACLAB]
    grav = np.asarray(gravity, dtype=np.float32)

    self._gyro_hist[:-1] = self._gyro_hist[1:]
    self._gyro_hist[-1] = gyro
    self._q_hist[:-1] = self._q_hist[1:]
    self._q_hist[-1] = q_isaac
    self._dq_hist[:-1] = self._dq_hist[1:]
    self._dq_hist[-1] = dq_isaac
    self._act_hist[:-1] = self._act_hist[1:]
    self._act_hist[-1] = self._last_action
    self._grav_hist[:-1] = self._grav_hist[1:]
    self._grav_hist[-1] = grav

    base_to_ref = _quat_mul(_quat_conj(base_quat), self._init_heading)
    ori6 = _quat_to_6d(base_to_ref)
    self._last_ori6 = ori6
    ori_off = self._ref_ori_offset
    self._enc_buf[0, ori_off : ori_off + _FUTURE_FRAMES * 6] = np.tile(
      ori6, _FUTURE_FRAMES
    )
    self._last_token = self._run_encoder(self._enc_buf)

    t = self._token_dim
    self._dec_buf[0, :t] = self._last_token
    self._dec_buf[0, t : t + 30] = self._gyro_hist.reshape(-1)
    self._dec_buf[0, t + 30 : t + 320] = self._q_hist.reshape(-1)
    self._dec_buf[0, t + 320 : t + 610] = self._dq_hist.reshape(-1)
    self._dec_buf[0, t + 610 : t + 900] = self._act_hist.reshape(-1)
    self._dec_buf[0, t + 900 : t + 930] = self._grav_hist.reshape(-1)

    self._last_action = self._run_decoder(self._dec_buf)
    return self._default_q + self._last_action[ISAACLAB_TO_MUJOCO] * self._action_scale
