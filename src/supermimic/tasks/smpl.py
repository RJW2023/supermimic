"""SMPL motion commands for the shared SuperMimic actor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul

from supermimic.representations import NUM_GOAL_FRAMES, goal_window_indices
from supermimic.tasks.task_spec import TaskSpec
from supermimic.utils.g1_dds_bridge import G1_JOINTS

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

SMPL_JOINT_DIM = 24 * 3
SMPL_FRAME_DIM = SMPL_JOINT_DIM + 4
SMPL_WRIST_JOINT_NAMES = (
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
SMPL_WRIST_DIM = len(SMPL_WRIST_JOINT_NAMES)
# Indices into 29-DOF G1 MuJoCo / mjlab joint_pos (G1_JOINTS order).
SMPL_WRIST_MUJOCO_INDICES = tuple(G1_JOINTS.index(name) for name in SMPL_WRIST_JOINT_NAMES)
# Indices into SONIC ZMQ v3 joint_pos (IsaacLab order) -> canonical wrist order.
# Matches gear_sonic_deploy policy_parameters.hpp wrist_joint_mujoco_order_in_isaaclab_index.
SMPL_WRIST_ISAACLAB_INDICES = (23, 25, 27, 24, 26, 28)

SMPL_WRIST_FRAME_DIM = SMPL_FRAME_DIM + SMPL_WRIST_DIM
SMPL_GOAL_DIM = NUM_GOAL_FRAMES * (SMPL_JOINT_DIM + 6)
SMPL_WRIST_GOAL_DIM = NUM_GOAL_FRAMES * (SMPL_JOINT_DIM + 6 + SMPL_WRIST_DIM)
SMPL_FRAMES_FILE = "smpl_frames.npy"
SMPL_WRIST_FILE = "smpl_wrist.npy"
SMPL_GOAL_NOISE = 0.05
"""Additive uniform noise half-width matching SONIC unitoken_all_noz.yaml."""


def read_packed_smpl_frames(
  directory: Path, frame_count: int, *, mmap_mode: str | None = None
) -> np.ndarray:
  """Read the packed SMPL frames paired with the G1 trajectory."""
  path = directory / SMPL_FRAMES_FILE
  if not path.is_file():
    raise FileNotFoundError(f"Paired SMPL frames are missing: {path}")
  frames = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
  expected = (frame_count, SMPL_FRAME_DIM)
  if frames.shape != expected or frames.dtype != np.float16:
    raise ValueError(f"{path} must contain float16 frames with shape {expected}")
  return frames


def read_packed_smpl_wrist_frames(
  directory: Path, frame_count: int, *, mmap_mode: str | None = None
) -> np.ndarray | None:
  """Read optional explicit 6-DOF SMPL wrist targets (from recorded PICO clips)."""
  path = directory / SMPL_WRIST_FILE
  if not path.is_file():
    return None
  wrist = np.load(path, mmap_mode=mmap_mode, allow_pickle=False)
  expected = (frame_count, SMPL_WRIST_DIM)
  if wrist.shape != expected or wrist.dtype.kind != "f":
    raise ValueError(f"{path} must contain float frames with shape {expected}")
  return wrist


def read_dataset_wrist_frames(
  directory: Path, frame_count: int, start: int = 0, stop: int | None = None
) -> np.ndarray | None:
  """Read 6-DOF wrist joint angles in canonical order from ``smpl_wrist.npy`` or ``joint_pos.npy``."""
  stop = frame_count if stop is None else stop
  explicit = read_packed_smpl_wrist_frames(directory, frame_count, mmap_mode="r")
  if explicit is not None:
    wrist = np.asarray(explicit[start:stop], dtype=np.float32)
    if not np.isfinite(wrist).all():
      raise ValueError(f"Non-finite wrist targets in {directory / SMPL_WRIST_FILE}")
    return wrist

  joint_path = directory / "joint_pos.npy"
  if not joint_path.is_file():
    return None
  joint_pos = np.load(joint_path, mmap_mode="r", allow_pickle=False)
  if joint_pos.ndim != 2 or joint_pos.shape[0] != frame_count:
    raise ValueError(
      f"Expected joint_pos shape ({frame_count}, N) in {joint_path}, got {joint_pos.shape}"
    )
  names_path = directory / "joint_names.json"
  if names_path.is_file():
    file_joints = json.loads(names_path.read_text())
    if not isinstance(file_joints, list) or not set(SMPL_WRIST_JOINT_NAMES).issubset(
      file_joints
    ):
      raise ValueError(f"Joint names in {names_path} do not include all 6 G1 wrist joints")
    indices = [file_joints.index(name) for name in SMPL_WRIST_JOINT_NAMES]
  else:
    if joint_pos.shape[1] < len(G1_JOINTS):
      raise ValueError(
        f"Expected at least {len(G1_JOINTS)} joints in {joint_path}, got {joint_pos.shape[1]}"
      )
    indices = list(SMPL_WRIST_MUJOCO_INDICES)
  wrist = np.asarray(joint_pos[start:stop, indices], dtype=np.float32)
  if not np.isfinite(wrist).all():
    raise ValueError(f"Non-finite wrist joint positions in {joint_path}")
  return wrist


def load_smpl_frames(
  motion_file: str | list[str], motion: MotionLoader, device: str
) -> torch.Tensor:
  """Read pelvis-local joints and world root quaternions in G1 frame order."""
  if not isinstance(motion_file, str) or not Path(motion_file).is_dir():
    raise ValueError("SMPL training requires a paired packed --motion-file directory")
  frames = read_packed_smpl_frames(Path(motion_file), motion.time_step_total)
  return torch.from_numpy(frames).to(device)


def load_smpl_wrist_frames(
  motion_file: str | list[str], motion: MotionLoader, device: str
) -> torch.Tensor | None:
  """Read optional explicit ``smpl_wrist.npy`` targets if saved alongside ``smpl_frames.npy``."""
  if not isinstance(motion_file, str) or not Path(motion_file).is_dir():
    return None
  wrist = read_packed_smpl_wrist_frames(Path(motion_file), motion.time_step_total)
  if wrist is None:
    return None
  return torch.from_numpy(np.asarray(wrist, dtype=np.float32)).to(device)


def build_smpl_goal(window: torch.Tensor, robot_quat: torch.Tensor) -> torch.Tensor:
  """Turn packed SMPL frames (76-dim or 82-dim with 6-DOF wrists) into an encoder goal.

  Matches SONIC ``smpl_joints_multi_future_local_nonflat`` +
  ``smpl_root_ori_b_multi_future`` (+ optional ``joint_pos_multi_future_wrist_for_smpl``):
  uses the robot's full 3D root frame (``quat_inv(robot_anchor_quat_w) * smpl_root_quat_w``)
  so pitch/roll tilt errors are directly observable by the SMPL encoder.
  """
  frame_dim = window.shape[-1]
  if frame_dim not in (SMPL_FRAME_DIM, SMPL_WRIST_FRAME_DIM):
    raise ValueError(
      f"Expected SMPL window frame dim {SMPL_FRAME_DIM} or {SMPL_WRIST_FRAME_DIM}, "
      f"got {frame_dim}"
    )
  root_quat = window[..., SMPL_JOINT_DIM:SMPL_FRAME_DIM]
  robot_inv = quat_inv(robot_quat)
  relative = quat_mul(robot_inv[:, None].expand_as(root_quat), root_quat)
  orientation = matrix_from_quat(relative)[..., :2].flatten(-2)
  parts = [window[..., :SMPL_JOINT_DIM], orientation]
  if frame_dim == SMPL_WRIST_FRAME_DIM:
    parts.append(window[..., SMPL_FRAME_DIM:SMPL_WRIST_FRAME_DIM])
  return torch.cat(parts, dim=-1).flatten(1)


def make_smpl_task(
  frames: torch.Tensor | None = None,
  *,
  goal_noise: float = 0.0,
  include_wrist: bool = False,
  wrist_frames: torch.Tensor | None = None,
) -> TaskSpec:
  """Encode 10 consecutive 50 Hz SMPL poses, body-frame 3D root rotations, and optional 6-DOF wrists."""
  if goal_noise < 0.0:
    raise ValueError(f"goal_noise must be non-negative, got {goal_noise}")

  wrist_index_cache: dict[torch.device, torch.Tensor] = {}

  def _wrist_indices(device: torch.device) -> torch.Tensor:
    idx = wrist_index_cache.get(device)
    if idx is None:
      idx = torch.tensor(SMPL_WRIST_MUJOCO_INDICES, dtype=torch.long, device=device)
      wrist_index_cache[device] = idx
    return idx

  def extract(motion, motion_times, aux_state):
    if frames is None:
      raise ValueError("SMPL reference frames are required for motion replay")
    indices = goal_window_indices(motion, motion_times, stride=1)
    window = frames[indices].float()
    if include_wrist:
      if wrist_frames is not None:
        wrist = wrist_frames[indices].float()
      else:
        joint_pos = getattr(motion, "joint_pos", None)
        if joint_pos is None:
          raise ValueError(
            "SMPL wrist input requires motion.joint_pos or explicit wrist_frames"
          )
        wrist = joint_pos[indices].index_select(-1, _wrist_indices(joint_pos.device)).float()
      window = torch.cat((window, wrist), dim=-1)
    goal = build_smpl_goal(window, aux_state[:, 3:7])
    if goal_noise > 0.0:
      goal = goal + ((torch.rand_like(goal) * 2.0 - 1.0) * goal_noise).detach()
    return goal

  return TaskSpec(
    name="smpl",
    goal_dim=SMPL_WRIST_GOAL_DIM if include_wrist else SMPL_GOAL_DIM,
    extract_training_goal=extract,
  )
