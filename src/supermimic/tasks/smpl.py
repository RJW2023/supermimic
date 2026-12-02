"""SMPL motion commands for the shared SuperMimic actor."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.utils.lab_api.math import matrix_from_quat, quat_inv, quat_mul

from supermimic.representations import NUM_GOAL_FRAMES, goal_window_indices
from supermimic.tasks.task_spec import TaskSpec

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

SMPL_JOINT_DIM = 24 * 3
SMPL_FRAME_DIM = SMPL_JOINT_DIM + 4
SMPL_FRAMES_FILE = "smpl_frames.npy"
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


def load_smpl_frames(
  motion_file: str | list[str], motion: MotionLoader, device: str
) -> torch.Tensor:
  """Read pelvis-local joints and world root quaternions in G1 frame order."""
  if not isinstance(motion_file, str) or not Path(motion_file).is_dir():
    raise ValueError("SMPL training requires a paired packed --motion-file directory")
  frames = read_packed_smpl_frames(Path(motion_file), motion.time_step_total)
  return torch.from_numpy(frames).to(device)


def build_smpl_goal(window: torch.Tensor, robot_quat: torch.Tensor) -> torch.Tensor:
  """Turn packed SMPL frames into a goal in the robot's full 3D root frame.

  Matches SONIC ``smpl_root_ori_b_mf`` (``quat_inv(robot_anchor_quat_w) *
  smpl_root_quat_w``) so pitch/roll tilt errors are directly observable by the
  SMPL encoder.
  """
  root_quat = window[..., SMPL_JOINT_DIM:]
  robot_inv = quat_inv(robot_quat)
  relative = quat_mul(robot_inv[:, None].expand_as(root_quat), root_quat)
  orientation = matrix_from_quat(relative)[..., :2].flatten(-2)
  return torch.cat((window[..., :SMPL_JOINT_DIM], orientation), dim=-1).flatten(1)


def make_smpl_task(
  frames: torch.Tensor | None = None, *, goal_noise: float = 0.0
) -> TaskSpec:
  """Encode 10 consecutive 50 Hz SMPL poses and body-frame 3D root rotations."""
  if goal_noise < 0.0:
    raise ValueError(f"goal_noise must be non-negative, got {goal_noise}")

  def extract(motion, motion_times, aux_state):
    if frames is None:
      raise ValueError("SMPL reference frames are required for motion replay")
    indices = goal_window_indices(motion, motion_times, stride=1)
    goal = build_smpl_goal(frames[indices].float(), aux_state[:, 3:7])
    if goal_noise > 0.0:
      goal = goal + ((torch.rand_like(goal) * 2.0 - 1.0) * goal_noise).detach()
    return goal

  return TaskSpec(
    name="smpl",
    goal_dim=NUM_GOAL_FRAMES * (SMPL_JOINT_DIM + 6),
    extract_training_goal=extract,
  )
