"""Select a packed SMPL or G1 motion clip for replay."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from supermimic.representations import GOAL_FRAME_STRIDE, NUM_GOAL_FRAMES
from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_JOINT_DIM,
  read_dataset_wrist_frames,
  read_packed_smpl_frames,
)
from supermimic.utils.g1_dds_bridge import G1_JOINTS, NUM_MOTORS

_LOOKAHEAD = np.arange(NUM_GOAL_FRAMES)
_MOTION_LOOKAHEAD = np.arange(NUM_GOAL_FRAMES) * GOAL_FRAME_STRIDE
MOTION_FRAME_DIM = 2 * NUM_MOTORS + 4


def _resolve_clip_bounds(directory: Path, name: str) -> tuple[int, int, int]:
  ends_path = directory / "motion_ends.npy"
  ends = np.load(ends_path, allow_pickle=False)
  if (
    ends.ndim != 1
    or not ends.size
    or ends.dtype.kind not in "iu"
    or ends[0] <= 0
    or np.any(ends[1:] <= ends[:-1])
  ):
    raise ValueError(f"Invalid motion boundaries in {ends_path}")
  names_path = directory / "motion_names.json"
  names = (
    json.loads(names_path.read_text())
    if names_path.is_file()
    else [f"clip_{i}" for i in range(len(ends))]
  )
  if (
    not isinstance(names, list)
    or len(names) != len(ends)
    or not all(isinstance(value, str) for value in names)
    or len(set(names)) != len(names)
  ):
    raise ValueError(f"Invalid motion names in {names_path}")
  if name not in names:
    raise ValueError(f"Unknown clip {name!r} in {directory}. See {names_path.name}.")

  index = names.index(name)
  start = int(ends[index - 1]) if index else 0
  stop = int(ends[index])
  total = int(ends[-1])
  return start, stop, total


@dataclass(frozen=True)
class SmplReplayClip:
  name: str
  frames: np.ndarray

  @classmethod
  def load(
    cls,
    directory: Path,
    name: str,
    *,
    include_wrist: bool | Literal["auto"] = False,
  ) -> SmplReplayClip:
    start, stop, total = _resolve_clip_bounds(directory, name)
    frames = read_packed_smpl_frames(directory, total, mmap_mode="r")[
      start:stop
    ].astype(np.float32)
    if not np.isfinite(frames).all() or np.any(
      np.linalg.norm(frames[:, SMPL_JOINT_DIM:SMPL_FRAME_DIM], axis=1) < 1e-6
    ):
      raise ValueError(f"Invalid SMPL frames in {name!r}")
    if include_wrist:
      wrist = read_dataset_wrist_frames(directory, total, start, stop)
      if wrist is not None:
        frames = np.concatenate((frames, wrist), axis=-1)
      elif include_wrist is True:
        raise FileNotFoundError(
          f"SMPL wrist replay requires smpl_wrist.npy or joint_pos.npy in {directory}"
        )

    return cls(name, frames)

  def window(self, frame: int) -> np.ndarray:
    """Use consecutive future frames, padding at this clip's last frame."""
    return self.frames[np.minimum(frame + _LOOKAHEAD, len(self.frames) - 1)]


@dataclass(frozen=True)
class MotionReplayClip:
  """G1 joint-space motion clip ``[joint_pos(29), joint_vel(29), root_quat_w(4)]``."""

  name: str
  frames: np.ndarray

  @classmethod
  def load(
    cls,
    directory: Path,
    name: str,
    *,
    joint_names: Sequence[str] = G1_JOINTS,
  ) -> MotionReplayClip:
    start, stop, total = _resolve_clip_bounds(directory, name)
    joint_pos = np.load(directory / "joint_pos.npy", mmap_mode="r", allow_pickle=False)
    joint_vel = np.load(directory / "joint_vel.npy", mmap_mode="r", allow_pickle=False)
    root_quat = np.load(directory / "root_quat_w.npy", mmap_mode="r", allow_pickle=False)
    expected_joints = (total, len(joint_names))
    if joint_pos.shape != expected_joints or joint_vel.shape != expected_joints:
      raise ValueError(
        f"Expected joint_pos/joint_vel shape {expected_joints} in {directory}, "
        f"got {joint_pos.shape} / {joint_vel.shape}"
      )
    if root_quat.shape != (total, 4):
      raise ValueError(
        f"Expected root_quat_w shape {(total, 4)} in {directory}, got {root_quat.shape}"
      )

    q = np.asarray(joint_pos[start:stop], dtype=np.float32)
    dq = np.asarray(joint_vel[start:stop], dtype=np.float32)
    quat = np.asarray(root_quat[start:stop], dtype=np.float32)

    names_file = directory / "joint_names.json"
    if names_file.is_file():
      file_joints = json.loads(names_file.read_text())
      if not isinstance(file_joints, list) or set(file_joints) != set(joint_names):
        raise ValueError(f"Joint names in {names_file} do not match the G1 robot")
      if tuple(file_joints) != tuple(joint_names):
        order = [file_joints.index(j) for j in joint_names]
        q = q[:, order]
        dq = dq[:, order]

    frames = np.concatenate((q, dq, quat), axis=-1)
    if (
      frames.shape != (stop - start, MOTION_FRAME_DIM)
      or not np.isfinite(frames).all()
      or np.any(np.linalg.norm(quat, axis=1) < 1e-6)
    ):
      raise ValueError(f"Invalid G1 motion frames in {name!r}")
    return cls(name, frames)

  def window(self, frame: int) -> np.ndarray:
    """10-frame strided future window ``[t, t+5, ..., t+45]`` clamped to clip end."""
    return self.frames[np.minimum(frame + _MOTION_LOOKAHEAD, len(self.frames) - 1)]
