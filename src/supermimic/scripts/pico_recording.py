"""Save live SMPL references alongside measured MuJoCo states for replay."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import torch

from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_WRIST_FILE,
  SMPL_WRIST_FRAME_DIM,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


class PicoTrajectoryRecorder:
  def __init__(self, record_dir: Path, joint_names: Sequence[str]) -> None:
    self._joint_names = tuple(joint_names)
    self._record_dir = record_dir.expanduser()
    if self._record_dir.exists():
      raise FileExistsError(f"Recording directory already exists: {self._record_dir}")
    self._g1: list[np.ndarray] = []
    self._smpl: list[np.ndarray] = []
    self._smpl_wrist: list[np.ndarray] = []
    self._ends: list[int] = []

  def capture(self, env: ManagerBasedRlEnv, smpl_window: torch.Tensor) -> None:
    data = env.scene["robot"].data
    g1 = (
      torch.cat(
        (
          data.root_link_pos_w - env.scene.env_origins,
          data.root_link_quat_w,
          data.root_link_lin_vel_w,
          data.root_link_ang_vel_w,
          data.joint_pos,
          data.joint_vel,
        ),
        dim=-1,
      )[0]
      .cpu()
      .numpy()
    )
    # Use the same reference frame for the simulated state and the SMPL goal.
    self.append(g1, smpl_window[0, 0].cpu().numpy())

  def append(self, g1: np.ndarray, smpl: np.ndarray) -> None:
    g1 = np.asarray(g1, dtype=np.float32)
    smpl_arr = np.asarray(smpl, dtype=np.float32)
    if not np.isfinite(g1).all() or not np.isfinite(smpl_arr).all():
      raise ValueError("Non-finite G1 or SMPL frame in PICO recording")
    self._g1.append(g1)
    if smpl_arr.shape[-1] == SMPL_WRIST_FRAME_DIM:
      self._smpl.append(smpl_arr[:SMPL_FRAME_DIM].astype(np.float16))
      self._smpl_wrist.append(smpl_arr[SMPL_FRAME_DIM:].astype(np.float32))
    else:
      self._smpl.append(smpl_arr.astype(np.float16))

  def finish_clip(self) -> None:
    if len(self._g1) > (self._ends[-1] if self._ends else 0):
      self._ends.append(len(self._g1))

  def close(self) -> None:
    if not self._g1:
      return
    self.finish_clip()
    joint_count = len(self._joint_names)
    fields = (
      "root_pos_w",
      "root_quat_w",
      "root_lin_vel_w",
      "root_ang_vel_w",
      "joint_pos",
      "joint_vel",
    )
    arrays = np.split(np.stack(self._g1), [3, 7, 10, 13, 13 + joint_count], axis=1)
    self._record_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=self._record_dir.parent) as temporary:
      output = Path(temporary) / "motion"
      output.mkdir()
      for name, data in zip(fields, arrays, strict=True):
        np.save(output / f"{name}.npy", data)
      np.save(output / "smpl_frames.npy", np.stack(self._smpl))
      if len(self._smpl_wrist) == len(self._smpl):
        np.save(output / SMPL_WRIST_FILE, np.stack(self._smpl_wrist))
      np.save(output / "motion_ends.npy", np.asarray(self._ends, dtype=np.int64))
      (output / "joint_names.json").write_text(json.dumps(self._joint_names))
      names = [f"pose_{i + 1:03d}" for i in range(len(self._ends))]
      (output / "motion_names.json").write_text(json.dumps(names))
      if self._record_dir.exists():
        raise FileExistsError(f"Recording directory already exists: {self._record_dir}")
      output.rename(self._record_dir)
    print(
      f"[PICO] Saved {len(self._g1)} paired frames to {self._record_dir}", flush=True
    )
