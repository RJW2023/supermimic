from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_FRAMES_FILE,
  SMPL_JOINT_DIM,
  load_smpl_frames,
  make_smpl_task,
)


def test_smpl_window_clamps_to_its_clip_and_uses_robot_heading():
  frames = torch.zeros(6, SMPL_FRAME_DIM, dtype=torch.float16)
  frames[:, 0] = torch.arange(6)
  frames[:, SMPL_JOINT_DIM] = 1
  motion = SimpleNamespace(motion_ends=torch.tensor([3, 6]))
  aux = torch.tensor([[0.0, 0.0, 0.0, 2**-0.5, 0.0, 0.0, 2**-0.5]] * 2)

  task = make_smpl_task(frames)
  goals = task.extract_training_goal(motion, torch.tensor([1, 3]), aux)
  assert goals.shape == (2, task.goal_dim)
  windows = goals.reshape(2, 10, SMPL_JOINT_DIM + 6)
  torch.testing.assert_close(windows[0, :, 0], torch.tensor([1.0] + [2.0] * 9))
  torch.testing.assert_close(windows[1, :, 0], torch.tensor([3.0, 4.0] + [5.0] * 8))
  torch.testing.assert_close(
    windows[0, 0, -6:], torch.tensor([0.0, 1.0, -1.0, 0.0, 0.0, 0.0])
  )


def test_smpl_table_rejects_a_different_frame_count(tmp_path):
  np.save(tmp_path / SMPL_FRAMES_FILE, np.zeros((5, SMPL_FRAME_DIM), dtype=np.float16))
  with pytest.raises(ValueError, match="shape"):
    load_smpl_frames(str(tmp_path), SimpleNamespace(time_step_total=6), "cpu")
