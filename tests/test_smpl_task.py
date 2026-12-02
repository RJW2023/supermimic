import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.representations import GenCoordRepresentation
from supermimic.runners.supermimic_runner import build_actor
from supermimic.scripts.train import TrainConfig
from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_FRAMES_FILE,
  SMPL_JOINT_DIM,
  load_smpl_frames,
  make_smpl_task,
)
from supermimic.tasks.task_spec import build_actor_obs_td
from supermimic.utils.smpl_replay import SmplReplayClip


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


def test_sonic_replay_uses_named_smpl_clip_and_clamps_lookahead(tmp_path):
  (tmp_path / "motion_names.json").write_text(json.dumps(["before", "dance", "after"]))
  np.save(tmp_path / "motion_ends.npy", np.array([1, 3, 4]))
  frames = np.zeros((4, SMPL_FRAME_DIM), dtype=np.float16)
  frames[:, 3] = [0.0, 0.1, 0.2, 0.3]
  frames[:, SMPL_JOINT_DIM] = 1.0
  np.save(tmp_path / SMPL_FRAMES_FILE, frames)
  clip = SmplReplayClip.load(tmp_path, "dance")
  np.testing.assert_array_equal(clip.frames, frames[1:3])
  np.testing.assert_array_equal(clip.window(0), frames[[1] + [2] * 9])
  np.testing.assert_array_equal(clip.window(1), np.repeat(frames[2:3], 10, axis=0))
  with pytest.raises(ValueError, match="Unknown clip"):
    SmplReplayClip.load(tmp_path, "missing")


def test_smpl_training_default_builds_one_encoder_and_trains_decoder():
  cfg = TrainConfig.from_task("SuperMimic-GenCoord-G1").runner
  cfg.actor_hidden_dims = (16,)
  wm = SimpleNamespace(
    representation=GenCoordRepresentation(29, torch.zeros(29)),
    num_goals=670,
    num_actions=29,
  )
  actor = build_actor(cfg, wm, "cpu").train()
  assert list(actor.encoders) == ["smpl"]
  assert actor.slot_ranges(2) == [(0, 2)]
  assert actor.decoder[0].in_features == 962

  obs = build_actor_obs_td({"smpl": torch.zeros(2, 780)}, torch.zeros(2, 10, 93))
  actions = actor(obs)
  assert actions.shape == (2, 29)
  assert not actor.auxiliary_loss().any()
  actions.square().mean().backward()
  assert actor.encoders["smpl"][0].weight.grad is not None
  assert actor.decoder[0].weight.grad is not None
