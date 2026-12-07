import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.representations import GenCoordRepresentation
from supermimic.runners.supermimic_runner import build_actor
from supermimic.scripts.train import TrainConfig
from supermimic.tasks.env_cfgs import (
  G1_TORSO_COM_X_RANGE,
  SONIC_MASS_DR_BODIES,
  SONIC_MASS_DR_RANGE,
  SONIC_PUSH_INTERVAL_RANGE_S,
  gencoord_env_cfg,
)
from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_FRAMES_FILE,
  SMPL_GOAL_NOISE,
  SMPL_JOINT_DIM,
  SMPL_WRIST_GOAL_DIM,
  build_smpl_goal,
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


def test_training_default_builds_joint_encoders_and_trains_decoder():
  cfg = TrainConfig.from_task("SuperMimic-GenCoord-G1").runner
  assert cfg.slot_mix == {"motion": 0.5, "velocity": 0.0, "smpl": 0.5}
  assert cfg.save_interval == 10_000
  cfg.actor_hidden_dims = (16,)
  wm = SimpleNamespace(
    representation=GenCoordRepresentation(29, torch.zeros(29)),
    num_goals=670,
    num_actions=29,
  )
  actor = build_actor(cfg, wm, "cpu").train()
  assert list(actor.encoders) == ["motion", "velocity", "smpl"]
  assert actor.slot_ranges(2) == [(0, 1), (1, 1), (1, 2)]
  assert actor.decoder[0].in_features == 962

  obs = build_actor_obs_td(
    {
      "motion": torch.zeros(2, 640),
      "smpl": torch.zeros(2, SMPL_WRIST_GOAL_DIM),
    },
    torch.zeros(2, 10, 93),
  )
  actions = actor(obs)
  assert actions.shape == (2, 29)
  assert not actor.auxiliary_loss().any()
  actions.square().mean().backward()
  assert actor.encoders["motion"][0].weight.grad is not None
  assert actor.encoders["smpl"][0].weight.grad is not None
  assert actor.decoder[0].weight.grad is not None


def test_smpl_only_slot_mix_builds_one_encoder_and_trains_decoder():
  cfg = TrainConfig.from_task("SuperMimic-GenCoord-G1").runner
  cfg.slot_mix = {"motion": 0.0, "velocity": 0.0, "smpl": 1.0}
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

  obs = build_actor_obs_td(
    {"smpl": torch.zeros(2, SMPL_WRIST_GOAL_DIM)}, torch.zeros(2, 10, 93)
  )
  actions = actor(obs)
  assert actions.shape == (2, 29)
  assert not actor.auxiliary_loss().any()
  actions.square().mean().backward()
  assert actor.encoders["smpl"][0].weight.grad is not None
  assert actor.decoder[0].weight.grad is not None


def test_smpl_goal_uses_full_3d_robot_orientation():
  frames = torch.zeros(2, SMPL_FRAME_DIM, dtype=torch.float16)
  frames[:, SMPL_JOINT_DIM] = 1.0  # identity SMPL root quat
  motion = SimpleNamespace(motion_ends=torch.tensor([2]))
  # 30 deg pitch forward around +Y: quat = [cos(15 deg), 0, sin(15 deg), 0]
  theta = torch.tensor(torch.pi / 6)
  c, s = torch.cos(theta / 2), torch.sin(theta / 2)
  aux_pitched = torch.tensor([[0.0, 0.0, 0.0, c, 0.0, s, 0.0]])
  aux_level = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])

  task = make_smpl_task(frames)
  g_level = task.extract_training_goal(motion, torch.tensor([0]), aux_level)
  g_pitched = task.extract_training_goal(motion, torch.tensor([0]), aux_pitched)
  ori_level = g_level.reshape(1, 10, SMPL_JOINT_DIM + 6)[0, 0, -6:]
  ori_pitched = g_pitched.reshape(1, 10, SMPL_JOINT_DIM + 6)[0, 0, -6:]

  # Under full 3D inverse rotation R_y(-30 deg), col0 = [cos30, 0, sin30], col1 = [0, 1, 0].
  expected = torch.tensor(
    [torch.cos(theta), 0.0, 0.0, 1.0, torch.sin(theta), 0.0]
  )
  torch.testing.assert_close(ori_pitched, expected, atol=1e-5, rtol=1e-5)
  assert not torch.allclose(ori_pitched, ori_level)


def test_smpl_goal_noise_bounds_and_eval_determinism():
  torch.manual_seed(0)
  frames = torch.zeros(4, SMPL_FRAME_DIM, dtype=torch.float16)
  frames[:, SMPL_JOINT_DIM] = 1.0
  motion = SimpleNamespace(
    motion_ends=torch.tensor([4]),
    joint_pos=torch.zeros(4, 29, dtype=torch.float32),
  )
  aux = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]], requires_grad=True)

  clean_task = make_smpl_task(frames, goal_noise=0.0)
  noisy_task = make_smpl_task(frames, goal_noise=SMPL_GOAL_NOISE)
  clean = clean_task.extract_training_goal(motion, torch.tensor([0]), aux)
  noisy = noisy_task.extract_training_goal(motion, torch.tensor([0]), aux)
  diff = (noisy - clean).abs()
  assert diff.max() <= SMPL_GOAL_NOISE + 1e-6
  assert diff.max() > 0.01
  noisy.sum().backward()
  assert aux.grad is not None and torch.isfinite(aux.grad).all()

  # build_actor(training=False) disables SMPL goal noise for replay/eval.
  cfg = TrainConfig.from_task("SuperMimic-GenCoord-G1").runner
  cfg.actor_hidden_dims = (16,)
  wm = SimpleNamespace(
    representation=GenCoordRepresentation(29, torch.zeros(29)),
    num_goals=670,
    num_actions=29,
  )
  eval_actor = build_actor(cfg, wm, "cpu", frames, training=False)
  smpl_spec = next(spec for spec in eval_actor.task_specs if spec.name == "smpl")
  g1 = smpl_spec.extract_training_goal(motion, torch.tensor([0]), aux.detach())
  g2 = smpl_spec.extract_training_goal(motion, torch.tensor([0]), aux.detach())
  torch.testing.assert_close(g1, g2)
  ref_idx = torch.tensor([[0, 1, 2, 3, 3, 3, 3, 3, 3, 3]])
  ref_win = torch.cat(
    (frames[ref_idx].float(), torch.zeros(1, 10, 6, dtype=torch.float32)), dim=-1
  )
  torch.testing.assert_close(g1, build_smpl_goal(ref_win, aux.detach()[:, 3:7]))


def test_gencoord_env_cfg_sonic_dr_events():
  train_cfg = gencoord_env_cfg(play=False)
  assert set(train_cfg.events) == {
    "foot_friction",
    "base_com",
    "encoder_bias",
    "push_robot",
    "body_mass",
  }
  assert train_cfg.events["base_com"].params["ranges"][0] == G1_TORSO_COM_X_RANGE
  assert train_cfg.events["push_robot"].interval_range_s == SONIC_PUSH_INTERVAL_RANGE_S
  mass_event = train_cfg.events["body_mass"]
  assert mass_event.mode == "startup"
  assert tuple(mass_event.params["asset_cfg"].body_names) == SONIC_MASS_DR_BODIES
  assert mass_event.params["ranges"] == SONIC_MASS_DR_RANGE
  assert mass_event.params["operation"] == "scale"

  play_cfg = gencoord_env_cfg(play=True)
  assert "push_robot" not in play_cfg.events
  assert "body_mass" in play_cfg.events
  assert play_cfg.events["body_mass"].params["ranges"] == (1.0, 1.0)
