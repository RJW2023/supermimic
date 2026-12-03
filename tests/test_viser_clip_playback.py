from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
from mjlab.viewer import BaseViewer

from supermimic.runners.supermimic_runner import (
  SuperMimicRunnerCfg,
  build_actor,
  build_world_model,
)
from supermimic.scripts import play
from supermimic.scripts.cci_replay import CciReplayEnv, CciReplayViewer
from supermimic.scripts.pico_recording import PicoTrajectoryRecorder
from supermimic.scripts.viewers import create_wm_vis_model
from supermimic.tasks.env_cfgs import gencoord_env_cfg
from supermimic.tasks.task_spec import TaskSpec


def _write_motion(path, robot, length):
  joint_names = robot.build().joint_names
  np.savez(
    path,
    joint_names=joint_names,
    joint_pos=np.zeros((length, len(joint_names)), dtype=np.float32),
    joint_vel=np.zeros((length, len(joint_names)), dtype=np.float32),
    root_pos_w=np.tile(robot.init_state.pos, (length, 1)),
    root_quat_w=np.tile(robot.init_state.rot, (length, 1)),
    root_lin_vel_w=np.zeros((length, 3), dtype=np.float32),
    root_ang_vel_w=np.zeros((length, 3), dtype=np.float32),
  )


def test_viser_restarts_the_selected_clip_on_environment_reset(tmp_path, monkeypatch):
  cfg = gencoord_env_cfg(play=True)
  robot = cfg.scene.entities["robot"]
  for name, length in (("first", 3), ("selected", 4)):
    _write_motion(tmp_path / f"{name}.npz", robot, length)
  cfg.terminations = {"motion_end": cfg.terminations["motion_end"]}
  torch.save({"dynamics": {}}, tmp_path / "world_model.pt")
  torch.save({}, tmp_path / "actor.pt")

  actor = Mock(task_specs=[TaskSpec("motion", 1, Mock())])
  actor.parameters.return_value = iter((torch.empty(0),))
  wm = Mock()
  monkeypatch.setattr(play, "load_env_cfg", lambda *args, **kwargs: cfg)
  monkeypatch.setattr(
    play, "infer_play_runner_cfg", lambda *args: SuperMimicRunnerCfg()
  )
  monkeypatch.setattr(play, "build_world_model", lambda *args: wm)
  monkeypatch.setattr(play, "build_actor", lambda *args, **kwargs: actor)

  class TestViewer(play.SuperMimicViserViewer):
    def __init__(self, **kwargs):
      # Run the command and environment with no browser or renderer.
      super().__init__(**kwargs, viser_server=Mock())

    def run(self, num_steps=None):
      self._setup_motion_clip_widget()
      dropdown = self._server.gui.add_dropdown.return_value
      on_selection = dropdown.on_update.call_args.args[0]
      on_selection(SimpleNamespace(target=SimpleNamespace(value="selected")))
      BaseViewer._process_actions(self)

      command = self.env.unwrapped.command_manager.get_term("motion")
      action = torch.zeros((self.env.num_envs, self.env.num_actions))
      resets = 0
      for _ in range(8):
        _, _, dones, _ = self.env.step(action)
        frame = command.time_steps.item()
        assert 3 <= frame < 7, f"Selected clip switched to frame {frame}"
        if dones.item():
          assert frame == 3
          resets += 1
      assert resets == 2

      self.request_reset()
      BaseViewer._process_actions(self)
      assert command.time_steps.item() == 3

  monkeypatch.setattr(play, "SuperMimicViserViewer", TestViewer)
  play.play(
    "SuperMimic-GenCoord-G1",
    play.PlayConfig(
      checkpoint_dir=tmp_path,
      motion_file=str(tmp_path / "*.npz"),
      device="cpu",
      viewer="viser",
    ),
  )


def test_cci_viser_keeps_sim_history_until_the_pico_stream_restarts(tmp_path):
  cfg = gencoord_env_cfg(play=True)
  cfg.scene.num_envs = 1
  cfg.seed = 12
  cfg.terminations = {}
  path = tmp_path / "reference.npz"
  _write_motion(path, cfg.scene.entities["robot"], 40)
  motion = play._PicoMotionCommandCfg(**vars(cfg.commands["motion"]))
  motion.motion_file = str(path)
  cfg.commands["motion"] = motion
  runner = SuperMimicRunnerCfg(
    actor_obs="proprio",
    history_length=10,
    slot_mix={"smpl": 1.0},
    actor_hidden_dims=(8,),
    dynamics_hidden_dims=(8,),
  )
  window = np.zeros((10, 82), dtype=np.float32)
  window[:, 72] = 1.0
  stream = SimpleNamespace(
    last_frame=9, pose_revision=1, latest_window=Mock(return_value=window)
  )

  output = tmp_path / "recording"
  with (
    closing(CciReplayEnv(cfg, "cpu")) as env,
    closing(
      PicoTrajectoryRecorder(output, env.unwrapped.scene["robot"].joint_names)
    ) as recorder,
  ):
    wm = build_world_model(runner, env, "cpu")
    actor = build_actor(runner, wm, "cpu").eval()
    viewer = CciReplayViewer(
      env=env,
      actor=actor,
      dynamics=wm.dynamics.eval(),
      representation=wm.representation,
      wm_vis_model=create_wm_vis_model(env.unwrapped.sim.mj_model),
      motion_names=(),
      sim_context=wm.sim_context,
      task_specs=actor.task_specs,
      initial_task="smpl",
      pose_stream=stream,
      viser_server=Mock(),
    )
    viewer.pico_recorder = recorder
    for _ in range(32):
      assert viewer.step_and_predict()
    assert viewer.step_in_rollout == 0
    previous = viewer._gt_history
    assert viewer.step_and_predict()
    torch.testing.assert_close(viewer._gt_history[:, :-1], previous[:, 1:])

    stream.pose_revision += 1
    assert viewer.step_and_predict()
    assert viewer.step_in_rollout == 1
    history = viewer._gt_history
    torch.testing.assert_close(history, history[:, -1:].expand_as(history))

    stream.latest_window.return_value = None
    assert not viewer.step_and_predict()
    assert viewer._gt_history is None and viewer._wm_history is None
    assert viewer._step_count == 34

  np.testing.assert_array_equal(np.load(output / "motion_ends.npy"), [33, 34])
  assert np.load(output / "joint_pos.npy").shape == (34, 29)
  smpl = np.load(output / "smpl_frames.npy")
  assert smpl.shape == (34, 76) and smpl.dtype == np.float16
