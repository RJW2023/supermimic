"""Tests for the Unitree Dex3-1 G1 model and SONIC-style 6-DOF SMPL wrist input."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from supermimic.replay_buffer import FieldSpec, ReplayBuffer
from supermimic.representations import NUM_GOAL_FRAMES, GenCoordRepresentation
from supermimic.runners.run_config import infer_play_runner_cfg, load_play_runner_cfg
from supermimic.runners.supermimic_runner import (
  SuperMimicRunner,
  SuperMimicRunnerCfg,
  build_actor,
)
from supermimic.scripts.pico_recording import PicoTrajectoryRecorder
from supermimic.tasks.env_cfgs import (
  DEX3_DECIMATION,
  DEX3_NCONMAX,
  DEX3_NJMAX,
  DEX3_PHYSICS_DT,
  RUBBER_DECIMATION,
  RUBBER_NCONMAX,
  RUBBER_NJMAX,
  RUBBER_PHYSICS_DT,
  SONIC_MASS_DR_RANGE,
  configure_g1_hand_model,
  gencoord_env_cfg,
)
from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_FRAMES_FILE,
  SMPL_GOAL_DIM,
  SMPL_JOINT_DIM,
  SMPL_WRIST_DIM,
  SMPL_WRIST_FILE,
  SMPL_WRIST_FRAME_DIM,
  SMPL_WRIST_GOAL_DIM,
  SMPL_WRIST_ISAACLAB_INDICES,
  SMPL_WRIST_JOINT_NAMES,
  SMPL_WRIST_MUJOCO_INDICES,
  build_smpl_goal,
  make_smpl_task,
)
from supermimic.utils.g1_dds_bridge import G1_JOINTS
from supermimic.utils.g1_dex3 import (
  DEX3_WRIST_YAW_MASS,
  RUBBER_WRIST_YAW_MASS,
  get_g1_dex3_robot_cfg,
  infer_checkpoint_hand_model,
)
from supermimic.utils.real_deploy_logger import RealDeployLogger, SmplInputDiagnostics
from supermimic.utils.smpl_replay import SmplReplayClip


def _pack_sonic_v3_pose(
  indices: np.ndarray,
  joints: np.ndarray,
  quats: np.ndarray,
  joint_pos: np.ndarray | None = None,
) -> bytes:
  fields = [
    {"name": "frame_index", "dtype": "i64", "shape": list(indices.shape)},
    {"name": "smpl_joints", "dtype": "f32", "shape": list(joints.shape)},
    {"name": "body_quat_w", "dtype": "f32", "shape": list(quats.shape)},
  ]
  payload = [
    np.asarray(indices, dtype="<i8").tobytes(),
    np.asarray(joints, dtype="<f4").tobytes(),
    np.asarray(quats, dtype="<f4").tobytes(),
  ]
  if joint_pos is not None:
    fields.append(
      {"name": "joint_pos", "dtype": "f64", "shape": list(joint_pos.shape)}
    )
    payload.append(np.asarray(joint_pos, dtype="<f8").tobytes())
  header = (
    json.dumps(
      {"v": 3, "endian": "le", "count": len(indices), "fields": fields},
      separators=(",", ":"),
    )
    .encode("utf-8")
    .ljust(1280, b"\x00")
  )
  return b"pose" + header + b"".join(payload)


def test_dex3_hand_model_matches_sonic_main_urdf_physics_and_stays_29dof():
  dex3 = get_g1_dex3_robot_cfg("dex3").build().spec.compile()
  rubber = get_g1_dex3_robot_cfg("rubber").build().spec.compile()

  assert dex3.nbody == rubber.nbody
  assert dex3.njnt == rubber.njnt
  assert dex3.nu == rubber.nu == 29
  assert pytest.approx(dex3.body_mass.sum(), abs=1e-3) == 34.3942

  for side in ("left", "right"):
    body = dex3.body(f"{side}_wrist_yaw_link")
    assert pytest.approx(float(body.mass[0]), rel=1e-6) == DEX3_WRIST_YAW_MASS
    assert float(body.ipos[0]) > 0.095
    for suffix in ("", "_index", "_middle", "_thumb"):
      geom = dex3.geom(f"{side}_hand{suffix}_collision")
      assert int(geom.contype[0]) == 1
      assert int(geom.conaffinity[0]) == 1
    vis = dex3.geom(f"{side}_dex3_hand_visual")
    assert int(vis.contype[0]) == 0
    assert int(vis.conaffinity[0]) == 0

  assert (
    pytest.approx(float(rubber.body("left_wrist_yaw_link").mass[0]), rel=1e-5)
    == RUBBER_WRIST_YAW_MASS
  )


def test_gencoord_env_cfg_defaults_to_dex3_and_infers_checkpoint_hand_model():
  from mjlab.asset_zoo.robots import G1_ACTION_SCALE

  from supermimic.utils.sonic_idle_policy import (
    SONIC_ACTION_SCALE,
    SONIC_ARMATURE,
    SONIC_KD,
    SONIC_KP,
  )

  orig_hp_scale = G1_ACTION_SCALE[".*_hip_pitch_joint"]
  dex3_cfg = gencoord_env_cfg(play=False)
  assert dex3_cfg.sim.mujoco.timestep == DEX3_PHYSICS_DT == 0.0025
  assert dex3_cfg.decimation == DEX3_DECIMATION == 8
  assert pytest.approx(dex3_cfg.sim.mujoco.timestep * dex3_cfg.decimation) == 0.02
  assert dex3_cfg.sim.nconmax == DEX3_NCONMAX == 64
  assert dex3_cfg.sim.njmax == DEX3_NJMAX == 512
  assert all(s.name != "self_collision" for s in dex3_cfg.scene.sensors)
  assert SONIC_MASS_DR_RANGE == (0.8, 1.5)
  assert dex3_cfg.events["body_mass"].params["ranges"] == (0.8, 1.5)

  # Global G1_ACTION_SCALE must not be mutated; dex3 hip_pitch matches SONIC fully.
  assert G1_ACTION_SCALE[".*_hip_pitch_joint"] == orig_hp_scale
  assert dex3_cfg.actions["joint_pos"].scale[".*_hip_pitch_joint"] == pytest.approx(
    SONIC_ACTION_SCALE[0]
  )
  hp_act = [
    a
    for a in dex3_cfg.scene.entities["robot"].articulation.actuators
    if ".*_hip_pitch_joint" in a.target_names_expr
  ]
  assert len(hp_act) == 1
  assert hp_act[0].stiffness == pytest.approx(SONIC_KP[0])
  assert hp_act[0].damping == pytest.approx(SONIC_KD[0])
  assert hp_act[0].armature == pytest.approx(SONIC_ARMATURE[0])

  m = dex3_cfg.scene.entities["robot"].build().spec.compile()
  assert pytest.approx(float(m.body("left_wrist_yaw_link").mass[0]), rel=1e-6) == (
    DEX3_WRIST_YAW_MASS
  )

  # Switching to legacy rubber restores original 5ms/dec=4/nconmax=35/njmax=250 & hip_pitch scale.
  configure_g1_hand_model(dex3_cfg, "rubber")
  assert dex3_cfg.sim.mujoco.timestep == RUBBER_PHYSICS_DT == 0.005
  assert dex3_cfg.decimation == RUBBER_DECIMATION == 4
  assert dex3_cfg.sim.nconmax == RUBBER_NCONMAX == 35
  assert dex3_cfg.sim.njmax == RUBBER_NJMAX == 250
  assert dex3_cfg.actions["joint_pos"].scale[".*_hip_pitch_joint"] == pytest.approx(
    orig_hp_scale
  )

  # Legacy pre-DR checkpoint (33-dim sim_context) -> rubber.
  assert infer_checkpoint_hand_model({"sim_context": {"mean": torch.zeros(33)}}) == "rubber"
  # Rubber-hand DR checkpoints (~0.29 kg under 0.8-1.5, ~0.42 kg under legacy 0.8-2.5) -> rubber.
  for val in (0.293, 0.42):
    rubber_mean = torch.zeros(36)
    rubber_mean[-3:] = torch.tensor([12.9, val, val])
    assert infer_checkpoint_hand_model({"sim_context": {"mean": rubber_mean}}) == "rubber"
  # Dex3-1 DR checkpoints (~0.90 kg under 0.8-1.5, ~1.29 kg under legacy 0.8-2.5) -> dex3.
  for val in (0.898, 1.289):
    dex3_mean = torch.zeros(36)
    dex3_mean[-3:] = torch.tensor([12.9, val, val])
    assert infer_checkpoint_hand_model({"sim_context": {"mean": dex3_mean}}) == "dex3"


def test_smpl_task_with_6dof_wrist_matches_canonical_mujoco_indices():
  frames = torch.zeros(6, SMPL_FRAME_DIM, dtype=torch.float16)
  frames[:, SMPL_JOINT_DIM] = 1.0
  joint_pos = torch.zeros(6, 29, dtype=torch.float32)
  expected_wrists = torch.arange(36, dtype=torch.float32).reshape(6, 6) * 0.05
  for col, mj_idx in enumerate(SMPL_WRIST_MUJOCO_INDICES):
    joint_pos[:, mj_idx] = expected_wrists[:, col]

  motion = SimpleNamespace(
    motion_ends=torch.tensor([3, 6]),
    joint_pos=joint_pos,
  )
  aux = torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 2)

  task = make_smpl_task(frames, include_wrist=True)
  assert task.goal_dim == SMPL_WRIST_GOAL_DIM == 840
  goal = task.extract_training_goal(motion, torch.tensor([1, 4]), aux)
  assert goal.shape == (2, SMPL_WRIST_GOAL_DIM)
  per_frame = goal.reshape(2, NUM_GOAL_FRAMES, SMPL_JOINT_DIM + 6 + SMPL_WRIST_DIM)
  # Clip 0 ends at frame 2 -> [1, 2, 2, ...]; clip 1 ends at frame 5 -> [4, 5, 5, ...].
  torch.testing.assert_close(per_frame[0, 0, -6:], expected_wrists[1])
  torch.testing.assert_close(per_frame[0, 1, -6:], expected_wrists[2])
  torch.testing.assert_close(per_frame[0, 9, -6:], expected_wrists[2])
  torch.testing.assert_close(per_frame[1, 0, -6:], expected_wrists[4])
  torch.testing.assert_close(per_frame[1, 1, -6:], expected_wrists[5])

  # Build goal directly from 82-dim window matches the task output.
  win82 = torch.cat((frames[[1] + [2] * 9].float(), expected_wrists[[1] + [2] * 9]), dim=-1)
  torch.testing.assert_close(
    build_smpl_goal(win82.unsqueeze(0), aux[:1, 3:7]), goal[:1]
  )


def test_run_config_auto_detects_legacy_780_and_new_840_smpl_checkpoints(tmp_path):
  wm = SimpleNamespace(
    representation=GenCoordRepresentation(29, torch.zeros(29)),
    num_goals=670,
    num_actions=29,
  )
  dynamics = {
    "mlp.0.weight": torch.zeros(16, 100),
    "mlp.2.weight": torch.zeros(64, 16),
    "state_normalizer._mean": torch.zeros(64),
  }

  for include_wrist, expected_dim in ((False, SMPL_GOAL_DIM), (True, SMPL_WRIST_GOAL_DIM)):
    cfg = SuperMimicRunnerCfg(
      actor_obs="proprio",
      history_length=10,
      actor_hidden_dims=(16,),
      slot_mix={"motion": 0.0, "velocity": 0.0, "smpl": 1.0},
      smpl_include_wrist=include_wrist,
    )
    actor = build_actor(cfg, wm, "cpu", training=False)
    assert actor.encoders["smpl"][0].in_features == expected_dim
    state = actor.state_dict()

    inferred = infer_play_runner_cfg("SuperMimic-GenCoord-G1", state, dynamics)
    assert inferred.smpl_include_wrist is include_wrist

    # Simulate an older runner_cfg.json missing the new `smpl_include_wrist` key.
    ckpt_dir = tmp_path / f"ckpt_{expected_dim}"
    ckpt_dir.mkdir()
    (ckpt_dir / "runner_cfg.json").write_text(
      json.dumps(
        {
          "runner_cfg": {
            "representation": "gencoord",
            "actor_obs": "proprio",
            "history_length": 10,
            "latent_dim": 32,
            "actor_hidden_dims": [16],
            "dynamics_hidden_dims": [16],
            "slot_mix": {"motion": 0.0, "velocity": 0.0, "smpl": 1.0},
          }
        }
      )
    )
    loaded = load_play_runner_cfg("SuperMimic-GenCoord-G1", ckpt_dir, state, dynamics)
    assert loaded.smpl_include_wrist is include_wrist


def test_decode_sonic_pose_extracts_isaaclab_wrist_angles_in_canonical_order():
  pytest.importorskip("zmq")
  from supermimic.utils.sonic_pose import SonicPoseWindow, decode_sonic_pose

  n = NUM_GOAL_FRAMES
  indices = np.arange(n, dtype=np.int64)
  joints = np.zeros((n, 24, 3), dtype=np.float32)
  quats = np.zeros((n, 4), dtype=np.float32)
  quats[:, 0] = 1.0

  # Populate SONIC IsaacLab indices [23, 25, 27, 24, 26, 28] with distinct values.
  joint_pos = np.zeros((n, 29), dtype=np.float64)
  expected = np.array([0.11, -0.22, 0.33, -0.44, 0.55, -0.66], dtype=np.float32)
  for out_col, isaac_idx in enumerate(SMPL_WRIST_ISAACLAB_INDICES):
    joint_pos[:, isaac_idx] = expected[out_col] + np.arange(n) * 0.01

  packet = _pack_sonic_v3_pose(indices, joints, quats, joint_pos)
  pose = decode_sonic_pose(packet)
  assert pose.frames.shape == (n, SMPL_FRAME_DIM)
  assert pose.wrist is not None and pose.wrist.shape == (n, SMPL_WRIST_DIM)
  np.testing.assert_allclose(pose.wrist[0], expected, atol=1e-6)
  np.testing.assert_allclose(pose.wrist[-1], expected + (n - 1) * 0.01, atol=1e-6)

  win = SonicPoseWindow(include_wrist=True)
  window = win.update(pose, now=1.0)
  assert window is not None and window.shape == (n, SMPL_WRIST_FRAME_DIM)
  np.testing.assert_allclose(window[0, SMPL_FRAME_DIM:], expected, atol=1e-6)


def test_smpl_replay_and_recording_round_trip_with_wrist(tmp_path):
  # 1) Standard dataset replay reads wrist angles from joint_pos.npy.
  ds = tmp_path / "dataset"
  ds.mkdir()
  (ds / "motion_names.json").write_text(json.dumps(["clip_a"]))
  (ds / "joint_names.json").write_text(json.dumps(list(G1_JOINTS)))
  np.save(ds / "motion_ends.npy", np.array([4], dtype=np.int64))
  smpl = np.zeros((4, SMPL_FRAME_DIM), dtype=np.float16)
  smpl[:, SMPL_JOINT_DIM] = 1.0
  np.save(ds / SMPL_FRAMES_FILE, smpl)
  jp = np.zeros((4, 29), dtype=np.float32)
  for col, mj_idx in enumerate(SMPL_WRIST_MUJOCO_INDICES):
    jp[:, mj_idx] = (col + 1) * 0.1
  np.save(ds / "joint_pos.npy", jp)

  clip = SmplReplayClip.load(ds, "clip_a", include_wrist=True)
  assert clip.frames.shape == (4, SMPL_WRIST_FRAME_DIM)
  np.testing.assert_allclose(
    clip.frames[0, SMPL_FRAME_DIM:], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], atol=1e-6
  )

  # 2) Recording an 82-dim PICO stream writes 76-dim smpl_frames.npy + 6-dim smpl_wrist.npy.
  rec_dir = tmp_path / "rec"
  rec = PicoTrajectoryRecorder(rec_dir, G1_JOINTS)
  g1 = np.zeros(13 + 2 * 29, dtype=np.float32)
  g1[3] = 1.0
  smpl82 = np.zeros(SMPL_WRIST_FRAME_DIM, dtype=np.float32)
  smpl82[SMPL_JOINT_DIM] = 1.0
  smpl82[SMPL_FRAME_DIM:] = [-0.5, 0.4, -0.3, 0.2, -0.1, 0.6]
  rec.append(g1, smpl82)
  rec.append(g1, smpl82)
  rec.close()

  assert np.load(rec_dir / SMPL_FRAMES_FILE).shape == (2, SMPL_FRAME_DIM)
  assert np.load(rec_dir / SMPL_WRIST_FILE).shape == (2, SMPL_WRIST_DIM)
  replayed = SmplReplayClip.load(rec_dir, "pose_001", include_wrist=True)
  np.testing.assert_allclose(
    replayed.frames[0, SMPL_FRAME_DIM:], [-0.5, 0.4, -0.3, 0.2, -0.1, 0.6], atol=1e-6
  )


def test_real_deploy_logger_supports_82_dim_smpl_with_wrist(tmp_path):
  log_dir = tmp_path / "real_log"
  logger = RealDeployLogger(log_dir, smpl_frame_dim=SMPL_WRIST_FRAME_DIM)
  state = SimpleNamespace(
    stamp=1.0,
    quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    gyro=np.zeros(3, dtype=np.float32),
    q=np.zeros(29, dtype=np.float32),
    dq=np.zeros(29, dtype=np.float32),
    upright=1.0,
    robot_tick_ms=10,
  )
  win = np.zeros((NUM_GOAL_FRAMES, SMPL_WRIST_FRAME_DIM), dtype=np.float32)
  win[:, SMPL_JOINT_DIM] = 1.0
  win[-1, SMPL_FRAME_DIM:] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
  logger.record(
    tick=1.0,
    state=state,
    phase="smpl_pose",
    mode="POSE",
    cmd_q=np.zeros(29, dtype=np.float32),
    cmd_kp=np.zeros(29, dtype=np.float32),
    cmd_kd=np.zeros(29, dtype=np.float32),
    smpl_input=SmplInputDiagnostics(window=win, reference=win[0], pose_frame=7),
  )
  logger.close()

  header = (log_dir / "smpl_input.csv").read_text().splitlines()[0].split(",")
  for name in SMPL_WRIST_JOINT_NAMES:
    assert f"smpl_{name}" in header
  z = np.load(log_dir / "trajectory.npz")
  assert z["smpl_window"].shape == (1, NUM_GOAL_FRAMES, SMPL_WRIST_FRAME_DIM)
  np.testing.assert_allclose(
    z["smpl_input"][0, SMPL_FRAME_DIM:], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], atol=1e-6
  )


def test_runner_nan_guard_isolates_diverged_env_and_protects_normalizers():
  from tensordict import TensorDict

  num_envs, state_dim, act_dim = 4, 8, 4
  reset_calls: list[list[int]] = []

  def _fake_reset(env_ids=None):
    ids = env_ids.tolist() if env_ids is not None else list(range(num_envs))
    reset_calls.append(ids)
    return {
      "full_state": torch.zeros(num_envs, state_dim),
      "actor": torch.zeros(num_envs, act_dim),
    }, {}

  def _fake_step(actions):
    assert torch.isfinite(actions).all(), "NaN guard must sanitize actions before env.step"
    next_full = torch.ones(num_envs, state_dim)
    next_actor = torch.ones(num_envs, act_dim)
    rewards = torch.ones(num_envs)
    # Env 1 blows up to NaN during physics stepping.
    next_full[1, 3] = float("nan")
    next_actor[1, 0] = float("nan")
    rewards[1] = float("nan")
    dones = torch.zeros(num_envs, dtype=torch.long)
    extras = {
      "time_outs": torch.zeros(num_envs, dtype=torch.bool),
      "log": {"ok_metric": 1.0, "bad_metric": float("nan")},
    }
    return (
      TensorDict({"full_state": next_full, "actor": next_actor}, batch_size=[num_envs]),
      rewards,
      dones,
      extras,
    )

  motion_cmd = SimpleNamespace(time_steps=torch.zeros(num_envs, dtype=torch.long))
  unwrapped = SimpleNamespace(
    command_manager=SimpleNamespace(get_term=lambda _name: motion_cmd),
    reset=_fake_reset,
  )
  env = SimpleNamespace(num_envs=num_envs, unwrapped=unwrapped, step=_fake_step)

  wm_norm_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
  actor_norm_batches: list[TensorDict] = []

  runner = SuperMimicRunner.__new__(SuperMimicRunner)
  runner.env = env
  runner.device = "cpu"
  runner.action_manager = SimpleNamespace(action=torch.zeros(num_envs, act_dim))
  runner.replay_buffer = ReplayBuffer(
    schema={
      "state": FieldSpec(state_dim),
      "action": FieldSpec(act_dim),
      "prev_action": FieldSpec(act_dim),
      "motion_time": FieldSpec(dtype=torch.long),
      "terminated": FieldSpec(dtype=torch.bool),
      "truncated": FieldSpec(dtype=torch.bool),
    },
    buffer_size=4,
    num_envs=num_envs,
    device="cpu",
  )
  runner._pending_norm_updates = []
  runner._nan_env_resets = 0
  runner._nan_guard_warnings = 0
  runner.world_model_learner = SimpleNamespace(
    update_normalization=lambda s, a: wm_norm_batches.append((s.clone(), a.clone()))
  )
  runner.policy_learner = SimpleNamespace(
    actor=SimpleNamespace(
      train=lambda: None,
      update_normalization=lambda td: actor_norm_batches.append(td.clone()),
    )
  )

  # Also inject a NaN action on env 2 to verify pre-step action sanitization.
  actions = torch.full((num_envs, act_dim), 0.25)
  actions[2, 0] = float("nan")
  curr_states = torch.full((num_envs, state_dim), 0.5)
  actor_td = TensorDict(
    {"obs": torch.ones(num_envs, 1, act_dim), "smpl": torch.ones(num_envs, 6)},
    batch_size=[num_envs],
  )

  next_obs, rewards, dones, extras = runner._step_and_store(
    actions, curr_states, actor_td=actor_td
  )
  runner._flush_normalization()

  # Env 1 (bad_post) was immediately reset; env 2 had bad_act; total 2 bad envs.
  assert reset_calls == [[1]]
  assert runner._nan_env_resets == 2
  assert torch.isfinite(next_obs["full_state"]).all()
  assert torch.isfinite(next_obs["actor"]).all()
  assert torch.isfinite(rewards).all()
  assert float(rewards[1]) == 0.0 and float(rewards[2]) == 0.0
  assert float(rewards[0]) == 1.0 and float(rewards[3]) == 1.0
  assert dones.tolist() == [0, 1, 1, 0]
  assert extras["time_outs"].tolist() == [False, True, True, False]
  assert "ok_metric" in extras["log"] and "bad_metric" not in extras["log"]

  # Replay buffer holds zero NaNs and marks envs 1 & 2 truncated.
  stored = runner.replay_buffer._storage[:, 0]
  assert torch.isfinite(stored["state"]).all()
  assert torch.isfinite(stored["action"]).all()
  assert stored["truncated"].tolist() == [False, True, True, False]

  # Normalizers only received the 2 clean rows (envs 0 and 3).
  assert len(wm_norm_batches) == 1
  assert wm_norm_batches[0][0].shape == (2, state_dim)
  assert torch.isfinite(wm_norm_batches[0][0]).all()
  assert torch.isfinite(wm_norm_batches[0][1]).all()
  assert len(actor_norm_batches) == 1
  assert actor_norm_batches[0].batch_size == torch.Size([2])
