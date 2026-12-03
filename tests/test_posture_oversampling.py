"""Tests for high-value posture oversampling and ReturnSampler prior mixing."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from supermimic.runners.posture_oversampling import (
  PostureThresholds,
  build_high_value_posture_prior,
  format_posture_prior_summary,
)
from supermimic.runners.reset_sampling import ReturnSampler, ReturnSamplerCfg
from supermimic.runners.supermimic_runner import SuperMimicRunner

JOINT_NAMES = [
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
]


def _pitch_quat(pitch_rad: float) -> tuple[float, float, float, float]:
  half = 0.5 * pitch_rad
  return (math.cos(half), 0.0, math.sin(half), 0.0)


def _make_standing_clip(n: int) -> dict[str, torch.Tensor]:
  root_pos = torch.zeros(n, 3, dtype=torch.float32)
  root_pos[:, 2] = 0.78
  root_quat = torch.zeros(n, 4, dtype=torch.float32)
  root_quat[:, 0] = 1.0
  root_lin_vel = torch.zeros(n, 3, dtype=torch.float32)
  joint_pos = torch.zeros(n, len(JOINT_NAMES), dtype=torch.float32)
  joint_pos[:, 3] = 0.25  # left knee
  joint_pos[:, 9] = 0.25  # right knee
  smpl = torch.zeros(n, 76, dtype=torch.float32)
  smpl_joints = smpl[:, :72].view(n, 24, 3)
  # Pelvis-local Z: knees at -0.35 m, ankles at -0.75 m -> knee-above-ankle = +0.40 m.
  smpl_joints[:, 4, 2] = -0.35
  smpl_joints[:, 5, 2] = -0.35
  smpl_joints[:, 7, 2] = -0.75
  smpl_joints[:, 8, 2] = -0.75
  return {
    "root_pos_w": root_pos,
    "root_quat_w": root_quat,
    "root_lin_vel_w": root_lin_vel,
    "joint_pos": joint_pos,
    "smpl_frames": smpl,
  }


def _pack_clips(clips: list[dict[str, torch.Tensor]]) -> tuple[SimpleNamespace, torch.Tensor]:
  ends = []
  cursor = 0
  for clip in clips:
    cursor += clip["root_pos_w"].shape[0]
    ends.append(cursor)
  motion = SimpleNamespace(
    root_pos_w=torch.cat([c["root_pos_w"] for c in clips], dim=0),
    root_quat_w=torch.cat([c["root_quat_w"] for c in clips], dim=0),
    root_lin_vel_w=torch.cat([c["root_lin_vel_w"] for c in clips], dim=0),
    joint_pos=torch.cat([c["joint_pos"] for c in clips], dim=0),
    motion_ends=torch.tensor(ends, dtype=torch.long),
    time_step_total=cursor,
    fk=SimpleNamespace(joint_names=list(JOINT_NAMES)),
  )
  smpl = torch.cat([c["smpl_frames"] for c in clips], dim=0)
  return motion, smpl


def test_classifies_squat_bend_single_leg_and_rejects_negatives() -> None:
  # 7 clips of 40 frames each (4 bins per clip, 10 frames/bin -> 28 bins total).
  # Clip 0 (bins 0..3): neutral standing/walking (negative).
  c_walk = _make_standing_clip(40)
  c_walk["root_lin_vel_w"][:, 0] = 0.8

  # Clip 1 (bins 4..7): squat in bins 6..7 (frames 20..39), standing in bins 4..5.
  c_squat = _make_standing_clip(40)
  c_squat["root_pos_w"][20:, 2] = 0.45
  c_squat["joint_pos"][20:, 0] = -1.1  # left hip pitch flexion
  c_squat["joint_pos"][20:, 6] = -1.1  # right hip pitch flexion
  c_squat["joint_pos"][20:, 3] = 1.9  # left knee flexion
  c_squat["joint_pos"][20:, 9] = 1.9  # right knee flexion

  # Clip 2 (bins 8..11): kneeling (negative - hips straight, knees below ankles).
  c_kneel = _make_standing_clip(40)
  c_kneel["root_pos_w"][:, 2] = 0.42
  c_kneel["joint_pos"][:, 0] = 0.15
  c_kneel["joint_pos"][:, 6] = 0.15
  c_kneel["joint_pos"][:, 3] = 2.1
  c_kneel["joint_pos"][:, 9] = 2.1
  kneel_j = c_kneel["smpl_frames"][:, :72].view(40, 24, 3)
  kneel_j[:, 4, 2] = -0.40
  kneel_j[:, 5, 2] = -0.40
  kneel_j[:, 7, 2] = -0.35
  kneel_j[:, 8, 2] = -0.35

  # Clip 3 (bins 12..15): standing forward bend in bins 14..15 (frames 20..39).
  c_bend = _make_standing_clip(40)
  c_bend["root_pos_w"][20:, 2] = 0.70
  c_bend["root_quat_w"][20:] = torch.tensor(_pitch_quat(math.radians(30.0)))
  c_bend["joint_pos"][20:, 14] = math.radians(20.0)  # torso_pitch = 50 deg

  # Clip 4 (bins 16..19): prone plank (negative - low root_z and >90 deg pitch).
  c_plank = _make_standing_clip(40)
  c_plank["root_pos_w"][:, 2] = 0.35
  c_plank["root_quat_w"][:] = torch.tensor(_pitch_quat(math.radians(88.0)))
  c_plank["joint_pos"][:, 14] = math.radians(10.0)

  # Clip 5 (bins 20..23): slow single-leg balance in bins 22..23 (frames 20..39).
  c_single = _make_standing_clip(40)
  c_single["root_lin_vel_w"][20:, 0] = 0.05
  c_single["joint_pos"][20:, 3] = 1.4
  c_single["joint_pos"][20:, 0] = -0.7
  single_j = c_single["smpl_frames"][:, :72].view(40, 24, 3)
  single_j[20:, 7, 2] = -0.45  # left ankle lifted 30 cm above right ankle (-0.75)

  # Clip 6 (bins 24..27): fast sprinting with high foot lift (negative - speed_xy >= 0.55).
  c_sprint = _make_standing_clip(40)
  c_sprint["root_lin_vel_w"][:, 0] = 2.5
  sprint_j = c_sprint["smpl_frames"][:, :72].view(40, 24, 3)
  sprint_j[:, 7, 2] = -0.45

  motion, smpl = _pack_clips(
    [c_walk, c_squat, c_kneel, c_bend, c_plank, c_single, c_sprint]
  )
  result = build_high_value_posture_prior(
    motion,
    bin_count=28,
    smpl_frames=smpl,
    lead_in_bins=1,
    lead_in_weight=0.5,
  )
  assert result is not None
  assert abs(float(result.prior_probs.sum()) - 1.0) < 1e-6

  # Core bins: squat={6,7}, bend={14,15}, single_leg={22,23}.
  expected_core = {6, 7, 14, 15, 22, 23}
  actual_core = set(torch.nonzero(result.core_union_mask).flatten().tolist())
  assert actual_core == expected_core

  # With lead_in_bins=1, bins 5, 13, 21 also get positive prior weight (inside same clip).
  expected_support = expected_core | {5, 13, 21}
  actual_support = set(torch.nonzero(result.support_mask).flatten().tolist())
  assert actual_support == expected_support

  # Negative clips (walk 0..3, kneel 8..11, plank 16..19, sprint 24..27) have zero prior.
  for neg_bin in (*range(0, 4), *range(8, 12), *range(16, 20), *range(24, 28)):
    assert float(result.prior_probs[neg_bin]) == 0.0

  # Categories are balanced 1/3 each.
  for cat in ("squat", "bend", "single_leg"):
    assert abs(result.category_prior_mass[cat] - 1.0 / 3.0) < 1e-6
  assert abs(float(result.prior_probs[5:8].sum()) - 1.0 / 3.0) < 1e-6
  assert abs(float(result.prior_probs[13:16].sum()) - 1.0 / 3.0) < 1e-6
  assert abs(float(result.prior_probs[21:24].sum()) - 1.0 / 3.0) < 1e-6

  # Lead-in bin has half the weight of a full core posture bin.
  assert abs(float(result.prior_probs[5] / result.prior_probs[6]) - 0.5) < 1e-6

  # Joint-only fallback (smpl_frames=None) still finds all three categories cleanly.
  result_no_smpl = build_high_value_posture_prior(
    motion, bin_count=28, smpl_frames=None, lead_in_bins=1, lead_in_weight=0.5
  )
  assert result_no_smpl is not None
  assert set(torch.nonzero(result_no_smpl.core_union_mask).flatten().tolist()) == expected_core


def test_lead_in_never_crosses_clip_boundary() -> None:
  # Clip 0 (bins 0..1): neutral standing.
  # Clip 1 (bins 2..3): squat right at start of clip 1 (bin 2).
  c_stand = _make_standing_clip(20)
  c_squat = _make_standing_clip(20)
  c_squat["root_pos_w"][:10, 2] = 0.45
  c_squat["joint_pos"][:10, 0] = -1.2
  c_squat["joint_pos"][:10, 6] = -1.2
  c_squat["joint_pos"][:10, 3] = 1.8
  c_squat["joint_pos"][:10, 9] = 1.8

  motion, smpl = _pack_clips([c_stand, c_squat])
  result = build_high_value_posture_prior(
    motion, bin_count=4, smpl_frames=smpl, lead_in_bins=3, lead_in_weight=0.5
  )
  assert result is not None
  assert float(result.prior_probs[0]) == 0.0
  assert float(result.prior_probs[1]) == 0.0
  assert abs(float(result.prior_probs[2]) - 1.0) < 1e-6


def test_chunked_computation_matches_single_pass() -> None:
  c_stand = _make_standing_clip(30)
  c_squat = _make_standing_clip(30)
  c_squat["root_pos_w"][10:, 2] = 0.48
  c_squat["joint_pos"][10:, 0] = -1.0
  c_squat["joint_pos"][10:, 6] = -1.0
  c_squat["joint_pos"][10:, 3] = 1.7
  c_squat["joint_pos"][10:, 9] = 1.7
  motion, smpl = _pack_clips([c_stand, c_squat])

  full = build_high_value_posture_prior(
    motion,
    bin_count=6,
    smpl_frames=smpl,
    thresholds=PostureThresholds(chunk_size=1000),
  )
  chunked = build_high_value_posture_prior(
    motion,
    bin_count=6,
    smpl_frames=smpl,
    thresholds=PostureThresholds(chunk_size=7),
  )
  assert full is not None and chunked is not None
  assert torch.allclose(full.prior_probs, chunked.prior_probs, atol=1e-7)
  assert torch.equal(full.core_union_mask, chunked.core_union_mask)
  assert torch.equal(full.support_mask, chunked.support_mask)


def test_empty_dataset_matches_returns_none() -> None:
  motion, smpl = _pack_clips([_make_standing_clip(40)])
  assert build_high_value_posture_prior(motion, bin_count=4, smpl_frames=smpl) is None


def test_return_sampler_prior_mixing_and_zero_share_identity() -> None:
  prior = torch.tensor([0.0, 0.5, 0.5, 0.0])

  # Zero high_value_share behaves identically to stock ReturnSampler.
  s_plain = ReturnSampler(ReturnSamplerCfg(horizon=1), 4, 40, 1, 1.0)
  s_zero = ReturnSampler(
    ReturnSamplerCfg(horizon=1, high_value_share=0.0),
    4,
    40,
    1,
    1.0,
    prior_probs=prior,
  )
  s_plain.value[0] = 30.0
  s_zero.value[0] = 30.0
  w_plain = s_plain.record(
    torch.tensor([35]),
    torch.tensor([1.0]),
    torch.tensor([False]),
    torch.tensor([False]),
    torch.tensor([False]),
  )
  w_zero = s_zero.record(
    torch.tensor([35]),
    torch.tensor([1.0]),
    torch.tensor([False]),
    torch.tensor([False]),
    torch.tensor([False]),
  )
  assert w_plain is not None and w_zero is not None
  assert torch.equal(w_plain, w_zero)
  assert s_zero.last_high_value_prob is None

  # Positive high_value_share mixes prior into initial and updated distributions.
  share = 0.2
  s_hv = ReturnSampler(
    ReturnSamplerCfg(horizon=1, high_value_share=share),
    4,
    40,
    1,
    1.0,
    prior_probs=prior,
  )
  init = s_hv.initial_distribution()
  expected_init = (1.0 - share) * torch.full((4,), 0.25) + share * prior
  assert torch.allclose(init, expected_init, atol=1e-6)
  assert s_hv.last_high_value_prob is not None
  assert abs(s_hv.last_high_value_prob - float(expected_init[1:3].sum())) < 1e-6

  # Hard bin outside prior still receives return-based focus on the (1 - share) mass.
  s_hv.value[0] = 30.0
  w_hv = s_hv.record(
    torch.tensor([35]),
    torch.tensor([1.0]),
    torch.tensor([False]),
    torch.tensor([False]),
    torch.tensor([False]),
  )
  assert w_hv is not None
  assert abs(float(w_hv.sum()) - 1.0) < 1e-6
  assert torch.allclose(w_hv, (1.0 - share) * w_plain + share * prior, atol=1e-6)
  assert float(w_hv[1:3].sum()) >= share


def test_runner_configure_reset_sampling_pushes_initial_prior() -> None:
  c_stand = _make_standing_clip(40)
  c_squat = _make_standing_clip(40)
  c_squat["root_pos_w"][:, 2] = 0.45
  c_squat["joint_pos"][:, 0] = -1.1
  c_squat["joint_pos"][:, 6] = -1.1
  c_squat["joint_pos"][:, 3] = 1.9
  c_squat["joint_pos"][:, 9] = 1.9
  motion, smpl = _pack_clips([c_stand, c_squat])

  pushed: list[torch.Tensor] = []
  motion_cmd = SimpleNamespace(
    cfg=SimpleNamespace(sampling_mode="external"),
    bin_count=8,
    set_sampling_distribution=lambda probs: pushed.append(probs.clone()),
  )
  runner = SuperMimicRunner.__new__(SuperMimicRunner)
  runner.cfg = SimpleNamespace(
    sampling_mode="return",
    return_sampler=ReturnSamplerCfg(high_value_share=0.15, high_value_lead_in_bins=0),
  )
  runner.motion = motion
  runner.motion_cmd = motion_cmd
  runner.env = SimpleNamespace(num_envs=4)
  runner.wm_env = SimpleNamespace(max_step_reward=1.0)
  runner.device = "cpu"
  runner._smpl_frames = smpl

  runner._configure_reset_sampling()
  assert len(pushed) == 1
  assert abs(float(pushed[0].sum()) - 1.0) < 1e-6
  # Squat occupies bins 4..7 (natural 50%) + 0.15 prior -> 0.85*0.5 + 0.15 = 0.575.
  assert abs(float(pushed[0][4:].sum()) - 0.575) < 1e-6

  # Non-return sampling mode with high_value_share > 0 fails fast.
  runner.cfg = SimpleNamespace(
    sampling_mode="uniform",
    return_sampler=ReturnSamplerCfg(high_value_share=0.15),
  )
  runner.motion_cmd.cfg.sampling_mode = "uniform"
  with pytest.raises(ValueError, match="requires sampling_mode='return'"):
    runner._configure_reset_sampling()


def test_format_summary_is_readable() -> None:
  c_stand = _make_standing_clip(40)
  c_squat = _make_standing_clip(40)
  c_squat["root_pos_w"][:, 2] = 0.45
  c_squat["joint_pos"][:, 0] = -1.1
  c_squat["joint_pos"][:, 6] = -1.1
  c_squat["joint_pos"][:, 3] = 1.9
  c_squat["joint_pos"][:, 9] = 1.9
  motion, smpl = _pack_clips([c_stand, c_squat])
  result = build_high_value_posture_prior(motion, bin_count=8, smpl_frames=smpl)
  assert result is not None
  text = format_posture_prior_summary(result, high_value_share=0.12, lead_in_bins=3)
  assert "High-value posture oversampling enabled" in text
  assert "squat" in text and "bend" in text and "single_leg" in text
