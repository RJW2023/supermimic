"""Kinematics-based high-value posture prior for RSI reset oversampling.

Identifies three under-represented, high-value bipedal balance/control posture
categories directly from the loaded motion dataset (without duplicating files on
disk):

1. ``squat`` — standing squats, crouches, and deep lunges (lowered pelvis,
   upright torso, flexed knees and hips, knees strictly above ankles so kneeling
   and floor-sitting clips are excluded).
2. ``bend`` — standing / semi-squat forward bends and stoops (pelvis remains at
   standing height, torso pitched strongly forward without becoming prone).
3. ``single_leg`` — slow / quasi-static single-leg support, balance, and leg
   lifts (standing upright, low horizontal root speed so sprinting strides are
   excluded, large vertical ankle separation).

Categories are normalized individually and combined with configurable weights
(default balanced 1:1:1) plus a short intra-clip lead-in window so resets
practice both transitioning into and holding each posture.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.tasks.tracking.mdp.commands import MotionLoader

# SMPL 24-joint indices inside smpl_frames[:, :72].view(-1, 24, 3).
_SMPL_LEFT_KNEE = 4
_SMPL_RIGHT_KNEE = 5
_SMPL_LEFT_ANKLE = 7
_SMPL_RIGHT_ANKLE = 8

POSTURE_CATEGORIES = ("squat", "bend", "single_leg")


@dataclass(frozen=True)
class PostureThresholds:
  """Physical thresholds calibrated on BONES-SEED G1 + SMPL paired trajectories."""

  # 1. Squat / crouch / deep lunge (bipedal, excludes kneeling & floor-sitting).
  squat_min_root_z: float = 0.22
  squat_max_root_z: float = 0.65
  squat_min_upright: float = 0.50
  squat_min_max_knee_rad: float = 1.00
  squat_max_min_hip_pitch_rad: float = -0.55
  squat_min_knee_above_ankle_m: float = 0.12

  # 2. Standing / semi-squat forward bend / stoop (excludes planks & floor work).
  bend_min_root_z: float = 0.52
  bend_min_torso_pitch_deg: float = 35.0
  bend_max_torso_pitch_deg: float = 85.0
  bend_min_upright: float = 0.20

  # 3. Slow / static single-leg support (excludes running strides & floor kicks).
  single_leg_min_root_z: float = 0.58
  single_leg_min_upright: float = 0.78
  single_leg_max_speed_xy: float = 0.55
  single_leg_min_foot_dz_m: float = 0.15
  # Joint-only fallback when smpl_frames is not loaded (e.g. G1-only training).
  single_leg_fallback_min_knee_diff_rad: float = 0.70
  single_leg_fallback_min_max_knee_rad: float = 0.95
  single_leg_fallback_min_hip_diff_rad: float = 0.35

  # Bin aggregation.
  min_frames_per_bin: int = 2
  chunk_size: int = 1_000_000


@dataclass(frozen=True)
class PosturePriorResult:
  """Per-bin high-value posture prior distribution and diagnostic statistics."""

  prior_probs: torch.Tensor
  core_union_mask: torch.Tensor
  support_mask: torch.Tensor
  category_frame_fracs: dict[str, float]
  category_core_bin_fracs: dict[str, float]
  category_support_bin_fracs: dict[str, float]
  category_prior_mass: dict[str, float]


def _resolve_joint_indices(joint_names: list[str]) -> dict[str, int]:
  required = (
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_knee_joint",
    "right_knee_joint",
    "waist_pitch_joint",
  )
  missing = [name for name in required if name not in joint_names]
  if missing:
    raise ValueError(
      f"High-value posture oversampling requires joints {missing}, "
      f"got {joint_names}"
    )
  return {name: joint_names.index(name) for name in required}


def _apply_intraclip_lead_in(
  core_weights: torch.Tensor,
  bin_clip_lo: torch.Tensor,
  bin_clip_hi: torch.Tensor,
  lead_in_bins: int,
  lead_in_weight: float,
) -> torch.Tensor:
  """Extend posture weight backward within the same clip for transition practice."""
  out = core_weights.clone()
  if lead_in_bins <= 0 or lead_in_weight <= 0.0:
    return out
  bin_count = core_weights.numel()
  # Only allow lead-in on bins that sit completely within the same clip.
  pure_bin = bin_clip_lo == bin_clip_hi
  for k in range(1, min(lead_in_bins, bin_count - 1) + 1):
    same_clip = pure_bin[:-k] & (bin_clip_lo[:-k] == bin_clip_lo[k:])
    contrib = torch.where(same_clip, core_weights[k:] * lead_in_weight, 0.0)
    out[:-k] = torch.maximum(out[:-k], contrib)
  return out


def build_high_value_posture_prior(
  motion: MotionLoader,
  bin_count: int,
  *,
  smpl_frames: torch.Tensor | None = None,
  category_weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
  lead_in_bins: int = 3,
  lead_in_weight: float = 0.5,
  thresholds: PostureThresholds | None = None,
  device: str | torch.device | None = None,
) -> PosturePriorResult | None:
  """Build a normalized per-bin prior over high-value posture bins.

  Processes frames in fixed-size chunks so peak temporary memory stays small
  even on 50M-frame datasets like BONES-SEED.

  Returns ``None`` if no bins match any category with positive weight.
  """
  if len(category_weights) != len(POSTURE_CATEGORIES):
    raise ValueError(
      f"category_weights must have length {len(POSTURE_CATEGORIES)} "
      f"(squat, bend, single_leg), got {category_weights}"
    )
  if any(w < 0.0 for w in category_weights):
    raise ValueError(f"category_weights must be non-negative, got {category_weights}")
  if lead_in_bins < 0:
    raise ValueError(f"lead_in_bins must be >= 0, got {lead_in_bins}")
  if not (0.0 <= lead_in_weight <= 1.0):
    raise ValueError(f"lead_in_weight must be in [0, 1], got {lead_in_weight}")

  cfg = thresholds or PostureThresholds()
  frame_count = int(motion.time_step_total)
  if frame_count <= 0 or bin_count <= 0:
    return None

  out_device = torch.device(
    device if device is not None else motion.root_pos_w.device
  )
  jidx = _resolve_joint_indices(list(motion.fk.joint_names))
  idx_lhp = jidx["left_hip_pitch_joint"]
  idx_rhp = jidx["right_hip_pitch_joint"]
  idx_lk = jidx["left_knee_joint"]
  idx_rk = jidx["right_knee_joint"]
  idx_wp = jidx["waist_pitch_joint"]

  use_smpl = smpl_frames is not None and smpl_frames.shape[0] == frame_count
  if smpl_frames is not None and not use_smpl:
    raise ValueError(
      f"smpl_frames has {smpl_frames.shape[0]} rows, expected {frame_count}"
    )

  counts = {
    name: torch.zeros(bin_count, dtype=torch.float32, device=out_device)
    for name in POSTURE_CATEGORIES
  }
  frame_hits = {name: 0 for name in POSTURE_CATEGORIES}
  union_frame_hits = 0

  rad_to_deg = 180.0 / math.pi
  chunk = max(1, int(cfg.chunk_size))

  with torch.no_grad():
    for lo in range(0, frame_count, chunk):
      hi = min(lo + chunk, frame_count)
      z = motion.root_pos_w[lo:hi, 2].to(out_device, dtype=torch.float32)
      quat = motion.root_quat_w[lo:hi].to(out_device, dtype=torch.float32)
      vel = motion.root_lin_vel_w[lo:hi, :2].to(out_device, dtype=torch.float32)
      jp = motion.joint_pos[lo:hi].to(out_device, dtype=torch.float32)

      w, x, y, qz = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
      # Row 2 of world-from-pelvis rotation matrix R(q): projects pelvis-local
      # vectors onto world +Z.
      r20 = 2.0 * (x * qz - w * y)
      r21 = 2.0 * (y * qz + w * x)
      r22 = 1.0 - 2.0 * (x * x + y * y)  # upright = cos(pelvis tilt)

      pelvis_pitch = torch.arcsin((2.0 * (w * y - x * qz)).clamp(-1.0, 1.0))
      torso_pitch_deg = (pelvis_pitch + jp[:, idx_wp]) * rad_to_deg

      lk = jp[:, idx_lk]
      rk = jp[:, idx_rk]
      lhp = jp[:, idx_lhp]
      rhp = jp[:, idx_rhp]
      max_knee = torch.maximum(lk, rk)
      min_hip_pitch = torch.minimum(lhp, rhp)
      speed_xy = torch.hypot(vel[:, 0], vel[:, 1])

      # 1. Squat / crouch / deep lunge.
      m_squat = (
        (z > cfg.squat_min_root_z)
        & (z < cfg.squat_max_root_z)
        & (r22 > cfg.squat_min_upright)
        & (max_knee > cfg.squat_min_max_knee_rad)
        & (min_hip_pitch < cfg.squat_max_min_hip_pitch_rad)
      )

      # 2. Standing / semi-squat forward bend / stoop.
      m_bend = (
        (z > cfg.bend_min_root_z)
        & (torso_pitch_deg > cfg.bend_min_torso_pitch_deg)
        & (torso_pitch_deg < cfg.bend_max_torso_pitch_deg)
        & (r22 > cfg.bend_min_upright)
      )

      # 3. Slow / static single-leg support.
      single_base = (
        (z > cfg.single_leg_min_root_z)
        & (r22 > cfg.single_leg_min_upright)
        & (speed_xy < cfg.single_leg_max_speed_xy)
      )

      if use_smpl:
        assert smpl_frames is not None
        sm = (
          smpl_frames[lo:hi, :72]
          .to(out_device, dtype=torch.float32)
          .view(-1, 24, 3)
        )
        # Ensure knees sit strictly above ankles in world Z (excludes kneeling/fetal).
        l_ka = sm[:, _SMPL_LEFT_KNEE] - sm[:, _SMPL_LEFT_ANKLE]
        r_ka = sm[:, _SMPL_RIGHT_KNEE] - sm[:, _SMPL_RIGHT_ANKLE]
        l_ka_z = r20 * l_ka[:, 0] + r21 * l_ka[:, 1] + r22 * l_ka[:, 2]
        r_ka_z = r20 * r_ka[:, 0] + r21 * r_ka[:, 1] + r22 * r_ka[:, 2]
        m_squat = m_squat & (
          torch.minimum(l_ka_z, r_ka_z) > cfg.squat_min_knee_above_ankle_m
        )

        # World-vertical separation between left and right ankles.
        ank_diff = sm[:, _SMPL_LEFT_ANKLE] - sm[:, _SMPL_RIGHT_ANKLE]
        foot_dz_w = (
          r20 * ank_diff[:, 0] + r21 * ank_diff[:, 1] + r22 * ank_diff[:, 2]
        ).abs()
        m_single = single_base & (foot_dz_w > cfg.single_leg_min_foot_dz_m)
      else:
        m_single = (
          single_base
          & ((lk - rk).abs() > cfg.single_leg_fallback_min_knee_diff_rad)
          & (max_knee > cfg.single_leg_fallback_min_max_knee_rad)
          & ((lhp - rhp).abs() > cfg.single_leg_fallback_min_hip_diff_rad)
        )

      # Exact same frame -> bin mapping as ReturnSampler._bins.
      frames = torch.arange(lo, hi, dtype=torch.long, device=out_device)
      bins = (frames * bin_count // frame_count).clamp_(max=bin_count - 1)

      masks = {"squat": m_squat, "bend": m_bend, "single_leg": m_single}
      for name, mask in masks.items():
        if mask.any():
          matched_bins = bins[mask]
          counts[name].scatter_add_(
            0, matched_bins, torch.ones_like(matched_bins, dtype=torch.float32)
          )
          frame_hits[name] += int(matched_bins.numel())
      union_frame_hits += int((m_squat | m_bend | m_single).sum().item())

    # Clamp min_frames_per_bin to bin width so small test fixtures still work.
    frames_per_bin = max(1, frame_count // bin_count)
    min_hits = max(1, min(int(cfg.min_frames_per_bin), frames_per_bin))

    # Map each bin's start and end frame to its clip index using motion_ends.
    bin_idx = torch.arange(bin_count, dtype=torch.long, device=out_device)
    bin_lo = bin_idx * frame_count // bin_count
    bin_hi = (((bin_idx + 1) * frame_count // bin_count) - 1).clamp(
      min=0, max=frame_count - 1
    )
    bin_hi = torch.maximum(bin_hi, bin_lo)
    motion_ends = motion.motion_ends.to(out_device, dtype=torch.long)
    bin_clip_lo = torch.searchsorted(motion_ends, bin_lo, right=True)
    bin_clip_hi = torch.searchsorted(motion_ends, bin_hi, right=True)

    core_masks: dict[str, torch.Tensor] = {}
    expanded_dists: dict[str, torch.Tensor] = {}
    support_masks: dict[str, torch.Tensor] = {}
    active_weights: dict[str, float] = {}

    for name, cat_weight in zip(POSTURE_CATEGORIES, category_weights, strict=True):
      core_cnt = torch.where(counts[name] >= min_hits, counts[name], 0.0)
      core_mask = core_cnt > 0.0
      core_masks[name] = core_mask
      if cat_weight <= 0.0 or not core_mask.any():
        support_masks[name] = torch.zeros(
          bin_count, dtype=torch.bool, device=out_device
        )
        continue
      # Normalize core bin strength to [0, 1] by typical bin width so lead-in
      # weight stays bounded below sustained core posture bins.
      core_strength = (core_cnt / float(frames_per_bin)).clamp(max=1.0)
      expanded = _apply_intraclip_lead_in(
        core_strength, bin_clip_lo, bin_clip_hi, lead_in_bins, lead_in_weight
      )
      total = expanded.sum()
      if total > 0.0:
        expanded_dists[name] = expanded / total
        support_masks[name] = expanded > 0.0
        active_weights[name] = float(cat_weight)
      else:
        support_masks[name] = torch.zeros(
          bin_count, dtype=torch.bool, device=out_device
        )

    if not active_weights:
      return None

    weight_sum = sum(active_weights.values())
    prior = torch.zeros(bin_count, dtype=torch.float32, device=out_device)
    category_prior_mass: dict[str, float] = {}
    for name in POSTURE_CATEGORIES:
      if name in active_weights:
        share = active_weights[name] / weight_sum
        prior.add_(expanded_dists[name], alpha=share)
        category_prior_mass[name] = share
      else:
        category_prior_mass[name] = 0.0

    prior = prior / prior.sum()

    core_union = (
      core_masks["squat"] | core_masks["bend"] | core_masks["single_leg"]
    )
    support_union = prior > 0.0

    category_frame_fracs = {
      name: frame_hits[name] / frame_count for name in POSTURE_CATEGORIES
    }
    category_frame_fracs["union"] = union_frame_hits / frame_count

    category_core_bin_fracs = {
      name: float(core_masks[name].float().mean().item())
      for name in POSTURE_CATEGORIES
    }
    category_core_bin_fracs["union"] = float(core_union.float().mean().item())

    category_support_bin_fracs = {
      name: float(support_masks[name].float().mean().item())
      for name in POSTURE_CATEGORIES
    }
    category_support_bin_fracs["union"] = float(
      support_union.float().mean().item()
    )

  return PosturePriorResult(
    prior_probs=prior,
    core_union_mask=core_union,
    support_mask=support_union,
    category_frame_fracs=category_frame_fracs,
    category_core_bin_fracs=category_core_bin_fracs,
    category_support_bin_fracs=category_support_bin_fracs,
    category_prior_mass=category_prior_mass,
  )


def format_posture_prior_summary(
  result: PosturePriorResult,
  high_value_share: float,
  lead_in_bins: int,
) -> str:
  """Format a readable startup summary of the posture oversampling prior."""
  bin_count = result.prior_probs.numel()
  uniform = torch.full(
    (bin_count,), 1.0 / bin_count, device=result.prior_probs.device
  )
  init_dist = (1.0 - high_value_share) * uniform + high_value_share * result.prior_probs
  init_core = float(init_dist[result.core_union_mask].sum().item())
  init_support = float(init_dist[result.support_mask].sum().item())

  lines = [
    (
      f"[INFO] High-value posture oversampling enabled: "
      f"high_value_share={high_value_share:.3f}, lead_in_bins={lead_in_bins}, "
      f"initial reset mass: core={init_core * 100:.2f}%, "
      f"core+lead_in={init_support * 100:.2f}%"
    )
  ]
  for name in POSTURE_CATEGORIES:
    ff = result.category_frame_fracs[name] * 100.0
    bf = result.category_core_bin_fracs[name] * 100.0
    pm = result.category_prior_mass[name] * 100.0
    lines.append(
      f"  {name:10s}: frames={ff:5.2f}%, core_bins={bf:5.2f}%, "
      f"prior_share={pm:5.1f}%"
    )
  lines.append(
    f"  {'union':10s}: frames={result.category_frame_fracs['union'] * 100:5.2f}%, "
    f"core_bins={result.category_core_bin_fracs['union'] * 100:5.2f}%, "
    f"with_lead_in={result.category_support_bin_fracs['union'] * 100:5.2f}%"
  )
  return "\n".join(lines)
