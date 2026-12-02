"""Score offline policies against their paired G1 reference in native MuJoCo."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import quat_apply_inverse, yaw_quat
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401 - registers the GenCoord task
from supermimic.representations import extract_actor_goal, goal_window_indices
from supermimic.runners.run_config import (
  check_representation_matches,
  load_play_runner_cfg,
)
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.cci_replay import CciReplayEnv
from supermimic.scripts.viewers import ViserMotionCommandCfg
from supermimic.tasks.smpl import build_smpl_goal, load_smpl_frames
from supermimic.tasks.task_spec import build_actor_obs_td

TASK_ID = "SuperMimic-GenCoord-G1"
METRICS = (
  "global_mpbpe_mm",
  "local_mpbpe_mm",
  "body_ori_err_rad",
  "mpjae_rad",
  "mean_tracking_reward",
)
FIELDS = (
  "label", "encoder", "dataset", "smpl_ori_mode", "clip", "category",
  "completion", "status", "survived_steps", "total_steps", "scored_steps",
  "norm_length", *METRICS,
)


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-dir", type=Path, required=True)
  parser.add_argument("--motion-file", type=Path, required=True)
  parser.add_argument("--encoder", choices=("motion", "smpl"), required=True)
  parser.add_argument("--smpl-ori-mode", choices=("yaw", "3d"))
  parser.add_argument("--label", required=True)
  parser.add_argument("--dataset-tag", choices=("smoke", "lafan"), required=True)
  parser.add_argument("--output-dir", type=Path, required=True)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--clip", action="append")
  parser.add_argument("--probe-clip", help="Also run a separate probe of up to 200 steps")
  parser.add_argument("--record-poses", action="store_true", help="Save simulated robot poses for explicitly selected clips")
  args = parser.parse_args()
  if (args.encoder == "smpl") != (args.smpl_ori_mode is not None):
    parser.error("--smpl-ori-mode is required for SMPL and only applies to SMPL")
  if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*", args.label):
    parser.error("--label must contain only letters, digits and hyphens")
  if args.record_poses and not args.clip:
    parser.error("--record-poses requires explicit --clip selections")
  return args


def errors_for_step(command, reward: torch.Tensor) -> torch.Tensor:
  ref_pos, sim_pos = command.body_pos_w, command.robot_body_pos_w
  ref_quat, sim_quat = command.body_quat_w, command.robot_body_quat_w
  pelvis = command.motion_anchor_body_index

  def pelvis_frame(pos: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    anchor_pos = pos[:, pelvis : pelvis + 1]
    anchor_quat = quat[:, pelvis : pelvis + 1].expand_as(quat)
    return quat_apply_inverse(anchor_quat, pos - anchor_pos)

  global_mm = torch.linalg.vector_norm(sim_pos - ref_pos, dim=-1).mean() * 1000.0
  delta_local = pelvis_frame(sim_pos, sim_quat) - pelvis_frame(ref_pos, ref_quat)
  local_mm = torch.linalg.vector_norm(delta_local, dim=-1).mean() * 1000.0
  quat_cosine = torch.sum(sim_quat * ref_quat, dim=-1).abs().clamp(max=1.0)
  body_angle = (2.0 * torch.acos(quat_cosine)).mean()
  joint_error = (command.robot_joint_pos - command.joint_pos).abs().mean()
  return torch.stack((global_mm, local_mm, body_angle, joint_error, reward.mean()))


@torch.no_grad()
def evaluate_clip(args, env, command, wm, actor, smpl_frames, names, ends, clip, limit=None, poses=None):
  index = names.index(clip)
  start = ends[index - 1] if index else 0
  # An N-frame reference contains N-1 transitions. The initial pose is exact
  # by construction and must not contribute a zero-error sample.
  total_steps = ends[index] - start - 1
  if total_steps < 1:
    raise ValueError(f"Clip must contain at least two frames: {clip}")
  step_limit = total_steps if limit is None else min(total_steps, limit)
  command.select_clip(index)
  obs, _ = env.reset()
  if int(command.time_steps.item()) != start:
    raise RuntimeError(f"Reset did not start at the first frame of {clip}")
  sim_context = wm.sim_context.read(env.unwrapped)
  history = None
  survived_steps = scored_steps = 0
  metric_sum = torch.zeros(len(METRICS), device=env.device, dtype=torch.float64)
  status = "step_limit" if step_limit < total_steps else "complete"
  if poses is not None:
    poses.append(obs["full_state"][0, :7 + wm.num_actions].cpu().numpy().copy())

  for next_frame in range(start + 1, start + step_limit + 1):
    state = obs["full_state"]
    if args.encoder == "motion":
      goal = extract_actor_goal(obs["goal"])
    else:
      root = wm.representation.extract_aux_state(state)[:, 3:7]
      if args.smpl_ori_mode == "yaw":
        root = yaw_quat(root)
      indices = goal_window_indices(command.motion, command.time_steps, stride=1)
      goal = build_smpl_goal(smpl_frames[indices].float(), root)

    sensor = wm.representation.compute_actor_sensor(
      wm.representation.represent(state), sim_context, sim_actor_obs=obs["actor"],
    ).unsqueeze(1)
    if history is None:
      history = sensor.repeat(1, actor.history_length, 1)
    else:
      history = torch.cat((history[:, 1:], sensor), dim=1)
    action = actor(build_actor_obs_td({args.encoder: goal}, history))
    if not torch.isfinite(action).all().item():
      status = "nonfinite_action"
      break

    obs, reward, done, _ = env.step(action)
    if int(command.time_steps.item()) != next_frame:
      raise RuntimeError(f"Reference time drifted in {clip} at frame {next_frame}")
    step_metrics = errors_for_step(command, reward)
    if not torch.isfinite(step_metrics).all().item():
      status = "nonfinite_state_or_reward"
      break
    if poses is not None:
      poses.append(obs["full_state"][0, :7 + wm.num_actions].cpu().numpy().copy())
    metric_sum += step_metrics
    scored_steps += 1
    if done.item():
      status = "native_termination"
      break
    survived_steps += 1

  averages = (metric_sum / scored_steps).tolist() if scored_steps else [None] * len(METRICS)
  # Group clip takes by the source name before take and performer identifiers.
  suffix = r"\d+_subject[1-5]$" if args.dataset_tag == "lafan" else r"_\d{3}__A\d+(?:_M)?$"
  category = re.sub(suffix, "", clip)
  return {
    "label": args.label,
    "encoder": args.encoder,
    "dataset": args.dataset_tag,
    "smpl_ori_mode": args.smpl_ori_mode,
    "clip": clip,
    "category": category,
    "completion": int(status == "complete"),
    "status": status,
    "survived_steps": survived_steps,
    "total_steps": total_steps,
    "scored_steps": scored_steps,
    "norm_length": survived_steps / total_steps,
    **dict(zip(METRICS, averages, strict=True)),
  }


def main() -> None:
  args = parse_args()
  configure_torch_backends()
  device = args.device
  if device.startswith("cuda"):
    torch.cuda.set_device(device)
  print(f"EVAL_START {args.label} device={device}", flush=True)
  checkpoint = args.checkpoint_dir.resolve()
  bundle = torch.load(checkpoint / "world_model.pt", map_location="cpu", weights_only=True)
  actor_state = torch.load(checkpoint / "actor.pt", map_location="cpu", weights_only=True)
  runner_cfg = load_play_runner_cfg(TASK_ID, checkpoint, actor_state, bundle["dynamics"])
  check_representation_matches(TASK_ID, runner_cfg.representation)
  context_dim = bundle["sim_context"]["mean"].numel()
  if context_dim not in (33, 36):
    raise ValueError(f"Unsupported checkpoint SimContext dimension: {context_dim}")

  cfg = load_env_cfg(TASK_ID, play=True)
  cfg.seed = args.seed
  cfg.scene.num_envs = 1
  cfg.auto_reset = False
  cfg.observations["actor"].enable_corruption = False
  if context_dim == 33:
    cfg.events.pop("body_mass", None)
  motion_path = str(args.motion_file.resolve())
  motion_cfg = cfg.commands["motion"]
  motion_cfg.motion_file = motion_path
  cfg.commands["motion"] = ViserMotionCommandCfg(
    **{field.name: getattr(motion_cfg, field.name) for field in fields(motion_cfg) if field.init}
  )

  env = CciReplayEnv(cfg, device, action_noise=0.0)
  try:
    if not math.isclose(env.unwrapped.physics_dt, 0.005) or not math.isclose(
      env.unwrapped.step_dt, 0.02,
    ):
      raise ValueError("Expected 5 ms physics and 50 Hz policy control")
    command = env.unwrapped.command_manager.get_term("motion")
    wm = build_world_model(runner_cfg, env, device)
    wm.load_bundle(bundle)
    motion = command.motion
    smpl_frames = (
      load_smpl_frames(motion_path, motion, device) if args.encoder == "smpl" else None
    )
    actor = build_actor(runner_cfg, wm, device, smpl_frames, training=False)
    actor.load_state_dict(actor_state)
    actor.eval()
    actor.set_slot_mix({args.encoder: 1.0})
    names = motion.motion_names
    ends = motion.motion_ends.tolist()
    clips = args.clip or names
    if len(set(clips)) != len(clips) or set(clips) - set(names):
      raise ValueError("--clip must specify unique clips present in the data")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
      "label": args.label,
      "encoder": args.encoder,
      "checkpoint": str(checkpoint),
      "motion_file": motion_path,
      "dataset": args.dataset_tag,
      "device": torch.cuda.get_device_name(device) if device.startswith("cuda") else device,
      "seed": args.seed,
      "sim_ctx_dim": context_dim,
      "smpl_ori_mode": args.smpl_ori_mode,
      "physics_dt_s": env.unwrapped.physics_dt,
      "control_dt_s": env.unwrapped.step_dt,
      "history_length": actor.history_length,
      "reference_window": "offline_forward_window_clamped_to_clip",
      "reward": "native per-control-step reward, scaled by dt",
      "position_metrics": "world positions and positions in each pose's pelvis frame",
      "requested_clips": len(clips),
    }
    (args.output_dir / f"{args.label}.json").write_text(
      json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    if args.probe_clip:
      probe = evaluate_clip(args, env, command, wm, actor, smpl_frames, names, ends,
                            args.probe_clip, limit=200)
      (args.output_dir / f"{args.label}.probe.json").write_text(
        json.dumps(probe, indent=2, allow_nan=False) + "\n", encoding="utf-8",
      )
      print("EVAL_PROBE " + json.dumps(probe, allow_nan=False), flush=True)

    partial = args.output_dir / f"{args.label}.csv.partial"
    with partial.open("x", encoding="utf-8", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=FIELDS)
      writer.writeheader()
      for count, clip in enumerate(clips, 1):
        poses = [] if args.record_poses else None
        row = evaluate_clip(args, env, command, wm, actor, smpl_frames, names, ends, clip, poses=poses)
        if poses is not None:
          pose_dir = args.output_dir / args.label
          pose_dir.mkdir(exist_ok=True)
          joints = env.unwrapped.scene["robot"].joint_names
          np.savez_compressed(pose_dir / f"{clip}.npz", poses=np.asarray(poses),
                             joint_names=np.asarray(joints), source_fps=50, label=args.label,
                             dataset=args.dataset_tag, clip=clip, total_steps=row["total_steps"],
                             survived_steps=row["survived_steps"], status=row["status"])
        writer.writerow(row)
        stream.flush()
        print(f"EVAL_CLIP {args.label} {count}/{len(clips)} {clip} {row['status']} "
              f"{row['survived_steps']}/{row['total_steps']}", flush=True)
    partial.rename(args.output_dir / f"{args.label}.csv")
    print(f"EVAL_END {args.label} clips={len(clips)}", flush=True)
  finally:
    env.close()


if __name__ == "__main__":
  main()
