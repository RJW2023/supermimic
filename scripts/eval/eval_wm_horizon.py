"""Compare open-loop learned dynamics against corresponding native MuJoCo states."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass, fields
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np
import supermimic.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg
from mjlab.utils.lab_api.math import yaw_quat
from mjlab.utils.torch import configure_torch_backends
from supermimic.representations import extract_actor_goal, goal_window_indices
from supermimic.runners.run_config import (
  check_representation_matches,
  load_play_runner_cfg,
)
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.cci_replay import CciReplayEnv
from supermimic.scripts.viewers import ViserMotionCommandCfg, _ViserMotionCommand
from supermimic.tasks.smpl import build_smpl_goal, load_smpl_frames
from supermimic.tasks.task_spec import build_actor_obs_td

TASK_ID = "SuperMimic-GenCoord-G1"


class HorizonMotionCommand(_ViserMotionCommand):
  def select_frame(self, frame: int) -> None:
    if not 0 <= frame < self.motion.time_step_total:
      raise ValueError(f"Reference frame {frame} is out of range")
    self._clip_start = frame


@dataclass(kw_only=True)
class HorizonMotionCommandCfg(ViserMotionCommandCfg):
  def build(self, env):
    return HorizonMotionCommand(self, env)


def load_local_checkpoint(checkpoint: Path):
  bundle = torch.load(
    checkpoint / "world_model.pt", map_location="cpu", weights_only=True
  )
  actor_state = torch.load(
    checkpoint / "actor.pt", map_location="cpu", weights_only=True
  )
  runner = load_play_runner_cfg(
    TASK_ID, checkpoint.resolve(), actor_state, bundle["dynamics"]
  )
  check_representation_matches(TASK_ID, runner.representation)
  context_dim = bundle["sim_context"]["mean"].numel()
  if context_dim not in (33, 36):
    raise ValueError(f"Unsupported SimContext dimension {context_dim}")
  return bundle, actor_state, runner, context_dim


def make_env(
  motion_file: Path,
  device: str,
  context_dim: int,
  seed: int,
  num_envs: int,
  *,
  horizon: bool,
  nconmax: int | None = None,
):
  cfg = load_env_cfg(TASK_ID, play=True)
  cfg.seed = seed
  cfg.scene.num_envs = num_envs
  cfg.auto_reset = not horizon
  cfg.observations["actor"].enable_corruption = False
  if nconmax is not None:
    cfg.sim.nconmax = nconmax
  if context_dim == 33:
    cfg.events.pop("body_mass", None)
  motion_cfg = cfg.commands["motion"]
  motion_cfg.motion_file = str(motion_file.resolve())
  if horizon:
    cfg.commands["motion"] = HorizonMotionCommandCfg(
      **{
        field.name: getattr(motion_cfg, field.name)
        for field in fields(motion_cfg)
        if field.init
      },
    )
  env = CciReplayEnv(cfg, device, action_noise=0.0)
  if not (
    math.isclose(env.unwrapped.physics_dt, 0.005)
    and math.isclose(env.unwrapped.step_dt, 0.02)
  ):
    env.close()
    raise ValueError("Expected the CCI 5 ms physics and 50 Hz control protocol")
  return env


def sample_starts(ends: np.ndarray, horizon: int, count: int, seed: int):
  starts = np.r_[0, ends[:-1]]
  eligible = np.maximum(ends - starts - horizon, 0)
  cumulative = np.cumsum(eligible)
  if count > cumulative[-1]:
    raise ValueError(
      f"Only {cumulative[-1]} reference starts admit {horizon} transitions"
    )
  draws = np.random.default_rng(seed).choice(int(cumulative[-1]), count, replace=False)
  clips = np.searchsorted(cumulative, draws, side="right")
  offsets = draws - np.r_[0, cumulative[:-1]][clips]
  return list(
    zip(
      clips.tolist(), offsets.tolist(), (starts[clips] + offsets).tolist(), strict=True
    )
  )


def population_starts(args, motion):
  packed_ends = motion.motion_ends.cpu().numpy()
  if args.sample_from is None:
    return sample_starts(packed_ends, args.horizon, args.count, args.seed), None

  names_path = args.sample_from / "motion_names.json"
  ends_path = args.sample_from / "motion_ends.npy"
  names = json.loads(names_path.read_bytes())
  ends = np.load(ends_path, allow_pickle=False)
  if len(ends) != len(set(names)) or np.any(np.diff(ends, prepend=0) < 1):
    raise ValueError("Invalid full sampling population index")
  draws = sample_starts(ends, args.horizon, args.count, args.seed)
  packed_indices = {name: index for index, name in enumerate(motion.motion_names)}
  packed_starts = np.r_[0, packed_ends[:-1]]
  full_lengths = np.diff(ends, prepend=0)
  local_lengths = packed_ends - packed_starts
  mapped = []
  for clip, offset, _ in draws:
    local_clip = packed_indices.get(names[clip])
    if local_clip is None or full_lengths[clip] != local_lengths[local_clip]:
      raise ValueError(f"Sampled clip missing or changed in the replay pack: {names[clip]}")
    mapped.append((local_clip, offset, int(packed_starts[local_clip]) + offset))
  return mapped, {
    "clips": len(names),
    "frames": int(ends[-1]),
    "names_sha256": sha256(names_path.read_bytes()).hexdigest(),
    "index_sha256": sha256(ends_path.read_bytes()).hexdigest(),
    "source_frames_in_draw_order": [frame for _, _, frame in draws],
  }


def squared_errors(world_state, native_state, num_joints):
  pos2 = (world_state[:, :3] - native_state[:, :3]).square().sum(dim=-1)
  quat_cos = torch.nn.functional.cosine_similarity(
    world_state[:, 3:7], native_state[:, 3:7], dim=-1
  )
  orientation2 = (2 * torch.acos(quat_cos.abs().clamp(max=1))).square()
  joint_pos2 = (
    (world_state[:, 7 : 7 + num_joints] - native_state[:, 7 : 7 + num_joints])
    .square()
    .mean(dim=-1)
  )
  joint_vel2 = (
    (world_state[:, -num_joints:] - native_state[:, -num_joints:]).square().mean(dim=-1)
  )
  return torch.stack((pos2, orientation2, joint_pos2, joint_vel2), dim=-1)


@torch.no_grad()
def collect_native(args, env, wm, actor, command, smpl, starts):
  device = env.device
  initial_states, native_states, actions, contexts, terminations, sample_info = (
    [],
    [],
    [],
    [],
    [],
    [],
  )
  for sample_id, (clip_index, offset, frame) in enumerate(starts, 1):
    command.select_frame(frame)
    obs, _ = env.reset()
    actual_frame = int(command.time_steps.item())
    if actual_frame != frame:
      raise RuntimeError(f"Expected reset to frame {frame}, got {actual_frame}")
    initial_states.append(obs["full_state"].detach().clone())
    sim_context = wm.sim_context.read(env.unwrapped).detach().clone()
    contexts.append(sim_context)
    history = None
    trajectory, commands, marks = [], [], []
    first_termination = None
    for step in range(1, args.horizon + 1):
      state = obs["full_state"]
      if args.encoder == "motion":
        goal = extract_actor_goal(obs["goal"])
      else:
        quat = wm.representation.extract_aux_state(state)[:, 3:7]
        if args.smpl_ori_mode == "yaw":
          quat = yaw_quat(quat)
        indices = goal_window_indices(command.motion, command.time_steps, stride=1)
        goal = build_smpl_goal(smpl[indices].float(), quat)
      sensor = wm.representation.compute_actor_sensor(
        wm.representation.represent(state),
        sim_context,
        sim_actor_obs=obs["actor"],
      ).unsqueeze(1)
      if history is None:
        history = sensor.repeat(1, actor.history_length, 1)
      else:
        history = torch.cat((history[:, 1:], sensor), dim=1)
      action = actor(build_actor_obs_td({args.encoder: goal}, history)).detach().clone()
      if not torch.isfinite(action).all().item():
        break
      obs, _, done, _ = env.step(action)
      if int(command.time_steps.item()) != frame + step:
        raise RuntimeError(
          f"Reference time drifted in sample {sample_id} at step {step}"
        )
      state = obs["full_state"].detach().clone()
      if not torch.isfinite(state).all().item():
        break
      commands.append(action)
      trajectory.append(state)
      terminal = bool(done.item())
      marks.append(terminal)
      if terminal:
        first_termination = step
        break
    count = len(trajectory)
    native = torch.full(
      (args.horizon, wm.representation.full_state_dim), float("nan"), device=device
    )
    sequence = torch.zeros((args.horizon, wm.num_actions), device=device)
    if count:
      native[:count] = torch.cat(trajectory)
      sequence[:count] = torch.cat(commands)
    native_states.append(native)
    actions.append(sequence)
    terminations.append([*marks, *([False] * (args.horizon - count))])
    sample_info.append(
      dict(
        sample=sample_id,
        clip=command.motion.motion_names[clip_index],
        clip_start_frame=offset,
        absolute_frame=frame,
        valid_native_steps=count,
        native_first_termination=first_termination,
        action_sha256=sha256(sequence[:count].cpu().numpy().tobytes()).hexdigest(),
      )
    )
    if sample_id % 32 == 0 or sample_id == len(starts):
      print(
        f"EXP2_NATIVE {args.dataset_tag} {args.label} {sample_id}/{len(starts)}",
        flush=True,
      )
  return (
    torch.cat(initial_states),
    torch.stack(native_states),
    torch.stack(actions),
    torch.cat(contexts),
    torch.tensor(terminations, device=device),
    sample_info,
  )


@torch.no_grad()
def evaluate(args) -> None:
  configure_torch_backends()
  if torch.device(args.device).type == "cuda":
    torch.cuda.set_device(args.device)
  bundle, actor_state, runner, context_dim = load_local_checkpoint(args.checkpoint_dir)
  env = make_env(args.motion_file, args.device, context_dim, args.seed, 1, horizon=True,
                 nconmax=args.nconmax)
  try:
    contact_capacity = {"nconmax": env.unwrapped.cfg.sim.nconmax,
                        "naconmax": env.unwrapped.sim.wp_data.naconmax}
    command = env.unwrapped.command_manager.get_term("motion")
    assert isinstance(command, HorizonMotionCommand)
    wm = build_world_model(runner, env, args.device)
    wm.load_bundle(bundle)
    wm.dynamics.eval()
    smpl = (
      load_smpl_frames(str(args.motion_file.resolve()), command.motion, args.device)
      if args.encoder == "smpl"
      else None
    )
    actor = build_actor(runner, wm, args.device, smpl, training=False)
    actor.load_state_dict(actor_state)
    actor.eval()
    actor.set_slot_mix({args.encoder: 1.0})
    starts, population = population_starts(args, command.motion)
    initial, native, actions, context, terminated, samples = collect_native(
      args, env, wm, actor, command, smpl, starts
    )
    rep = wm.representation
    aux, predicted_state = rep.extract_aux_state(initial), rep.represent(initial)
    if not torch.allclose(
      rep.reconstruct_full_state(aux, predicted_state), initial, atol=1e-5, rtol=1e-5
    ):
      raise RuntimeError(
        "World model and native simulation do not share the same initial state"
      )
    rows = []
    for offset in range(args.horizon):
      aux, predicted_state = wm.dynamics(
        predicted_state, actions[:, offset], aux, context
      )
      truth = native[:, offset]
      estimate = rep.reconstruct_full_state(aux, predicted_state)
      valid = torch.isfinite(truth).all(dim=-1) & torch.isfinite(estimate).all(dim=-1)
      error = squared_errors(estimate[valid], truth[valid], rep.num_joints)
      values = (
        error.mean(dim=0).sqrt().cpu().tolist() if valid.any().item() else [None] * 4
      )
      rows.append(
        dict(
          dataset=args.dataset_tag,
          label=args.label,
          horizon=offset + 1,
          horizon_s=(offset + 1) * 0.02,
          requested_samples=len(starts),
          measured_samples=int(valid.sum().item()),
          native_terminated_samples=int((valid & terminated[:, offset]).sum().item()),
          sim_ctx_dim=context_dim,
          root_pos_rmse_m=values[0],
          root_ori_err_rad=values[1],
          joint_pos_rmse_rad=values[2],
          joint_vel_rmse_rads=values[3],
        )
      )
  finally:
    env.close()
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("x", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
  checkpoint_files = {}
  for name in ("actor.pt", "world_model.pt"):
    with (args.checkpoint_dir / name).open("rb") as stream:
      checkpoint_files[name] = file_digest(stream, "sha256").hexdigest()
  meta = dict(
    seed=args.seed,
    encoder=args.encoder,
    smpl_ori_mode=args.smpl_ori_mode,
    checkpoint=str(args.checkpoint_dir.resolve()),
    checkpoint_files=checkpoint_files,
    motion=str(args.motion_file.resolve()),
    device=args.device,
    contact_capacity=contact_capacity,
    sample_selection="uniform among source frames with full horizon",
    actions="closed-loop native policy recorded once, replayed open-loop in the world model",
    policy_history="first observation repeated at reset, then updated each step",
    native_termination="terminal observation scored; later steps excluded from the denominator",
    root_position_error="RMS of Euclidean root position distance",
    samples=samples,
  )
  if population is not None:
    for sample, frame in zip(samples, population.pop("source_frames_in_draw_order"), strict=True):
      sample["source_absolute_frame"] = frame
    meta["sampling_population"] = population
  args.output.with_suffix(".samples.json").write_text(
    json.dumps(meta, indent=2) + "\n", encoding="utf-8"
  )
  print(
    f"EXP2_HORIZON_COMPLETE {args.dataset_tag} {args.label} {len(rows)} horizons",
    flush=True,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint-dir", type=Path, required=True)
  parser.add_argument("--motion-file", type=Path, required=True)
  parser.add_argument("--sample-from", type=Path, help="Index of the full library from which the replay clips come")
  parser.add_argument("--dataset-tag", choices=("bones_seed_id", "lafan1_ood", "smoke", "lafan"), required=True)
  parser.add_argument("--label", required=True)
  parser.add_argument("--encoder", choices=("motion", "smpl"), required=True)
  parser.add_argument("--smpl-ori-mode", choices=("yaw", "3d"))
  parser.add_argument("--count", type=int, default=256)
  parser.add_argument("--horizon", type=int, default=32)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--nconmax", type=int, help="Override the MuJoCo Warp contact allocation")
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if (
    args.count < 1
    or not 1 <= args.horizon <= 32
    or (args.nconmax is not None and args.nconmax < 1)
    or (args.encoder == "smpl") != (args.smpl_ori_mode is not None)
  ):
    parser.error(
      "Positive samples, horizons 1–32, and SMPL orientation only for the SMPL encoder are required"
    )
  evaluate(args)


if __name__ == "__main__":
  main()
