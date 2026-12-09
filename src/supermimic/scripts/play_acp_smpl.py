"""Replay an offline ACP checkpoint with the CCI playback settings."""

from __future__ import annotations

import argparse
import math
from contextlib import ExitStack
from dataclasses import fields
from pathlib import Path

import mjlab.tasks  # noqa: F401
import torch
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommandCfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import (
  DEFAULT_DEPLOY_CHECKPOINT,
  check_representation_matches,
  load_play_runner_cfg,
)
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.cci_replay import (
  CCI_VISER_PORT,
  CciNativeViewer,
  CciReplayEnv,
  CciReplayViewer,
  create_cci_viser,
)
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import setup_device
from supermimic.scripts.viewers import (
  ViserMotionCommandCfg,
  create_wm_vis_model,
)
from supermimic.tasks.env_cfgs import configure_g1_hand_model
from supermimic.tasks.smpl import load_smpl_frames, load_smpl_wrist_frames
from supermimic.utils.g1_dex3 import infer_checkpoint_hand_model


def _action_noise_std(value: str) -> float:
  std = float(value)
  if not math.isfinite(std) or std < 0:
    raise argparse.ArgumentTypeError("action noise must be finite and nonnegative")
  return std


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--checkpoint-dir", default=DEFAULT_DEPLOY_CHECKPOINT, type=Path
  )
  parser.add_argument(
    "--motion-file",
    required=True,
    type=Path,
    help="Packed reference directory or G1 motion NPZ",
  )
  parser.add_argument("--encoder", choices=("g1", "smpl"), default="smpl")
  parser.add_argument("--viewer", choices=("viser", "native"), default="viser")
  parser.add_argument("--clip", help="Name of the reference clip to replay first")
  parser.add_argument(
    "--num-steps", type=int, help="Exit after this many simulation steps"
  )
  parser.add_argument(
    "--smpl-training-defaults",
    action="store_true",
    help="Use branch SMPL training defaults when runner_cfg.json is unavailable",
  )
  parser.add_argument("--device", default="cuda:0")
  parser.add_argument("--port", type=int, default=CCI_VISER_PORT)
  parser.add_argument(
    "--action-noise",
    type=_action_noise_std,
    default=0.0,
    help="Gaussian action noise standard deviation in MuJoCo",
  )
  args = parser.parse_args()
  if args.num_steps is not None and args.num_steps <= 0:
    parser.error("--num-steps must be positive")

  task_id = "SuperMimic-GenCoord-G1"
  checkpoint = args.checkpoint_dir.expanduser()
  motion_path = str(args.motion_file.expanduser())
  device = setup_device(args.device)
  bundle = torch.load(
    checkpoint / "world_model.pt", map_location=device, weights_only=True
  )
  actor_state = torch.load(
    checkpoint / "actor.pt", map_location=device, weights_only=True
  )
  config_path = checkpoint / "runner_cfg.json"
  if (
    args.smpl_training_defaults and args.encoder == "smpl" and not config_path.is_file()
  ):
    runner_cfg = TrainConfig.from_task(task_id).runner
    inferred = load_play_runner_cfg(task_id, checkpoint, actor_state, bundle["dynamics"])
    runner_cfg.slot_mix = inferred.slot_mix
    runner_cfg.smpl_include_wrist = inferred.smpl_include_wrist
    print("[INFO] Using the branch SMPL training defaults", flush=True)
  else:
    runner_cfg = load_play_runner_cfg(
      task_id, checkpoint, actor_state, bundle["dynamics"]
    )
    if not config_path.is_file():
      print("[INFO] Inferred the runner layout from the checkpoint", flush=True)
  check_representation_matches(task_id, runner_cfg.representation)

  print(f"Replay action noise standard deviation: {args.action_noise:g}", flush=True)
  env_cfg = load_env_cfg(task_id, play=True)
  hand_model = infer_checkpoint_hand_model(bundle)
  configure_g1_hand_model(env_cfg, hand_model)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = False
  motion_cfg = env_cfg.commands["motion"]
  assert isinstance(motion_cfg, MotionCommandCfg)
  motion_cfg.motion_file = motion_path
  env_cfg.commands["motion"] = ViserMotionCommandCfg(
    **{
      field.name: getattr(motion_cfg, field.name)
      for field in fields(motion_cfg)
      if field.init
    }
  )

  with ExitStack() as stack:
    env = CciReplayEnv(env_cfg, device, args.action_noise)
    stack.callback(env.close)
    command = env.unwrapped.command_manager.get_term("motion")
    motion = command.motion
    clip_index = 0
    if args.clip is not None:
      if args.clip not in motion.motion_names:
        parser.error(f"Unknown clip {args.clip!r} in {motion_path}")
      clip_index = motion.motion_names.index(args.clip)
      command.select_clip(clip_index)
    wm = build_world_model(runner_cfg, env, device)
    wm.load_bundle(bundle)
    wm.dynamics.eval()

    task_name = "motion" if args.encoder == "g1" else "smpl"
    frames = (
      load_smpl_frames(motion_path, motion, device) if task_name == "smpl" else None
    )
    wrist_frames = (
      load_smpl_wrist_frames(motion_path, motion, device)
      if frames is not None and runner_cfg.smpl_include_wrist
      else None
    )
    actor = build_actor(
      runner_cfg,
      wm,
      device,
      frames,
      smpl_wrist_frames=wrist_frames,
      training=False,
    )
    actor.load_state_dict(actor_state)
    actor.eval()
    task = next((spec for spec in actor.task_specs if spec.name == task_name), None)
    if task is None:
      parser.error(f"Checkpoint has no {args.encoder} encoder: {checkpoint}")

    print(f"Loaded ACP actor and world model from {checkpoint}", flush=True)
    label = args.encoder.upper()
    print(f"{label} replay library: {len(motion.motion_names)} clips", flush=True)
    viewer_args = dict(
      env=env,
      actor=actor,
      dynamics=wm.dynamics,
      representation=wm.representation,
      wm_vis_model=create_wm_vis_model(env.unwrapped.sim.mj_model),
      sim_context=wm.sim_context,
      task_specs=[task],
      initial_task=task_name,
    )
    if args.viewer == "native":
      viewer = CciNativeViewer(**viewer_args)
    else:
      server = create_cci_viser(port=args.port, label=f"SuperMimic {label}")
      stack.callback(server.stop)
      viewer = CciReplayViewer(
        **viewer_args,
        motion_names=motion.motion_names,
        initial_clip=clip_index,
        viser_server=server,
      )
    viewer.run(num_steps=args.num_steps)


if __name__ == "__main__":
  main()
