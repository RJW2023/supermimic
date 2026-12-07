"""Script to train World Model using SuperMimicRunner."""

from __future__ import annotations

import os
from dataclasses import dataclass

import mjlab.tasks  # noqa: F401
import mujoco_warp as mjwarp
import torch
import torch.distributed as dist
import tyro
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.tasks.registry import list_tasks, load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.distributed import is_primary, shard_size, training_device, world_size
from supermimic.runners.supermimic_runner import SuperMimicRunner, SuperMimicRunnerCfg
from supermimic.scripts.train_utils import (
  create_env,
  download_registry_motions,
)


@dataclass
class TrainConfig:
  env: ManagerBasedRlEnvCfg
  runner: SuperMimicRunnerCfg

  # Experiment & Environment
  num_envs: int = 4096
  device: str | None = None
  registry_name: str | None = "supermimic/wandb-registry-motions/lafan_run1_subject5"
  motion_file: str | None = None

  @staticmethod
  def from_task(task_id: str) -> "TrainConfig":
    env_cfg = load_env_cfg(task_id, play=False)
    return TrainConfig(
      env=env_cfg,
      runner=SuperMimicRunnerCfg(
        actor_obs="proprio",
        history_length=10,
        slot_mix={"motion": 0.5, "velocity": 0.0, "smpl": 0.5},
      ),
    )


def main() -> None:
  # Parse first argument to choose the task.
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(
    TrainConfig,
    args=remaining_args,
    default=TrainConfig.from_task(chosen_task),
    config=mjlab.TYRO_FLAGS,
  )

  with training_device(args.device) as device:
    train(chosen_task, args, device)


def train(chosen_task: str, args: TrainConfig, device: str) -> None:
  if world_size() > 1:
    args.num_envs = shard_size(args.num_envs, "num_envs")
    args.runner.wm.batch_size = shard_size(args.runner.wm.batch_size, "wm.batch_size")
    args.runner.policy.batch_size = shard_size(
      args.runner.policy.batch_size, "policy.batch_size"
    )
    base_seed = args.env.seed
    if base_seed is None or base_seed < 0:
      seed = torch.randint(2**30, (), device=device)
      dist.broadcast(seed, src=0)
      base_seed = int(seed.item())
    args.env.seed = (base_seed + dist.get_rank()) % 2**32
    print(
      f"[INFO] Rank {dist.get_rank()}/{world_size()} on {device}: "
      f"envs={args.num_envs}, wm_batch={args.runner.wm.batch_size}, "
      f"policy_batch={args.runner.policy.batch_size}, seed={args.env.seed}"
    )

  print(f"[INFO] Loading environment: {chosen_task}")

  if args.motion_file:
    # Local motions handed straight to MotionLoader (globs/concatenates).
    if "," in args.motion_file:
      args.env.commands["motion"].motion_file = [
        os.path.expanduser(p.strip()) for p in args.motion_file.split(",")
      ]
    else:
      args.env.commands["motion"].motion_file = os.path.expanduser(args.motion_file)
    args.registry_name = None  # avoid linking a stale registry artifact for lineage
    print(f"[INFO] Using local motion file: {args.motion_file}")
  elif args.runner.slot_mix.get("smpl", 0.0) > 0.0:
    raise ValueError(
      "SMPL training requires --motion-file pointing to a paired dataset"
    )
  else:
    motion_file = (
      download_registry_motions(args.registry_name) if is_primary() else None
    )
    if world_size() > 1:
      paths = [motion_file]
      dist.broadcast_object_list(paths, src=0)
      motion_file = paths[0]
    if motion_file is not None:
      args.env.commands["motion"].motion_file = motion_file

  # Auto-detect representation from task_id if not explicitly set
  if "MaxCoord" in chosen_task and args.runner.representation == "gencoord":
    args.runner.representation = "maxcoord"
    print("[INFO] Auto-detected maxcoord representation from task_id")

  motion_cfg = args.env.commands["motion"]
  motion_cfg.sampling_mode = (
    "external" if args.runner.sampling_mode == "return" else args.runner.sampling_mode
  )
  motion_cfg.cache_external_sampling = args.runner.sampling_mode == "return"

  env = create_env(args.env, args.num_envs, device)
  sim = env.unwrapped.sim
  sim.wp_model.opt.warn_overflow &= ~int(
    mjwarp.OverflowType.BROADPHASE
    | mjwarp.OverflowType.NARROWPHASE
    | mjwarp.OverflowType.ITERATIONS
    | mjwarp.OverflowType.LS_ITERATIONS
  )
  # Warp specializes these warning flags when it captures the simulation graphs.
  sim.create_graph()

  # Init Runner
  runner = SuperMimicRunner(
    env=env,
    cfg=args.runner,
    task_id=chosen_task,
    registry_name=args.registry_name,
    device=device,
  )

  try:
    runner.run()
  finally:
    if world_size() > 1:
      runner.release_update_graphs()


if __name__ == "__main__":
  main()
