"""Benchmark native CCI simulation and world-model forwards with local assets."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from statistics import median

import mujoco_warp as mjwarp
import torch
from eval_wm_horizon import load_local_checkpoint, make_env
from mjlab.utils.torch import configure_torch_backends

from supermimic.runners.supermimic_runner import build_world_model

ENV_COUNTS = (64, 128, 256, 512, 1024, 2048, 4096)


def synchronize(device: str) -> None:
  if torch.device(device).type == "cuda":
    torch.cuda.synchronize(device)


def timings(step, reset, args) -> list[float]:
  durations = []
  for _ in range(args.repeats):
    reset()
    for _ in range(args.warmup):
      step()
    synchronize(args.device)
    start = time.perf_counter()
    for _ in range(args.steps):
      step()
    synchronize(args.device)
    durations.append(time.perf_counter() - start)
  return durations


def describe_failure(error: Exception) -> str:
  detail = " ".join(str(error).split())[:230]
  return f"{type(error).__name__}: {detail}"


@torch.inference_mode()
def benchmark_env_count(args, bundle, runner, context_dim, count: int) -> dict:
  result = dict(
    dataset=args.dataset_tag,
    label=args.label,
    num_envs=count,
    device=args.device,
    hardware=torch.cuda.get_device_name(args.device)
    if torch.device(args.device).type == "cuda"
    else "CPU",
    sim_ctx_dim=context_dim,
    control_dt_s=0.02,
    contact_capacity=args.nconmax,
    solver_iteration_messages=False,
    warmup_steps=args.warmup,
    timed_steps=args.steps,
    repeats=args.repeats,
    native_seconds=None,
    world_model_seconds=None,
    native_steps_per_s=None,
    wm_steps_per_s=None,
    speedup=None,
    native_status="pending",
    wm_status="pending",
    native_error="",
    wm_error="",
  )
  env = None
  try:
    env = make_env(
      args.motion_file, args.device, context_dim, args.seed, count, horizon=False,
      nconmax=args.nconmax,
    )
    # Avoid timing kernel-side printing. Keep contact overflow diagnostics enabled.
    sim = env.unwrapped.sim
    sim.wp_model.opt.warn_overflow &= ~int(mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS)
    sim.create_graph()
    obs, _ = env.reset()
    wm = build_world_model(runner, env, args.device)
    wm.load_bundle(bundle)
    wm.dynamics.eval()
    representation = wm.representation
    full_state = obs["full_state"].clone()
    state = representation.represent(full_state)
    aux = representation.extract_aux_state(full_state)
    context = wm.sim_context.read(env.unwrapped).clone()
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    action = (
      torch.rand((count, wm.num_actions), device=args.device, generator=generator) * 0.2
      - 0.1
    )
    try:
      native = timings(lambda: env.step(action), env.reset, args)
      result.update(
        native_status="ok",
        native_seconds=median(native),
        native_steps_per_s=count * args.steps / median(native),
      )
    except Exception as error:
      result.update(native_status="error", native_error=describe_failure(error))
    try:
      learned_state, learned_aux = state, aux

      def reset_world_model() -> None:
        nonlocal learned_state, learned_aux
        learned_state, learned_aux = state, aux

      def forward() -> None:
        nonlocal learned_state, learned_aux
        learned_aux, learned_state = wm.dynamics(learned_state, action, learned_aux, context)

      forward()
      if not all(torch.isfinite(part).all().item() for part in (learned_aux, learned_state)):
        raise RuntimeError("World-model probe returned nonfinite state")
      learned = timings(forward, reset_world_model, args)
      if not all(torch.isfinite(part).all().item() for part in (learned_aux, learned_state)):
        raise RuntimeError("World-model rollout returned nonfinite state")
      result.update(
        wm_status="ok",
        world_model_seconds=median(learned),
        wm_steps_per_s=count * args.steps / median(learned),
      )
    except Exception as error:
      result.update(wm_status="error", wm_error=describe_failure(error))
  except Exception as error:
    result.update(
      native_status="setup_error",
      wm_status="setup_error",
      native_error=describe_failure(error),
      wm_error=describe_failure(error),
    )
  finally:
    if env is not None:
      env.close()
  if result["native_status"] == result["wm_status"] == "ok":
    result["speedup"] = result["wm_steps_per_s"] / result["native_steps_per_s"]
  return result


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--checkpoint-dir", type=Path, required=True)
  p.add_argument("--motion-file", type=Path, required=True)
  p.add_argument("--dataset-tag", choices=("bones_seed_id", "lafan1_ood", "smoke", "lafan"), required=True)
  p.add_argument("--label", required=True)
  p.add_argument("--device", default="cuda:0")
  p.add_argument("--nconmax", type=int, help="Override the MuJoCo Warp contact allocation")
  p.add_argument("--num-envs", type=int, nargs="+", default=ENV_COUNTS)
  p.add_argument("--warmup", type=int, default=20)
  p.add_argument("--steps", type=int, default=200)
  p.add_argument("--repeats", type=int, default=3)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--output", type=Path, required=True)
  args = p.parse_args()
  if (min(args.warmup, args.steps, args.repeats, *args.num_envs) < 1
      or (args.nconmax is not None and args.nconmax < 1)
      or len(set(args.num_envs)) != len(args.num_envs)):
    p.error(
      "Positive unique environment counts and positive timing settings are required"
    )
  configure_torch_backends()
  if torch.device(args.device).type == "cuda":
    torch.cuda.set_device(args.device)
  bundle, _, runner, context_dim = load_local_checkpoint(args.checkpoint_dir)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  with args.output.open("x", encoding="utf-8", newline="") as stream:
    writer = None
    for count in args.num_envs:
      row = benchmark_env_count(args, bundle, runner, context_dim, count)
      if writer is None:
        writer = csv.DictWriter(stream, fieldnames=tuple(row))
        writer.writeheader()
      writer.writerow(row)
      stream.flush()
      print(
        f"EXP2_THROUGHPUT {args.dataset_tag} {args.label} {count} "
        f"sim={row['native_status']} wm={row['wm_status']} ratio={row['speedup']}",
        flush=True,
      )
      if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()
  print(f"EXP2_THROUGHPUT_COMPLETE {args.dataset_tag} {args.label}", flush=True)


if __name__ == "__main__":
  main()
