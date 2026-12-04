"""Evaluate imitate_sonic (joint G1 + SMPL) and public GEAR-SONIC policies under the Fig 3(a) protocol."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, fields
from pathlib import Path

import mjlab.tasks  # noqa: F401
import numpy as np
import supermimic.tasks  # noqa: F401
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import TerminationTermCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.train import TrainConfig
from supermimic.scripts.train_utils import setup_device
from supermimic.tasks.smpl import load_smpl_frames
from supermimic.tasks.task_spec import build_actor_obs_td

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

TASK_ID = "SuperMimic-GenCoord-G1"
DEFAULT_SONIC_CONTROL = _SCRIPT_DIR / "sonic_control.json"
POLICY_CHOICES = (
    "imitate-sonic-g1",
    "imitate-sonic-smpl",
    "sonic-g1",
    "sonic-smpl",
)


class FullClipPlayback(MotionCommand):
    """Share the replay reset with one scheduled reference clip per simulator slot."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.starts = torch.cat((self.motion.motion_ends.new_zeros(1), self.motion.motion_ends[:-1]))
        self.clip_ids = torch.full_like(self.time_steps, -1)
        self.last_frames = torch.zeros_like(self.time_steps)
        self.just_reset = torch.ones_like(self.time_steps, dtype=torch.bool)
        self.queue = self.time_steps.new_empty(0)
        self.cursor = 0
        self.metrics.clear()

    def schedule(self, clip_ids: np.ndarray) -> None:
        self.queue = torch.as_tensor(clip_ids, device=self.device, dtype=torch.long)
        self.cursor = 0

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        assigned = min(len(env_ids), self.queue.numel() - self.cursor)
        self.clip_ids[env_ids] = -1
        self.clip_ids[env_ids[:assigned]] = self.queue[self.cursor : self.cursor + assigned]
        self.cursor += assigned
        ids = self.clip_ids[env_ids].clamp_min(0)
        frames = self.starts[ids]
        self.last_frames[env_ids] = self.motion.motion_ends[ids] - 1
        self.just_reset[env_ids] = True
        self.set_time_steps(env_ids, frames)
        # Same state write as MotionCommand.reset_to_frame, with distinct first
        # frames in a vectorized reset. No reference-state perturbations.
        self._write_reference_state_to_sim(
            env_ids,
            self.motion.root_pos_w[frames] + self._env.scene.env_origins[env_ids],
            self.motion.root_quat_w[frames],
            self.motion.root_lin_vel_w[frames],
            self.motion.root_ang_vel_w[frames],
            self.joint_pos[env_ids],
            self.joint_vel[env_ids],
        )

    def _update_command(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        times = self.time_steps[ids] + (~self.just_reset[ids]).long()
        self.set_time_steps(ids, torch.minimum(times, self.last_frames[ids]))
        self.just_reset[ids] = False
        self.update_relative_body_poses()

    def _update_metrics(self):
        # Sampling diagnostics are unused in eval. Training rewards and
        # termination still read the original MotionCommand tracking targets.
        pass


@dataclass(kw_only=True)
class FullClipPlaybackCfg(MotionCommandCfg):
    def build(self, env):
        return FullClipPlayback(self, env)


def reference_complete(env: ManagerBasedRlEnv) -> torch.Tensor:
    command = env.command_manager.get_term("motion")
    return (command.clip_ids >= 0) & (command.time_steps == command.last_frames)


def make_env(args, device):
    cfg = load_env_cfg(TASK_ID, play=True)
    cfg.seed = 0
    if args.nconmax is not None:
        cfg.sim.nconmax = args.nconmax
    if args.njmax is not None:
        cfg.sim.njmax = args.njmax
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 0.0
    cfg.scene.sensors = ()
    cfg.events = {"foot_friction": cfg.events["foot_friction"]}
    cfg.events["foot_friction"].params["ranges"] = (1.0, 1.0)
    cfg.observations.pop("critic", None)
    for group in cfg.observations.values():
        group.enable_corruption = False
    if args.policy.startswith("sonic-"):
        from sonic_policy import configure_control

        configure_control(cfg, args.sonic_control)
        # SONIC only consumes robot sensors and its own goal preprocessing.
        cfg.observations.pop("goal")
        cfg.observations.pop("full_state")
    motion = cfg.commands["motion"]
    motion.motion_file = str(args.dataset)
    cfg.commands["motion"] = FullClipPlaybackCfg(
        **{field.name: getattr(motion, field.name) for field in fields(motion) if field.init}
    )
    # Equivalent to the training clip-end test for the explicitly assigned
    # clip, without searching every reference clip on every simulation step.
    cfg.terminations["motion_end"] = TerminationTermCfg(
        func=reference_complete,
        time_out=True,
    )
    return ManagerBasedRlEnv(cfg=cfg, device=device)


class ImitateSonicPolicy:
    """Evaluate a joint imitate_sonic checkpoint (motion + smpl encoders) under Fig 3(a)."""

    def __init__(self, args, env, command, device):
        cfg = TrainConfig.from_task(TASK_ID).runner
        if (cfg.actor_obs, cfg.history_length) != ("proprio", 10):
            raise ValueError("Expected 10-frame proprioceptive actor configuration")
        state_dict = torch.load(args.checkpoint / "actor.pt", map_location=device, weights_only=True)
        has_motion = any(k.startswith("encoders.motion.") for k in state_dict)
        has_smpl = any(k.startswith("encoders.smpl.") for k in state_dict)
        if not (has_motion and has_smpl):
            raise ValueError(
                f"{args.checkpoint / 'actor.pt'} must be a joint imitate_sonic checkpoint "
                "containing both 'motion' and 'smpl' encoders"
            )
        cfg.slot_mix = {"motion": 0.5, "velocity": 0.0, "smpl": 0.5}

        wm = build_world_model(cfg, RslRlVecEnvWrapper(env), device)
        self.representation = wm.representation
        if args.policy == "imitate-sonic-smpl":
            smpl = load_smpl_frames(str(args.dataset), command.motion, device)
            task = "smpl"
        else:
            # Dummy placeholder for the unused SMPL slot when evaluating the G1 motion encoder.
            smpl = torch.zeros((1, 76), device=device, dtype=torch.float32)
            task = "motion"

        self.actor = build_actor(cfg, wm, device, smpl, training=False)
        self.actor.load_state_dict(state_dict, strict=True)
        self.actor.set_slot_mix({task: 1.0})
        self.actor.eval()
        self.task = next(spec for spec in self.actor.task_specs if spec.name == task)
        self.command = command

    def __call__(self, obs, history):
        aux = self.representation.extract_aux_state(obs["full_state"])
        goal = self.task.extract_training_goal(self.command.motion, self.command.time_steps, aux)
        return self.actor(build_actor_obs_td({self.task.name: goal}, history))


def save_progress(path: Path, results, lengths, ids, metadata) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez(
            stream,
            indices=ids,
            lengths=lengths,
            metadata=json.dumps(metadata),
            **{name: value.cpu().numpy() for name, value in results.items()},
        )
    tmp.replace(path)


@torch.inference_mode()
def evaluate(args) -> None:
    device = setup_device(args.device)
    lengths = np.diff(np.load(args.dataset / "motion_ends.npy"), prepend=0)
    ids = np.arange(len(lengths), dtype=np.int64)
    if args.limit is not None:
        rng = np.random.default_rng(0)
        ids = np.sort(rng.choice(ids, min(len(ids), args.limit), replace=False))
    args.num_envs = min(args.num_envs, len(ids))
    output = args.output / f"{args.policy}.npz"
    args.output.mkdir(parents=True, exist_ok=True)
    data = {
        "return_sum": np.zeros(len(lengths), np.float64),
        "played_steps": np.zeros(len(lengths), np.int32),
        "failed": np.zeros(len(lengths), np.bool_),
    }
    inputs = {
        "policy": args.policy,
        "dataset": str(args.dataset),
        "checkpoint": str(args.checkpoint or args.sonic_dir),
        "requested_nconmax": args.nconmax,
        "requested_njmax": args.njmax,
    }
    if output.exists():
        with np.load(output) as prior:
            if not np.array_equal(prior["indices"], ids) or not np.array_equal(prior["lengths"], lengths):
                raise ValueError(f"Existing result uses a different clip selection: {output}")
            prior_metadata = json.loads(prior["metadata"].item())
            if any(prior_metadata.get(key) != value for key, value in inputs.items()):
                raise ValueError(f"Existing result uses a different evaluation configuration: {output}")
            for name in data:
                data[name][:] = prior[name]
    pending = ids[data["played_steps"][ids] == 0]
    if not len(pending):
        print("All selected clips already recorded in", output, flush=True)
        return

    env = make_env(args, device)
    command = env.command_manager.get_term("motion")
    metadata = {
        **inputs,
        "num_envs": args.num_envs,
        "contact_allocation": {
            "nconmax": env.cfg.sim.nconmax,
            "naconmax": env.sim.wp_data.naconmax,
            "njmax": env.sim.wp_data.njmax,
        },
        "step_dt": env.step_dt,
        "maximum_reward_rate": sum(max(0.0, term.weight) for term in env.cfg.rewards.values()),
        "seed": env.cfg.seed,
        "foot_friction": 1.0,
    }
    print("Evaluation protocol", json.dumps(metadata), flush=True)
    if args.policy.startswith("sonic-"):
        from sonic_policy import SonicPolicy

        policy = SonicPolicy(args, env, command, device)
    else:
        policy = ImitateSonicPolicy(args, env, command, device)

    order = pending[np.argsort(-lengths[pending], kind="stable")]
    command.schedule(order)
    obs, _ = env.reset(seed=0)
    history = obs["actor"][:, None].repeat(1, 10, 1)
    sums = torch.zeros(args.num_envs, device=device, dtype=torch.float64)
    steps = torch.zeros(args.num_envs, device=device, dtype=torch.int32)
    results = {name: torch.as_tensor(value, device=device) for name, value in data.items()}
    if not torch.equal(command.time_steps, command.starts[command.clip_ids.clamp_min(0)]):
        raise RuntimeError("Clip reset did not start on the first reference frame")

    started = last_checkpoint = time.monotonic()
    max_steps = int(np.ceil(lengths[pending].sum() / args.num_envs)) + int(lengths[pending].max()) + 1
    prior_frames = int(data["played_steps"].sum())
    for step in range(1, max_steps + 1):
        clip_ids = command.clip_ids.clone()
        active = clip_ids >= 0
        action = policy(obs, history)
        obs, reward, terminated, truncated, _ = env.step(action)
        sums += torch.where(active, reward, 0.0)
        steps += active
        done = (terminated | truncated) & active
        done_slots = done.nonzero(as_tuple=True)[0]
        done_clips = clip_ids[done_slots]
        results["return_sum"][done_clips] = sums[done_slots]
        results["played_steps"][done_clips] = steps[done_slots]
        results["failed"][done_clips] = terminated[done_slots]
        sums[done_slots] = 0
        steps[done_slots] = 0
        history = torch.cat((history[:, 1:], obs["actor"][:, None]), dim=1)
        history[done_slots] = obs["actor"][done_slots, None]

        elapsed = time.monotonic() - started
        finished = command.cursor == len(pending) and (step % 50 == 0) and not bool((command.clip_ids >= 0).any())
        if step == 1 or step % 250 == 0 or finished:
            completed = int(torch.count_nonzero(results["played_steps"]))
            frames = int(results["played_steps"].sum()) + int(steps.sum()) - prior_frames
            print(
                f"{args.policy} step {step}: {completed}/{len(ids)} clips, "
                f"{frames:,} played frames, {frames / max(elapsed, 0.01):,.0f} frames/s",
                flush=True,
            )
        if time.monotonic() - last_checkpoint >= 60 or finished:
            save_progress(output, results, lengths, ids, metadata)
            last_checkpoint = time.monotonic()
        if finished:
            break
    else:
        save_progress(output, results, lengths, ids, metadata)
    env.close()

    with np.load(output) as final:
        played = final["played_steps"][ids]
        failed = final["failed"][ids]
        reward = final["return_sum"][ids]
        if not np.isfinite(reward).all() or np.any(played == 0) or np.any(played > lengths[ids]):
            raise RuntimeError("Evaluation result is incomplete or nonfinite")
        if np.any((played < lengths[ids]) & ~failed):
            raise RuntimeError("A clip stopped early without a tracking termination")
        normalized = reward / (lengths[ids] * metadata["step_dt"] * metadata["maximum_reward_rate"])
        print(
            f"{args.policy}: normalized return={normalized.mean():.8f}, "
            f"mean episode reward={reward.mean():.8f}, failed={failed.sum()}/{len(ids)}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=POLICY_CHOICES)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Joint imitate_sonic checkpoint directory containing actor.pt")
    parser.add_argument(
        "--sonic-dir",
        type=Path,
        help="Public GEAR-SONIC ONNX directory containing model_encoder.onnx and model_decoder.onnx",
    )
    parser.add_argument(
        "--sonic-control",
        type=Path,
        default=DEFAULT_SONIC_CONTROL,
        help=f"SONIC actuator/joint config JSON (default: {DEFAULT_SONIC_CONTROL.name})",
    )
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--nconmax", type=int, help="Override MuJoCo Warp contact allocation per environment")
    parser.add_argument("--njmax", type=int, help="Override MuJoCo Warp constraint allocation per environment")
    parser.add_argument("--limit", type=int, help="Optional random subset of clips (seed=0) for quick smoke runs")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.num_envs <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("The environment count and any clip limit must be positive")
    if any(value is not None and value <= 0 for value in (args.nconmax, args.njmax)):
        parser.error("Contact and constraint allocation overrides must be positive")
    if args.policy.startswith("imitate-sonic-") and not args.checkpoint:
        parser.error("--checkpoint is required for imitate-sonic-* policies")
    if args.policy.startswith("sonic-") and not args.sonic_dir:
        parser.error("--sonic-dir is required for sonic-* policies")
    evaluate(args)


if __name__ == "__main__":
    main()
