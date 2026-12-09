"""Play a SuperMimic multi-encoder actor against the sim."""

from __future__ import annotations

import glob
import os
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab.tasks  # noqa: F401
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.torch import configure_torch_backends

import supermimic.tasks  # noqa: F401
from supermimic.runners.run_config import (
  DEFAULT_DEPLOY_CHECKPOINT,
  check_representation_matches,
  infer_play_runner_cfg,
  load_play_runner_cfg,
  load_runner_cfg,
)
from supermimic.runners.supermimic_runner import build_actor, build_world_model
from supermimic.scripts.cci_replay import (
  CCI_ROLLOUT_STEPS,
  CCI_VISER_PORT,
  CciHeadlessViewer,
  CciNativeViewer,
  CciReplayEnv,
  CciReplayViewer,
  create_cci_viser,
)
from supermimic.scripts.viewers import (
  SuperMimicHeadlessViewer,
  SuperMimicNativeViewer,
  SuperMimicViserViewer,
  ViserMotionCommandCfg,
  create_wm_vis_model,
)
from supermimic.tasks.env_cfgs import configure_g1_hand_model
from supermimic.tasks.smpl import (
  SMPL_FRAMES_FILE,
  load_smpl_frames,
  load_smpl_wrist_frames,
)
from supermimic.utils.g1_dex3 import infer_checkpoint_hand_model
from supermimic.utils.wandb_artifacts import (
  download_artifact_cached,
  download_model_dir,
)


@dataclass
class PlayConfig:
  wandb_path: str | None = None
  checkpoint_dir: Path | None = None
  """Local directory containing actor.pt and world_model.pt."""
  motion_file: str | None = None
  initial_task: Literal["motion", "velocity", "smpl"] | None = None
  """Task selected when the viewer opens. Switch live via the GUI dropdown."""
  pico_endpoint: str | None = None
  """PICO pose publisher address, e.g. tcp://127.0.0.1:5556."""
  device: str | None = None
  num_steps: int | None = None
  """Exit after this many simulator steps."""
  num_steps_rollout: int | None = None
  """World-model rollout length. PICO simulation defaults to 32 steps."""
  viewer: Literal["auto", "native", "viser", "headless"] = "viser"
  port: int = CCI_VISER_PORT
  """Loopback server port for Viser PICO."""
  action_noise: float = 0.0
  """Gaussian action noise standard deviation in MuJoCo."""
  record_dir: Path | None = None
  """Save the SMPL input and measured G1 trajectory here when PICO playback closes."""


class _PicoMotionCommand(MotionCommand):
  """Use the tracking task's scene and FK with a standing reset for live poses."""

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.set_time_steps(env_ids, torch.zeros_like(env_ids))
    data = self.robot.data
    root = data.default_root_state[env_ids]
    self._write_reference_state_to_sim(
      env_ids,
      root[:, :3] + self._env.scene.env_origins[env_ids],
      root[:, 3:7],
      root[:, 7:10],
      root[:, 10:13],
      data.default_joint_pos[env_ids],
      data.default_joint_vel[env_ids],
    )

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    self.update_relative_body_poses()


@dataclass(kw_only=True)
class _PicoMotionCommandCfg(MotionCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> MotionCommand:
    return _PicoMotionCommand(self, env)


def play(task_id: str, cfg: PlayConfig) -> None:
  if cfg.wandb_path is not None and cfg.checkpoint_dir is not None:
    raise ValueError("Specify only one of --checkpoint-dir and --wandb-path")
  if cfg.pico_endpoint and cfg.initial_task not in (None, "smpl"):
    raise ValueError("--pico-endpoint requires the SMPL encoder")
  if cfg.record_dir is not None and not cfg.pico_endpoint:
    raise ValueError("--record-dir requires --pico-endpoint")
  if cfg.num_steps is not None and cfg.num_steps <= 0:
    raise ValueError("--num-steps must be positive")

  resolved = cfg.viewer
  if resolved == "auto":
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    resolved = "native" if has_display else "viser"
  cci_pico = cfg.pico_endpoint is not None
  rollout_steps = cfg.num_steps_rollout
  if rollout_steps is None:
    rollout_steps = CCI_ROLLOUT_STEPS if cci_pico else 1000000

  configure_torch_backends()
  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  print(f"[INFO] Loading environment: {task_id}")
  env_cfg = load_env_cfg(task_id, play=True)
  env_cfg.scene.num_envs = 1
  env_cfg.observations["actor"].enable_corruption = not cci_pico

  run = None
  if cfg.wandb_path is not None:
    import wandb

    print(f"[INFO] Connecting to WandB run: {cfg.wandb_path}")
    run = wandb.Api().run(cfg.wandb_path)
    runner_cfg = load_runner_cfg(run.config)
    model_dir = download_model_dir(run)
  else:
    model_dir = (cfg.checkpoint_dir or DEFAULT_DEPLOY_CHECKPOINT).expanduser()
    print(f"[INFO] Using local checkpoint: {model_dir}")

  bundle = torch.load(
    model_dir / "world_model.pt", map_location="cpu", weights_only=True
  )
  configure_g1_hand_model(env_cfg, infer_checkpoint_hand_model(bundle))
  actor_state = torch.load(
    model_dir / "actor.pt", map_location="cpu", weights_only=True
  )
  if run is None:
    if cci_pico:
      runner_cfg = load_play_runner_cfg(
        task_id, model_dir, actor_state, bundle["dynamics"]
      )
    else:
      runner_cfg = infer_play_runner_cfg(task_id, actor_state, bundle["dynamics"])
  check_representation_matches(task_id, runner_cfg.representation)

  command_term = env_cfg.commands["motion"]
  assert isinstance(command_term, MotionCommandCfg)
  motion_labels: list[str] | None = None
  if cfg.motion_file is not None:
    expanded = os.path.expanduser(cfg.motion_file)
    command_term.motion_file = expanded
    if not Path(expanded).exists() and not glob.has_magic(expanded):
      raise FileNotFoundError(expanded)
    print(f"[INFO] Using local motion source: {expanded}")
  elif run is not None:
    motion_files: list[str] = []
    motion_artifacts = [a for a in run.used_artifacts() if a.type == "motions"]
    for artifact in motion_artifacts:
      print(f"[INFO] Found linked motion artifact: {artifact.name}")
      motion_files.append(str(download_artifact_cached(artifact) / "motion.npz"))
    if motion_files:
      command_term.motion_file = motion_files
      motion_labels = [a.name.split(":")[0] for a in motion_artifacts]
  if not command_term.motion_file:
    raise ValueError("Provide a reference dataset with --motion-file")

  has_smpl = bool(runner_cfg.slot_mix.get("smpl", 0))
  motion_source = command_term.motion_file
  has_smpl_frames = (
    isinstance(motion_source, str)
    and (Path(motion_source) / SMPL_FRAMES_FILE).is_file()
  )
  smpl_only = has_smpl and not any(
    runner_cfg.slot_mix.get(name, 0) for name in ("motion", "velocity")
  )
  initial_task = cfg.initial_task or (
    "smpl" if cfg.pico_endpoint or smpl_only else "motion"
  )
  if initial_task == "smpl" and not has_smpl:
    raise ValueError("Checkpoint does not contain a SMPL encoder")
  if initial_task == "smpl" and not (has_smpl_frames or cfg.pico_endpoint):
    raise ValueError(f"SMPL replay needs a packed dataset with {SMPL_FRAMES_FILE}")

  with ExitStack() as stack:
    pose_stream = None
    if cfg.pico_endpoint:
      try:
        from supermimic.utils.pico_input import PicoReceiver

        pose_stream = PicoReceiver(
          cfg.pico_endpoint,
          accept_sonic_pose=True,
          include_wrist=runner_cfg.smpl_include_wrist,
        )
      except ModuleNotFoundError as exc:
        if exc.name != "zmq":
          raise
        raise RuntimeError(
          "Install the pico extra with `uv sync --extra pico`"
        ) from exc
      stack.enter_context(closing(pose_stream))
      print(f"[INFO] Waiting for PICO poses at {cfg.pico_endpoint}")
      env_cfg.commands["motion"] = _PicoMotionCommandCfg(**vars(command_term))
      env_cfg.commands["motion"].debug_vis = False
      for name in ("motion_end", "anchor_pos", "anchor_ori", "ee_body_pos"):
        env_cfg.terminations.pop(name, None)
    elif resolved == "viser":
      env_cfg.commands["motion"] = ViserMotionCommandCfg(**vars(command_term))

    if cci_pico or cfg.action_noise != 0.0:
      env = CciReplayEnv(env_cfg, device, cfg.action_noise)
    else:
      env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
    stack.callback(env.close)
    motion = env.unwrapped.command_manager.get_term("motion").motion
    smpl_frames = (
      load_smpl_frames(motion_source, motion, device)
      if has_smpl and has_smpl_frames and pose_stream is None
      else None
    )
    smpl_wrist_frames = (
      load_smpl_wrist_frames(motion_source, motion, device)
      if smpl_frames is not None and runner_cfg.smpl_include_wrist
      else None
    )

    wm = build_world_model(runner_cfg, env, device)
    wm.load_bundle(bundle)
    wm.dynamics.eval()

    actor = build_actor(
      runner_cfg,
      wm,
      device,
      smpl_frames=smpl_frames,
      smpl_wrist_frames=smpl_wrist_frames,
      training=False,
    )
    actor.load_state_dict(actor_state)
    actor.eval()

    available_tasks = [
      spec
      for spec in actor.task_specs
      if spec.name != "smpl" or smpl_frames is not None or pose_stream is not None
    ]
    if pose_stream is not None:
      available_tasks = [spec for spec in available_tasks if spec.name == "smpl"]
    viewer_args = dict(
      env=env,
      actor=actor,
      dynamics=wm.dynamics,
      representation=wm.representation,
      num_steps_rollout=rollout_steps,
      sim_context=wm.sim_context,
      task_specs=available_tasks,
      initial_task=initial_task,
      pose_stream=pose_stream,
    )

    print(f"[INFO] Starting {resolved} simulation with the {initial_task} encoder")
    if resolved == "headless":
      headless_viewer = CciHeadlessViewer if cci_pico else SuperMimicHeadlessViewer
      viewer = headless_viewer(**viewer_args)
    else:
      wm_vis_model = create_wm_vis_model(env.unwrapped.sim.mj_model)
      if resolved == "native":
        native_viewer = CciNativeViewer if cci_pico else SuperMimicNativeViewer
        viewer = native_viewer(**viewer_args, wm_vis_model=wm_vis_model)
      elif cci_pico:
        server = create_cci_viser(cfg.port, "SuperMimic SMPL")
        stack.callback(server.stop)
        viewer = CciReplayViewer(
          **viewer_args,
          wm_vis_model=wm_vis_model,
          motion_names=(),
          viser_server=server,
        )
      else:
        viewer = SuperMimicViserViewer(
          **viewer_args,
          wm_vis_model=wm_vis_model,
          motion_names=motion_labels or motion.motion_names,
        )
    if cfg.record_dir is not None:
      from supermimic.scripts.pico_recording import PicoTrajectoryRecorder

      joint_names = env.unwrapped.scene["robot"].joint_names
      viewer.pico_recorder = stack.enter_context(
        closing(PicoTrajectoryRecorder(cfg.record_dir, joint_names))
      )
    viewer.run(num_steps=cfg.num_steps)
    status = viewer.get_status()
    if status.last_error:
      raise RuntimeError(status.last_error)
    print(f"[INFO] Completed {status.step_count} simulation steps")


def main() -> None:
  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )
  args = tyro.cli(PlayConfig, args=remaining_args, config=mjlab.TYRO_FLAGS)
  play(chosen_task, args)


if __name__ == "__main__":
  main()
