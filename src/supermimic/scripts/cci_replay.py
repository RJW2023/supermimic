"""Shared settings for ACP playback and live PICO simulation."""

from __future__ import annotations

import math

import torch
import viser
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper

from supermimic.scripts.viewers import (
  SuperMimicHeadlessViewer,
  SuperMimicNativeViewer,
  SuperMimicViserViewer,
)

CCI_ROLLOUT_STEPS = 32
CCI_VISER_PORT = 8080


def create_cci_viser(port: int, label: str) -> viser.ViserServer:
  return viser.ViserServer(host="127.0.0.1", port=port, label=label)


class CciReplayEnv(RslRlVecEnvWrapper):
  """Apply optional training-style action noise to the MuJoCo trajectory."""

  def __init__(self, cfg: ManagerBasedRlEnvCfg, device: str, action_noise: float = 0.0):
    if not math.isfinite(action_noise) or action_noise < 0.0:
      raise ValueError("action noise must be finite and nonnegative")
    super().__init__(ManagerBasedRlEnv(cfg=cfg, device=device))
    self._action_noise = action_noise

  def step(self, actions: torch.Tensor):
    if self._action_noise > 0.0:
      actions = actions + torch.randn_like(actions) * self._action_noise
    return super().step(actions)


class _CciViewerSettings:
  _keep_sim_history = True

  def __init__(self, *, env, num_steps_rollout: int = CCI_ROLLOUT_STEPS, **kwargs):
    super().__init__(
      env=env,
      num_steps_rollout=num_steps_rollout,
      frame_rate=1 / env.unwrapped.step_dt,
      **kwargs,
    )

  def step_and_predict(self, *, force: bool = False) -> bool:
    ok = super().step_and_predict(force=force)
    if ok and self._step_count == 200:
      print(
        f"Verified {self._step_count} MuJoCo steps with {self.current_task} encoder",
        flush=True,
      )
    if not ok and self._last_error:
      raise RuntimeError(self._last_error)
    return ok


class CciNativeViewer(_CciViewerSettings, SuperMimicNativeViewer):
  pass


class CciHeadlessViewer(_CciViewerSettings, SuperMimicHeadlessViewer):
  pass


class CciReplayViewer(_CciViewerSettings, SuperMimicViserViewer):
  def _handle_gui_reset(self, all_envs: bool) -> None:
    super()._handle_gui_reset(all_envs)
    # "Start Here" writes a new reference state after env.reset() sampled obs.
    env = self.env.unwrapped
    with self._sim_lock:
      env.obs_buf = env.observation_manager.compute(update_history=True)
    self.reset_wm_visualizer()
