from __future__ import annotations

import time
from collections import deque
from operator import itemgetter

import torch
import torch.distributed as dist
import wandb

from supermimic.distributed import is_primary, world_size


class Logger:
  """Episode statistics of the real env, logged as one W&B row and one console
  block per log call."""

  def __init__(
    self,
    run_name: str | None,
    num_envs: int,
    max_episode_length: int,
    device: str,
  ) -> None:
    self.run_name = run_name
    self.num_envs = num_envs
    self.max_episode_length = max_episode_length
    self.device = device

    self.tot_timesteps = 0
    self.tot_time = 0.0

    # Create buffers
    self.ep_extras = []
    self._recent_episodes: deque[tuple[int, float, float]] = deque(maxlen=100)
    self._collection_step = 0
    self.cur_reward_sum = torch.zeros(
      self.num_envs, dtype=torch.float, device=self.device
    )
    self.cur_episode_length = torch.zeros(
      self.num_envs, dtype=torch.float, device=self.device
    )

  def process_env_step(
    self,
    rewards: torch.Tensor,
    terminated: torch.Tensor,
    extras: dict,
  ) -> None:
    """Add metrics from the environment step to the buffers."""
    if "episode" in extras:
      self.ep_extras.append(extras["episode"])
    elif "log" in extras:
      self.ep_extras.append(extras["log"])

    self.cur_reward_sum += rewards
    self.cur_episode_length += 1

    flush_mask = terminated | (self.cur_episode_length >= self.max_episode_length)
    new_ids = flush_mask.nonzero(as_tuple=False)
    if len(new_ids) > 0:
      ids = new_ids.flatten()[-100:]
      finished = torch.stack(
        (self.cur_reward_sum[ids], self.cur_episode_length[ids]), dim=1
      )
      self._recent_episodes.extend(
        (self._collection_step, r, n) for r, n in finished.tolist()
      )
      self.cur_reward_sum[new_ids] = 0
      self.cur_episode_length[new_ids] = 0
    self._collection_step += 1

  def _episode_extras(self) -> dict[str, tuple[float, int]]:
    """Sum and count of each extra since the last log, for pooling across workers."""
    totals = {}
    all_keys = dict.fromkeys(k for extra in self.ep_extras for k in extra)
    for key in all_keys:
      infotensor = torch.tensor([], device=self.device)
      for ep_info in self.ep_extras:
        if key not in ep_info:
          continue
        val = ep_info[key]
        if not isinstance(val, torch.Tensor):
          val = torch.tensor([val], device=self.device)
        else:
          val = val.to(self.device).reshape(-1)

        if val.ndim == 0:
          val = val.unsqueeze(0)
        infotensor = torch.cat((infotensor, val))

      if len(infotensor) > 0:
        totals[key] = (infotensor.sum().item(), infotensor.numel())
    return totals

  def _build_console_log(
    self,
    it: int,
    total_it: int,
    fps: int,
    collect_time: float,
    wm_learn_time: float,
    policy_learn_time: float,
    losses: dict[str, float],
    extras: dict[str, float],
    episode: dict[str, float],
    iteration_time: float,
    width: int,
    pad: int,
  ) -> str:
    """Build the formatted console log string."""
    log_string = f"""{"#" * width}\n"""
    log_string += (
      f"""\033[1m{f" Learning iteration {it}/{total_it} ".center(width)}\033[0m \n\n"""
    )

    log_string += f"""{"Run name:":>{pad}} {self.run_name}\n"""

    log_string += (
      f"""{"Total steps:":>{pad}} {self.tot_timesteps} \n"""
      f"""{"Steps per second:":>{pad}} {fps:.0f} \n"""
      f"""{"Collection time:":>{pad}} {collect_time:.3f}s \n"""
      f"""{"WM Learning time:":>{pad}} {wm_learn_time:.3f}s \n"""
      f"""{"Policy Learning time:":>{pad}} {policy_learn_time:.3f}s \n"""
    )

    for key, value in losses.items():
      log_string += f"""{f"{key}:":>{pad}} {value:.4f}\n"""

    if episode:
      log_string += f"""{"Mean reward:":>{pad}} {episode["Train/mean_reward"]:.2f}\n"""
      log_string += f"""{"Mean episode length:":>{pad}} {episode["Train/mean_episode_length"]:.2f}\n"""

    for key, value in extras.items():
      label = f"{key}:" if "/" in key else f"Episode {key}:"
      log_string += f"""{label:>{pad}} {value:.4f}\n"""

    done_it = it + 1
    remaining_it = total_it - done_it
    eta = self.tot_time / done_it * remaining_it if done_it > 0 else 0.0
    log_string += (
      f"""{"-" * width}\n"""
      f"""{"Iteration time:":>{pad}} {iteration_time:.2f}s\n"""
      f"""{"Time elapsed:":>{pad}} {time.strftime("%H:%M:%S", time.gmtime(self.tot_time))}\n"""
      f"""{"ETA:":>{pad}} {time.strftime("%H:%M:%S", time.gmtime(eta))}\n"""
    )

    return log_string

  def log(
    self,
    it: int,
    total_it: int,
    collect_time: float,
    wm_learn_time: float,
    policy_learn_time: float,
    loss_dict: dict[str, float | torch.Tensor],
    num_collected_steps: int,
    width: int = 80,
    pad: int = 40,
  ) -> None:
    # Device stats reach the host in one transfer.
    on_device = [k for k, v in loss_dict.items() if isinstance(v, torch.Tensor)]
    values = (
      torch.stack([loss_dict[k] for k in on_device]).tolist() if on_device else []
    )
    losses = {**loss_dict, **dict(zip(on_device, values, strict=True))}
    metrics = self._episode_extras()
    self.ep_extras.clear()
    for key, value in losses.items():
      metrics[key] = (value, 1)
    timing = (collect_time, wm_learn_time, policy_learn_time)
    payload = (metrics, num_collected_steps, timing, list(self._recent_episodes))
    if world_size() > 1:
      workers = [None] * world_size() if is_primary() else None
      dist.gather_object(payload, workers, dst=0)
      if workers is None:
        return
    else:
      workers = [payload]

    totals = {}
    for worker_metrics, _, _, _ in workers:
      for key, (value, count) in worker_metrics.items():
        old_value, old_count = totals.get(key, (0.0, 0))
        totals[key] = (old_value + value, old_count + count)
    means = {k: value / count for k, (value, count) in totals.items()}
    losses = {k: means.pop(k) for k in losses}
    extras = means
    # Preserve the single-GPU window of 100 finished episodes globally. For
    # simultaneous endings, gather order is rank order, then local env order.
    recent = sorted(
      (e for _, _, _, history in workers for e in history), key=itemgetter(0)
    )[-100:]
    episode = {}
    if recent:
      episode["Train/mean_reward"] = sum(r for _, r, _ in recent) / len(recent)
      episode["Train/mean_episode_length"] = sum(n for _, _, n in recent) / len(recent)
    num_collected_steps = sum(steps for _, steps, _, _ in workers)
    # Report wall time from the slowest worker, with that worker's breakdown.
    collect_time, wm_learn_time, policy_learn_time = max(
      (t for _, _, t, _ in workers), key=sum
    )
    iteration_time = collect_time + wm_learn_time + policy_learn_time
    self.tot_timesteps += num_collected_steps
    self.tot_time += iteration_time
    fps = int(num_collected_steps / (iteration_time + 1e-6))
    row = losses | {
      "Perf/total_fps": fps,
      "Perf/collection_time": collect_time,
      "Perf/wm_learning_time": wm_learn_time,
      "Perf/policy_learning_time": policy_learn_time,
    }
    row |= episode
    row |= {k if "/" in k else f"Episode/{k}": v for k, v in extras.items()}
    wandb.log(row, step=it)
    print(
      self._build_console_log(
        it,
        total_it,
        fps,
        collect_time,
        wm_learn_time,
        policy_learn_time,
        losses,
        extras,
        episode,
        iteration_time,
        width,
        pad,
      )
    )
