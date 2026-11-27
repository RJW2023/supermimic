"""Compare a two-worker update with the same examples in a single batch."""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from supermimic.distributed import broadcast_module, shard_size
from supermimic.learners.learner_utils import _optimize_step
from supermimic.models import _CudaGraphNormalization
from supermimic.utils.logger import Logger


def _worker(rank, rendezvous):
  dist.init_process_group(
    "gloo",
    init_method=rendezvous,
    rank=rank,
    world_size=2,
    timeout=timedelta(seconds=60),
  )
  try:
    torch.manual_seed(91 + rank)
    model = nn.Linear(3, 2)
    broadcast_module(model)
    reference = nn.Linear(3, 2)
    reference.load_state_dict(model.state_dict())
    x = torch.arange(24).reshape(8, 3).float() - 10
    local = x.chunk(2)[rank]
    assert shard_size(len(x), "batch") == len(local)
    with pytest.raises(ValueError, match="divisible"):
      shard_size(7, "batch")

    # The reference clips the global gradient. Clipping on each worker first
    # gives a different result for these two unequal gradient magnitudes.
    optim = torch.optim.SGD(model.parameters(), lr=0.25)
    loss = model(local).square().mean()
    _optimize_step([optim], loss, model.parameters(), max_norm=1.0, clip_value=0.3)
    ref_optim = torch.optim.SGD(reference.parameters(), lr=0.25)
    reference(x).square().mean().backward()
    nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    nn.utils.clip_grad_value_(reference.parameters(), 0.3)
    ref_optim.step()
    for a, b in zip(model.parameters(), reference.parameters(), strict=True):
      torch.testing.assert_close(a, b)

    norm = _CudaGraphNormalization(3)
    norm.update(local)
    assert norm.count.item() == len(x)
    torch.testing.assert_close(norm.mean, x.mean(0))
    torch.testing.assert_close(norm.std, x.std(0, correction=0))

    logger = Logger(None, len(local), 10, "cpu")
    if rank == 1:
      logger.process_env_step(
        torch.full((4,), 7.0), torch.ones(4, dtype=torch.bool), {}
      )
      logger.ep_extras.append({"custom": torch.tensor([10, 30])})
    else:
      logger.process_env_step(torch.zeros(4), torch.zeros(4, dtype=torch.bool), {})
    with patch("supermimic.utils.logger.wandb.log") as emit:
      logger.log(0, 1, 1.0, 0, 0, {"Loss/test": float(rank)}, len(local))
      if rank == 0:
        row = emit.call_args.args[0]
        assert row["Train/mean_reward"] == 7.0
        assert row["Episode/custom"] == 20.0
        assert row["Loss/test"] == 0.5
        assert logger.tot_timesteps == len(x)
      else:
        emit.assert_not_called()
      # Four episodes per worker finish on each of the next 25 steps. Only
      # those 200 episodes compete for the global window of the latest 100.
      for step in range(25):
        rewards = torch.full((4,), float(step))
        logger.process_env_step(rewards, torch.ones(4, dtype=torch.bool), {})
      logger.log(1, 2, 1.0, 0, 0, {}, 25 * len(local))
      if rank == 0:
        row = emit.call_args.args[0]
        assert row["Train/mean_reward"] == (4 * 12 + 8 * sum(range(13, 25))) / 100

  finally:
    dist.destroy_process_group()


def test_two_worker_update_matches_global_batch(tmp_path):
  mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)
