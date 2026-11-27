"""Single-node data parallelism for the SuperMimic training loop."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist


def world_size() -> int:
  return dist.get_world_size() if dist.is_initialized() else 1


def is_primary() -> bool:
  return not dist.is_initialized() or dist.get_rank() == 0


@contextmanager
def training_device(requested: str | None) -> Iterator[str]:
  from supermimic.scripts.train_utils import setup_device

  size = int(os.environ.get("WORLD_SIZE", "1"))
  if size == 1:
    yield setup_device(requested)
    return

  local_rank = int(os.environ["LOCAL_RANK"])
  if size != int(os.environ["LOCAL_WORLD_SIZE"]):
    raise ValueError("SuperMimic supports one node per distributed job")
  if torch.cuda.device_count() < size:
    raise ValueError(
      f"torchrun requested {size} GPUs, visible: {torch.cuda.device_count()}"
    )
  device = torch.device("cuda", local_rank)
  if requested is not None and torch.device(requested) not in (
    device,
    torch.device("cuda"),
  ):
    raise ValueError("With torchrun, omit --device to use each worker's local GPU")
  torch.cuda.set_device(device)
  dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=30))
  try:
    yield setup_device(str(device))
  finally:
    dist.destroy_process_group()


def shard_size(total: int, name: str) -> int:
  size = world_size()
  if total < size or total % size:
    raise ValueError(f"{name}={total} must be positive and divisible by {size}")
  return total // size


@torch.no_grad()
def broadcast_module(module: torch.nn.Module) -> None:
  if world_size() > 1:
    for tensor in module.state_dict().values():
      dist.broadcast(tensor, src=0)


def average_gradients(params: list[torch.Tensor]) -> None:
  """All workers use the same slot mix, so inactive encoders have None on all ranks."""
  grads = [p.grad for p in params if p.grad is not None]
  if not grads:
    return
  flat = torch.cat([g.reshape(-1) for g in grads])
  dist.all_reduce(flat)
  flat.div_(world_size())
  for grad, part in zip(grads, flat.split([g.numel() for g in grads]), strict=True):
    grad.copy_(part.view_as(grad))
