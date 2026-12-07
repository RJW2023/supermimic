from __future__ import annotations

import os
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.modules import EmpiricalNormalization
from tensordict import TensorDict

if TYPE_CHECKING:
  from supermimic.representations import StateRepresentation
  from supermimic.tasks.task_spec import TaskSpec


class _CudaGraphNormalization(EmpiricalNormalization):
  """EmpiricalNormalization with in-place _std update for CUDA graph compatibility.

  The upstream update() does ``self._std = torch.sqrt(self._var)`` which creates
  a new tensor, invalidating data pointers captured by CUDA graphs (the
  captured training updates). This subclass uses copy_() instead.
  """

  @torch.jit.unused
  def update(self, x: torch.Tensor) -> None:
    std_buf = self._std
    super().update(x)
    std_buf.copy_(self._std)
    self._std = std_buf


class _BFloat16Linear(nn.Linear):
  """Run hidden GEMMs in BF16 while keeping model parameters and outputs FP32."""

  def forward(self, input: torch.Tensor) -> torch.Tensor:
    if (
      not input.is_cuda
      or input.dtype != torch.float32
      or self.weight.dtype != torch.float32
    ):
      return super().forward(input)

    # Record the weight cast so every optimizer step uses the latest FP32 weight,
    # including when several updates run inside the same CUDA Graph.
    bias = self.bias.bfloat16() if self.bias is not None else None
    return F.linear(input.bfloat16(), self.weight.bfloat16(), bias).float()


def build_mlp(
  input_dim: int,
  hidden_dims: tuple[int, ...],
  output_dim: int,
) -> nn.Sequential:
  """Build an MLP: ``input_dim → (Linear → LN → GELU)* → Linear(output_dim)``."""
  hidden_linear = (
    _BFloat16Linear if os.environ.get("SUPERMIMIC_BF16_LINEAR") == "1" else nn.Linear
  )
  layers: list[nn.Module] = []
  curr = input_dim
  for h in hidden_dims:
    layers += [hidden_linear(curr, h), nn.LayerNorm(h), nn.GELU()]
    curr = h
  layers.append(nn.Linear(curr, output_dim))
  return nn.Sequential(*layers)


class Dynamics(nn.Module):
  """Differentiable forward model: ``(rep_state, action, aux_state) -> (next_aux, next_rep)``.

  ``action`` is the raw post-clamp policy output — same distribution the
  policy sees back as ``last_action`` in its observation. Dynamics applies
  ``proc = action * scale + offset`` internally before normalization.
  """

  def __init__(
    self,
    representation: StateRepresentation,
    num_actions: int,
    sim_ctx_dim: int,
    action_scale: torch.Tensor,
    action_offset: torch.Tensor,
    hidden_dims: tuple[int, ...],
  ):
    super().__init__()

    self.num_rep_state = representation.rep_state_dim
    self.num_actions = num_actions
    self.dt = representation.dt
    self._apply_prediction = representation.apply_prediction

    self.register_buffer("action_scale", action_scale.clone())
    self.register_buffer("action_offset", action_offset.clone())

    self.state_normalizer = _CudaGraphNormalization(self.num_rep_state)
    self.action_normalizer = _CudaGraphNormalization(num_actions)

    self.mlp = build_mlp(
      self.num_rep_state + num_actions + sim_ctx_dim,
      hidden_dims,
      output_dim=representation.prediction_dim,
    )

  def proc(self, action: torch.Tensor) -> torch.Tensor:
    """Map raw policy output to proc joint commands: ``action * scale + offset``."""
    return action * self.action_scale + self.action_offset

  def forward(
    self,
    rep_state: torch.Tensor,
    action: torch.Tensor,
    aux_state: torch.Tensor,
    sim_ctx: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    state_norm = self.state_normalizer(rep_state)
    action_norm = self.action_normalizer(self.proc(action))
    prediction = self.mlp(torch.cat([state_norm, action_norm, sim_ctx], dim=-1))
    return self._apply_prediction(aux_state, rep_state, prediction, self.dt)

  def normalizers(self) -> list[_CudaGraphNormalization]:
    return [self.state_normalizer, self.action_normalizer]


class MultiEncoderAE(nn.Module):
  """Per-task goal encoders + shared decoder, tanh-bounded latent.

  Slots are contiguous blocks of the batch routed to each task's encoder.
  ``slot_mix`` is resolved into ``(lo, hi)`` per forward from the current
  batch size, so one instance serves both sim collection and BPTT rollout.

  Aux loss: latent BC pulling each non-anchor encoder's latent toward the
  anchor encoder's latent on the same state (anchor query stop-grad).

  Obs TensorDict layout:
    ``obs_td["history"]``            — last ``history_length`` obs frames
                                       (sensor or rep_state), (B, H, obs_dim),
                                       newest last; flattened into the
                                       decoder input
    ``obs_td[f"goal_{task.name}"]``  — full-batch goal per task; only the
                                       task's slot range is read
  """

  def __init__(
    self,
    obs_dim: int,
    action_dim: int,
    task_specs: list[TaskSpec],
    slot_mix: dict[str, float],
    latent_dim: int,
    hidden_dims: tuple[int, ...],
    latent_bc_weight: float,
    history_length: int,
  ):
    super().__init__()
    if not task_specs:
      raise ValueError("task_specs must be non-empty")
    self.obs_dim = obs_dim
    self.history_length = history_length
    self.latent_dim = latent_dim
    self.latent_bc_weight = latent_bc_weight
    self.task_specs = task_specs
    self._task_names = [ts.name for ts in task_specs]
    # Anchor: the first task. The aux-loss hook regularizes each non-anchor
    # encoder against the anchor encoder on the same state.
    self._anchor = self._task_names[0]
    self._aux_loss = torch.zeros(0)

    self.obs_normalizer = _CudaGraphNormalization(obs_dim)
    self.goal_normalizers = nn.ModuleDict(
      {ts.name: _CudaGraphNormalization(ts.goal_dim) for ts in task_specs}
    )
    self.encoders = nn.ModuleDict(
      {
        ts.name: build_mlp(ts.goal_dim, hidden_dims, output_dim=latent_dim)
        for ts in task_specs
      }
    )
    self.decoder = build_mlp(
      latent_dim + history_length * obs_dim,
      hidden_dims,
      output_dim=action_dim,
    )

    self.set_slot_mix(slot_mix)

  def set_slot_mix(self, slot_mix: dict[str, float]) -> None:
    """Set fractional slot allocation per task. Missing entries default to 0."""
    unknown = set(slot_mix) - set(self._task_names)
    if unknown:
      raise ValueError(f"slot_mix has unknown tasks {sorted(unknown)}")
    fractions = [slot_mix.get(name, 0.0) for name in self._task_names]
    if any(frac < 0.0 for frac in fractions):
      raise ValueError(f"slot_mix fractions must be non-negative; got {slot_mix}")
    total = sum(fractions)
    if abs(total - 1.0) > 1e-6:
      raise ValueError(f"slot_mix must sum to 1.0; got {total}")
    self._slot_fractions = fractions

  def slot_ranges(self, batch_size: int) -> list[tuple[int, int]]:
    """Contiguous ``(lo, hi)`` per task at the given batch size; last absorbs remainder."""
    ranges: list[tuple[int, int]] = []
    off = 0
    last = len(self._slot_fractions) - 1
    for i, frac in enumerate(self._slot_fractions):
      hi = batch_size if i == last else off + int(round(batch_size * frac))
      ranges.append((off, hi))
      off = hi
    return ranges

  def forward(self, obs_td: TensorDict) -> torch.Tensor:
    slots = self.slot_ranges(obs_td.shape[0])
    enc_outs: list[torch.Tensor] = []
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if lo == hi:
        continue
      goal_n = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi])
      enc_outs.append(self.encoders[name](goal_n))

    self._aux_loss = self._compute_aux_loss(obs_td, slots)

    z = torch.cat([torch.tanh(eo) for eo in enc_outs], dim=0)
    history_n = self.obs_normalizer(obs_td["history"])
    return self.decoder(torch.cat([z, history_n.flatten(start_dim=1)], dim=-1))

  def _compute_aux_loss(
    self, obs_td: TensorDict, slots: list[tuple[int, int]]
  ) -> torch.Tensor:
    """Per-env BC loss pulling each non-anchor encoder's latent toward the
    anchor encoder's latent on the same state.

    Goals are detached before the BC encoder forwards so BC's gradient only
    updates the non-anchor encoder's parameters — never the decoder or the
    anchor encoder.

    Anchor query is also under ``no_grad``. Skipped in eval mode.
    Returns ``(num_envs,)``; anchor / empty slots contribute zero.
    """
    out = torch.zeros(obs_td.shape[0], device=obs_td.device)
    if not self.training or self.latent_bc_weight == 0.0:
      return out
    anchor = self._anchor
    anchor_goal_d = self.goal_normalizers[anchor](obs_td[f"goal_{anchor}"]).detach()
    for name, (lo, hi) in zip(self._task_names, slots, strict=True):
      if name == anchor or lo == hi:
        continue
      goal_n_d = self.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi]).detach()
      z = torch.tanh(self.encoders[name](goal_n_d))
      with torch.no_grad():
        z_anchor = torch.tanh(self.encoders[anchor](anchor_goal_d[lo:hi]))
      out[lo:hi] = self.latent_bc_weight * ((z - z_anchor) ** 2).mean(dim=-1)
    return out

  def auxiliary_loss(self) -> torch.Tensor:
    return self._aux_loss

  def auxiliary_stats(self) -> dict[str, torch.Tensor]:
    if self._aux_loss.numel() == 0:
      return {}
    return {"bc_loss": self._aux_loss.mean().detach()}

  @torch.jit.unused
  def update_normalization(self, obs_td: TensorDict) -> None:
    obs = obs_td["history"][:, -1]
    self.obs_normalizer.update(obs)
    for name, (lo, hi) in zip(
      self._task_names, self.slot_ranges(obs.shape[0]), strict=True
    ):
      if lo == hi:
        continue
      self.goal_normalizers[name].update(obs_td[f"goal_{name}"][lo:hi])


class SonicAuxLoss(nn.Module):
  """SONIC's three auxiliary losses for multi-encoder training.

  1. ``g1_recon`` (``G1ReconLoss``): a training-only kinematic decoder
     reconstructs the anchor (G1 motion) normalized goal from the tanh-bounded
     latent across all active slots.
  2. ``g1_smpl_latent`` (``G1SmplLatentLoss``): MSE aligning each non-anchor
     encoder's pre-tanh latent with the anchor encoder's pre-tanh latent on
     the same states.
  3. ``reencoded_smpl_g1_latent`` (``ReencodedSmplG1LatentLoss``): cycle
     consistency re-encoding the kinematic decoder's predicted G1 goal on
     non-anchor slots through the anchor encoder and matching the original
     anchor pre-tanh latent.

  Kept as a sibling module to ``MultiEncoderAE`` so ``actor.pt`` retains its
  exact deployment ``state_dict`` layout without training-only kinematic
  decoder weights.
  """

  def __init__(
    self,
    latent_dim: int,
    anchor_goal_dim: int,
    kin_hidden_dims: tuple[int, ...],
    g1_recon_weight: float = 0.01,
    g1_smpl_latent_weight: float = 1.0,
    reencoded_smpl_g1_latent_weight: float = 1.0,
    detach_anchor: bool = False,
  ):
    super().__init__()
    for name, weight in (
      ("g1_recon_weight", g1_recon_weight),
      ("g1_smpl_latent_weight", g1_smpl_latent_weight),
      ("reencoded_smpl_g1_latent_weight", reencoded_smpl_g1_latent_weight),
    ):
      if weight < 0.0:
        raise ValueError(f"{name} must be non-negative; got {weight}")
    self.g1_recon_weight = g1_recon_weight
    self.g1_smpl_latent_weight = g1_smpl_latent_weight
    self.reencoded_smpl_g1_latent_weight = reencoded_smpl_g1_latent_weight
    self.detach_anchor = detach_anchor
    self.kin_decoder: nn.Sequential | None = (
      build_mlp(latent_dim, kin_hidden_dims, output_dim=anchor_goal_dim)
      if (g1_recon_weight > 0.0 or reencoded_smpl_g1_latent_weight > 0.0)
      else None
    )

  def forward(
    self, actor: MultiEncoderAE, obs_td: TensorDict
  ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    need_recon = self.g1_recon_weight > 0.0
    need_latent = self.g1_smpl_latent_weight > 0.0
    need_cycle = self.reencoded_smpl_g1_latent_weight > 0.0
    if not (need_recon or need_latent or need_cycle):
      return torch.zeros((), device=obs_td.device), {}

    slots = actor.slot_ranges(obs_td.shape[0])
    anchor = actor._anchor
    anchor_goal_d = actor.goal_normalizers[anchor](obs_td[f"goal_{anchor}"]).detach()
    zero = torch.zeros((), device=anchor_goal_d.device, dtype=anchor_goal_d.dtype)

    # Compute pre-tanh anchor latents in one batched pass when bidirectional
    # alignment (detach_anchor=False) is enabled. When detach_anchor=True, keep
    # gradients on the anchor's own slot (for g1_recon) and stop-grad paired
    # anchor targets on non-anchor slots.
    h_anchor_all = (
      actor.encoders[anchor](anchor_goal_d) if not self.detach_anchor else None
    )

    z_slots: list[torch.Tensor] = []
    non_anchor_h: list[torch.Tensor] = []
    non_anchor_anchor_h: list[torch.Tensor] = []
    non_anchor_ranges: list[tuple[int, int]] = []

    for name, (lo, hi) in zip(actor._task_names, slots, strict=True):
      if lo == hi:
        continue
      if name == anchor:
        h_slot = (
          h_anchor_all[lo:hi]
          if h_anchor_all is not None
          else actor.encoders[anchor](anchor_goal_d[lo:hi])
        )
      else:
        goal_n_d = actor.goal_normalizers[name](obs_td[f"goal_{name}"][lo:hi]).detach()
        h_slot = actor.encoders[name](goal_n_d)
        if h_anchor_all is not None:
          h_anchor_paired = h_anchor_all[lo:hi]
        else:
          with torch.no_grad():
            h_anchor_paired = actor.encoders[anchor](anchor_goal_d[lo:hi])
        non_anchor_h.append(h_slot)
        non_anchor_anchor_h.append(h_anchor_paired)
        non_anchor_ranges.append((lo, hi))
      if self.kin_decoder is not None:
        z_slots.append(torch.tanh(h_slot))

    recon_loss = zero
    recon_goal_n: torch.Tensor | None = None
    if self.kin_decoder is not None:
      z_all = torch.cat(z_slots, dim=0)
      recon_goal_n = self.kin_decoder(z_all)
      if need_recon:
        recon_loss = F.mse_loss(recon_goal_n, anchor_goal_d)

    latent_loss = zero
    cycle_loss = zero
    if non_anchor_h:
      h_anchor_non = torch.cat(non_anchor_anchor_h, dim=0)
      if need_latent:
        h_non = torch.cat(non_anchor_h, dim=0)
        latent_loss = F.mse_loss(h_non, h_anchor_non)
      if need_cycle:
        assert recon_goal_n is not None
        recon_non = torch.cat(
          [recon_goal_n[lo:hi] for lo, hi in non_anchor_ranges], dim=0
        )
        h_reenc = actor.encoders[anchor](recon_non)
        cycle_loss = F.mse_loss(h_reenc, h_anchor_non)

    total = (
      self.g1_recon_weight * recon_loss
      + self.g1_smpl_latent_weight * latent_loss
      + self.reencoded_smpl_g1_latent_weight * cycle_loss
    )
    stats: dict[str, torch.Tensor] = {}
    if need_recon:
      stats["g1_recon_loss"] = recon_loss.detach()
    if need_latent:
      stats["g1_smpl_latent_loss"] = latent_loss.detach()
    if need_cycle:
      stats["reencoded_smpl_g1_latent_loss"] = cycle_loss.detach()
    stats["sonic_aux_loss"] = total.detach()
    return total, stats
