"""Tests for the MultiEncoderAE actor: per-task goal encoders + shared decoder + latent BC."""

from __future__ import annotations

import pytest
import torch

from supermimic.models import MultiEncoderAE, SonicAuxLoss
from tests.conftest import (
  ACTION_DIM,
  LATENT_DIM,
  MOTION_GOAL_DIM,
  OBS_DIM,
  VELOCITY_GOAL_DIM,
  make_actor_obs,
  make_actor_specs,
)

BATCH = 16


def _make_actor(slot_mix=None, history_length: int = 1) -> MultiEncoderAE:
  return MultiEncoderAE(
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    task_specs=make_actor_specs(),
    slot_mix=slot_mix or {"motion": 0.5, "velocity": 0.5},
    latent_dim=LATENT_DIM,
    hidden_dims=(32, 32),
    latent_bc_weight=1.0,
    history_length=history_length,
  )


class TestDecoderHistory:
  def test_h1_decoder_width(self):
    actor = _make_actor()
    first_linear = next(m for m in actor.decoder if isinstance(m, torch.nn.Linear))
    assert first_linear.in_features == LATENT_DIM + OBS_DIM

  def test_history_window_forward_shape(self):
    actor = _make_actor(history_length=4)
    obs_td = make_actor_obs(BATCH, history_length=4)
    assert actor(obs_td).shape == (BATCH, ACTION_DIM)

  def test_decoder_uses_every_history_frame(self):
    """Perturbing the OLDEST frame must move the action — else H>1 is ignored."""
    actor = _make_actor(history_length=4)
    obs_td = make_actor_obs(BATCH, history_length=4)
    obs_td["history"] = torch.randn(BATCH, 4, OBS_DIM)
    a1 = actor(obs_td)
    obs_td2 = obs_td.clone()
    obs_td2["history"][:, 0] += 5.0
    a2 = actor(obs_td2)
    assert not torch.allclose(a1, a2)


class TestForwardShape:
  def test_output_shape(self):
    actor = _make_actor()
    obs = make_actor_obs(BATCH)
    actions = actor(obs)
    assert actions.shape == (BATCH, ACTION_DIM)

  def test_odd_batch_distributes_correctly(self):
    actor = _make_actor()
    obs = make_actor_obs(15)
    actions = actor(obs)
    assert actions.shape == (15, ACTION_DIM)


class TestSlotRouting:
  def test_motion_slot_isolation(self):
    """Changing velocity slot goals doesn't affect motion slot outputs."""
    actor = _make_actor()
    obs = make_actor_obs(BATCH)
    out_a = actor(obs)

    # Mutate only the velocity-slot rows of goal_velocity.
    obs2 = obs.clone()
    obs2["goal_velocity"][BATCH // 2 :] = torch.randn(BATCH // 2, VELOCITY_GOAL_DIM)
    out_b = actor(obs2)

    # Motion slots [0, BATCH/2) must match; velocity slots may differ.
    assert torch.allclose(out_a[: BATCH // 2], out_b[: BATCH // 2])

  def test_velocity_slot_isolation(self):
    actor = _make_actor()
    obs = make_actor_obs(BATCH)
    out_a = actor(obs)

    obs2 = obs.clone()
    obs2["goal_motion"][: BATCH // 2] = torch.randn(BATCH // 2, MOTION_GOAL_DIM)
    out_b = actor(obs2)

    # Velocity slots [BATCH/2, BATCH) must match.
    assert torch.allclose(out_a[BATCH // 2 :], out_b[BATCH // 2 :])


class TestSingleTaskCollapse:
  def test_motion_only(self):
    """slot_mix={'motion': 1.0} routes all envs through the motion encoder."""
    actor = _make_actor(slot_mix={"motion": 1.0})
    obs = make_actor_obs(BATCH)
    actions = actor(obs)
    assert actions.shape == (BATCH, ACTION_DIM)

  def test_velocity_only(self):
    actor = _make_actor(slot_mix={"velocity": 1.0})
    obs = make_actor_obs(BATCH)
    actions = actor(obs)
    assert actions.shape == (BATCH, ACTION_DIM)

  def test_swap_slot_mix(self):
    """set_slot_mix changes routing without re-initializing weights."""
    actor = _make_actor(slot_mix={"motion": 0.5, "velocity": 0.5})
    actor.set_slot_mix({"motion": 1.0})
    obs = make_actor_obs(BATCH)
    actions = actor(obs)
    assert actions.shape == (BATCH, ACTION_DIM)


class TestLatentBound:
  def test_decoder_input_is_tanh_bounded(self):
    """tanh bounds the latent fed into the decoder."""
    actor = _make_actor(slot_mix={"motion": 1.0})
    obs = make_actor_obs(BATCH)
    # Hook the decoder's input layer to capture its input.
    captured: list[torch.Tensor] = []

    def hook(_module, args):
      captured.append(args[0].detach())

    actor.decoder[0].register_forward_pre_hook(hook)
    actor(obs)
    decoder_in = captured[0]
    z = decoder_in[..., :LATENT_DIM]
    assert (z.abs() <= 1.0 + 1e-6).all()


class TestGradientFlow:
  def test_gradients_flow_to_all_encoders(self):
    actor = _make_actor()
    obs = make_actor_obs(BATCH)
    actions = actor(obs)
    actions.sum().backward()
    for name, p in actor.encoders["motion"].named_parameters():
      assert p.grad is not None, f"motion.{name} got no grad"
      assert not p.grad.isnan().any()
    for name, p in actor.encoders["velocity"].named_parameters():
      assert p.grad is not None, f"velocity.{name} got no grad"
      assert not p.grad.isnan().any()
    for name, p in actor.decoder.named_parameters():
      assert p.grad is not None, f"decoder.{name} got no grad"


class TestSlotRanges:
  def test_even_split(self):
    actor = _make_actor(slot_mix={"motion": 0.5, "velocity": 0.5})
    assert actor.slot_ranges(100) == [(0, 50), (50, 100)]

  def test_remainder_absorbed_by_last(self):
    actor = _make_actor(slot_mix={"motion": 0.5, "velocity": 0.5})
    assert actor.slot_ranges(101) == [(0, 50), (50, 101)]

  def test_must_sum_to_one(self):
    with pytest.raises(ValueError, match="sum to 1.0"):
      _make_actor(slot_mix={"motion": 0.3, "velocity": 0.3})

  def test_rejects_unknown_task(self):
    with pytest.raises(ValueError, match="unknown tasks"):
      _make_actor(slot_mix={"motion": 1.0, "motoin": 0.0})

  def test_rejects_negative_fraction(self):
    with pytest.raises(ValueError, match="non-negative"):
      _make_actor(slot_mix={"motion": 1.5, "velocity": -0.5})


class TestUpdateNormalization:
  def test_skips_empty_slots(self):
    # slot_mix={"motion": 1.0} leaves the velocity slot empty; feeding its
    # 0-row slice to goal_normalizers["velocity"] would NaN-poison _mean/_std,
    # so the update must skip empty slots.
    actor = _make_actor(slot_mix={"motion": 1.0}).train()
    actor.update_normalization(make_actor_obs(BATCH))
    vel_norm = actor.goal_normalizers["velocity"]
    assert torch.isfinite(vel_norm._mean).all()
    assert torch.isfinite(vel_norm._std).all()


class TestSonicAuxLoss:
  def _make_dual_actor(self) -> MultiEncoderAE:
    return MultiEncoderAE(
      obs_dim=OBS_DIM,
      action_dim=ACTION_DIM,
      task_specs=make_actor_specs(),
      slot_mix={"motion": 0.5, "velocity": 0.5},
      latent_dim=LATENT_DIM,
      hidden_dims=(32, 32),
      latent_bc_weight=0.0,
      history_length=1,
    ).train()

  def test_three_losses_weighted_sum_and_clean_actor_state_dict(self):
    actor = self._make_dual_actor()
    sonic_aux = SonicAuxLoss(
      latent_dim=LATENT_DIM,
      anchor_goal_dim=MOTION_GOAL_DIM,
      kin_hidden_dims=(32, 32),
      g1_recon_weight=0.01,
      g1_smpl_latent_weight=1.0,
      reencoded_smpl_g1_latent_weight=1.0,
      detach_anchor=False,
    )
    assert not any("kin_decoder" in k for k in actor.state_dict())

    obs = make_actor_obs(BATCH)
    total, stats = sonic_aux(actor, obs)
    assert total.ndim == 0 and torch.isfinite(total) and total > 0
    assert set(stats) == {
      "g1_recon_loss",
      "g1_smpl_latent_loss",
      "reencoded_smpl_g1_latent_loss",
      "sonic_aux_loss",
    }
    expected = (
      0.01 * stats["g1_recon_loss"]
      + 1.0 * stats["g1_smpl_latent_loss"]
      + 1.0 * stats["reencoded_smpl_g1_latent_loss"]
    )
    torch.testing.assert_close(total.detach(), expected)
    torch.testing.assert_close(stats["sonic_aux_loss"], expected)

  def test_bidirectional_vs_detached_anchor_gradients(self):
    obs = make_actor_obs(BATCH)
    obs["goal_motion"].requires_grad_(True)
    obs["goal_velocity"].requires_grad_(True)

    # Default detach_anchor=False: latent alignment updates BOTH encoders,
    # never leaks gradients into detached goals or action decoder.
    actor_bi = self._make_dual_actor()
    aux_bi = SonicAuxLoss(
      latent_dim=LATENT_DIM,
      anchor_goal_dim=MOTION_GOAL_DIM,
      kin_hidden_dims=(32, 32),
      g1_recon_weight=0.0,
      g1_smpl_latent_weight=1.0,
      reencoded_smpl_g1_latent_weight=0.0,
      detach_anchor=False,
    )
    assert aux_bi.kin_decoder is None
    loss_bi, _ = aux_bi(actor_bi, obs)
    loss_bi.backward()
    assert all(p.grad is not None for p in actor_bi.encoders["motion"].parameters())
    assert all(p.grad is not None for p in actor_bi.encoders["velocity"].parameters())
    assert all(p.grad is None for p in actor_bi.decoder.parameters())
    assert obs["goal_motion"].grad is None
    assert obs["goal_velocity"].grad is None

    # detach_anchor=True: anchor encoder receives NO grad from latent alignment.
    actor_det = self._make_dual_actor()
    aux_det = SonicAuxLoss(
      latent_dim=LATENT_DIM,
      anchor_goal_dim=MOTION_GOAL_DIM,
      kin_hidden_dims=(32, 32),
      g1_recon_weight=0.0,
      g1_smpl_latent_weight=1.0,
      reencoded_smpl_g1_latent_weight=0.0,
      detach_anchor=True,
    )
    loss_det, _ = aux_det(actor_det, obs)
    loss_det.backward()
    assert all(p.grad is None for p in actor_det.encoders["motion"].parameters())
    assert all(p.grad is not None for p in actor_det.encoders["velocity"].parameters())

  def test_cycle_and_recon_gradients_reach_kin_decoder_and_both_encoders(self):
    actor = self._make_dual_actor()
    sonic_aux = SonicAuxLoss(
      latent_dim=LATENT_DIM,
      anchor_goal_dim=MOTION_GOAL_DIM,
      kin_hidden_dims=(32, 32),
      g1_recon_weight=0.01,
      g1_smpl_latent_weight=0.0,
      reencoded_smpl_g1_latent_weight=1.0,
      detach_anchor=True,
    )
    obs = make_actor_obs(BATCH)
    obs["goal_motion"].requires_grad_(True)
    obs["goal_velocity"].requires_grad_(True)
    loss, _ = sonic_aux(actor, obs)
    loss.backward()

    assert sonic_aux.kin_decoder is not None
    assert all(p.grad is not None for p in sonic_aux.kin_decoder.parameters())
    assert all(p.grad is not None for p in actor.encoders["velocity"].parameters())
    assert all(p.grad is not None for p in actor.encoders["motion"].parameters())
    assert all(p.grad is None for p in actor.decoder.parameters())
    assert obs["goal_motion"].grad is None
    assert obs["goal_velocity"].grad is None

  def test_joint_motion_and_wrist_smpl_with_sonic_aux_and_config_inference(self):
    from tensordict import TensorDict

    from supermimic.runners.run_config import infer_play_runner_cfg
    from supermimic.tasks.smpl import SMPL_WRIST_GOAL_DIM
    from supermimic.tasks.task_spec import TaskSpec

    specs = [
      *make_actor_specs(),
      TaskSpec(
        name="smpl",
        goal_dim=SMPL_WRIST_GOAL_DIM,
        extract_training_goal=lambda *_: torch.zeros(1, SMPL_WRIST_GOAL_DIM),
      ),
    ]
    actor = MultiEncoderAE(
      obs_dim=OBS_DIM,
      action_dim=ACTION_DIM,
      task_specs=specs,
      slot_mix={"motion": 0.5, "velocity": 0.0, "smpl": 0.5},
      latent_dim=LATENT_DIM,
      hidden_dims=(32, 32),
      latent_bc_weight=0.0,
      history_length=1,
    ).train()
    sonic_aux = SonicAuxLoss(
      latent_dim=LATENT_DIM,
      anchor_goal_dim=MOTION_GOAL_DIM,
      kin_hidden_dims=(32, 32),
      g1_recon_weight=0.01,
      g1_smpl_latent_weight=1.0,
      reencoded_smpl_g1_latent_weight=1.0,
      detach_anchor=False,
    )
    obs = TensorDict(
      {
        "history": torch.randn(BATCH, 1, OBS_DIM),
        "goal_motion": torch.randn(BATCH, MOTION_GOAL_DIM),
        "goal_smpl": torch.randn(BATCH, SMPL_WRIST_GOAL_DIM),
      },
      batch_size=[BATCH],
    )
    actions = actor(obs)
    assert actions.shape == (BATCH, ACTION_DIM) and torch.isfinite(actions).all()
    loss, stats = sonic_aux(actor, obs)
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert "sonic_aux_loss" in stats
    assert all(p.grad is not None for p in actor.encoders["motion"].parameters())
    assert all(p.grad is not None for p in actor.encoders["smpl"].parameters())
    assert all(p.grad is None for p in actor.encoders["velocity"].parameters())
    assert sonic_aux.kin_decoder is not None
    assert all(p.grad is not None for p in sonic_aux.kin_decoder.parameters())

    dynamics = {
      "state_normalizer._mean": torch.zeros(1, OBS_DIM + 4),
      "mlp.0.weight": torch.zeros(32, 16),
      "mlp.2.weight": torch.zeros(16, 32),
    }
    inferred = infer_play_runner_cfg(
      "SuperMimic-GenCoord-G1", actor.state_dict(), dynamics
    )
    assert inferred.slot_mix == {"motion": 0.5, "smpl": 0.5}
    assert inferred.smpl_include_wrist is True
