import pytest
import torch
import torch.nn as nn
from tensordict import TensorDict

from supermimic.learners.policy_learner import (
  ActorCriticPolicyLearner,
  ActorCriticPolicyLearnerCfg,
  BpttPolicyLearner,
  BpttPolicyLearnerCfg,
  gae_returns,
)
from supermimic.models import MultiEncoderAE, SonicAuxLoss
from tests.conftest import (
  ACTION_DIM,
  LATENT_DIM,
  MOTION_GOAL_DIM,
  OBS_DIM,
  VELOCITY_GOAL_DIM,
  make_actor_specs,
)

NUM_ENVS = 2


class _DummyActor(nn.Module):
  def __init__(self):
    super().__init__()
    self.weight = nn.Parameter(torch.zeros(()))

  def forward(self, obs: TensorDict) -> torch.Tensor:
    return obs["actor"] * self.weight


class _DummyRepresentation(nn.Module):
  dt = 1.0


class _TwoStepEnv:
  """Reward 1 per step; the first step terminates with probability 0.5."""

  num_envs = NUM_ENVS
  num_actions = 1
  max_step_reward = float("inf")

  def __init__(self):
    self.dynamics = nn.Linear(1, 1)
    self.representation = _DummyRepresentation()
    self.step_idx = 0

  def sample_initial_states(self) -> TensorDict:
    return TensorDict({}, batch_size=[NUM_ENVS])

  def reset(self, batch: TensorDict) -> TensorDict:
    del batch
    self.step_idx = 0
    return self._obs()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    rewards = 1.0 + actions.squeeze(-1)
    term_prob = torch.full((NUM_ENVS,), 0.5 if self.step_idx == 0 else 0.0)
    self.step_idx += 1
    return self._obs(), rewards, term_prob, {}

  def _obs(self) -> TensorDict:
    obs = {"actor": torch.zeros(NUM_ENVS, 1), "critic": torch.zeros(NUM_ENVS, 1)}
    return TensorDict(obs, batch_size=[NUM_ENVS])


class _ConstantCritic(nn.Module):
  def __init__(self, value: float):
    super().__init__()
    self.value = nn.Parameter(torch.tensor(value))

  def forward(self, obs: torch.Tensor) -> torch.Tensor:
    return obs * 0.0 + self.value


def test_survival_masking_counts_current_transition_reward_before_done():
  learner = BpttPolicyLearner(
    _DummyActor(),
    _TwoStepEnv(),
    BpttPolicyLearnerCfg(horizon=2, gamma=1.0, survival_masking=True),
  )

  stats = learner.update()

  # Return 1 + (1 - 0.5) * 1, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx(1.5 / 2)


def test_actor_critic_bootstraps_the_surviving_last_state():
  learner = ActorCriticPolicyLearner(
    _DummyActor(),
    _ConstantCritic(1.0),
    _TwoStepEnv(),
    ActorCriticPolicyLearnerCfg(horizon=2, gamma=0.99, survival_masking=True),
  )

  stats = learner.update()

  # Return 1 + 0.99 * 0.5 * 1, plus the value 1 discounted by 0.99^2 and by
  # survival 0.5, averaged over the horizon.
  assert stats["Policy/reward"].item() == pytest.approx((1.495 + 0.49005) / 2)
  assert torch.isfinite(stats["Policy/value_function"])


def test_gae_returns_discount_by_soft_done():
  returns = gae_returns(
    values=torch.zeros(2, 1),
    last_value=torch.zeros(1),
    rewards=torch.ones(2, 1),
    dones=torch.tensor([[0.5], [0.0]]),
    gamma=0.99,
    lam=1.0,
  )

  assert torch.allclose(returns, torch.tensor([[1.495], [1.0]]))


class _MultiTaskTwoStepEnv:
  num_envs = 8
  num_actions = ACTION_DIM
  max_step_reward = 10.0

  def __init__(self, device: str = "cpu"):
    self.device = device
    self.dynamics = nn.Linear(1, 1).to(device)
    self.representation = _DummyRepresentation()

  def sample_initial_states(self) -> TensorDict:
    return TensorDict({}, batch_size=[self.num_envs], device=self.device)

  def reset(self, batch: TensorDict) -> TensorDict:
    del batch
    return self._obs()

  def step(
    self, actions: torch.Tensor
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    rewards = -actions.square().mean(dim=-1)
    term_prob = torch.zeros(self.num_envs, device=self.device)
    return self._obs(), rewards, term_prob, {}

  def _obs(self) -> TensorDict:
    obs = torch.randn(self.num_envs, OBS_DIM, device=self.device)
    return TensorDict(
      {
        "history": obs.unsqueeze(1),
        "goal_motion": torch.randn(self.num_envs, MOTION_GOAL_DIM, device=self.device),
        "goal_velocity": torch.randn(
          self.num_envs, VELOCITY_GOAL_DIM, device=self.device
        ),
        "critic": torch.zeros(self.num_envs, 1, device=self.device),
      },
      batch_size=[self.num_envs],
      device=self.device,
    )


def test_actor_critic_trains_sonic_aux_and_logs_three_losses():
  device = "cuda" if torch.cuda.is_available() else "cpu"
  actor = MultiEncoderAE(
    obs_dim=OBS_DIM,
    action_dim=ACTION_DIM,
    task_specs=make_actor_specs(),
    slot_mix={"motion": 0.5, "velocity": 0.5},
    latent_dim=LATENT_DIM,
    hidden_dims=(32, 32),
    latent_bc_weight=0.0,
    history_length=1,
  ).to(device)
  sonic_aux = SonicAuxLoss(
    latent_dim=LATENT_DIM,
    anchor_goal_dim=MOTION_GOAL_DIM,
    kin_hidden_dims=(32, 32),
    g1_recon_weight=0.01,
    g1_smpl_latent_weight=1.0,
    reencoded_smpl_g1_latent_weight=1.0,
    detach_anchor=False,
  ).to(device)
  critic = _ConstantCritic(0.0).to(device)
  learner = ActorCriticPolicyLearner(
    actor,
    critic,
    _MultiTaskTwoStepEnv(device=device),
    ActorCriticPolicyLearnerCfg(horizon=3, gamma=0.99, survival_masking=True),
    device=device,
    sonic_aux=sonic_aux,
  )

  assert sonic_aux.kin_decoder is not None
  before = sonic_aux.kin_decoder[0].weight.detach().clone()
  # Run 5 updates so CUDA Graph warmup (3) + capture + replay are all exercised.
  for _ in range(5):
    stats = learner.update()

  after = sonic_aux.kin_decoder[0].weight.detach()
  assert not torch.allclose(before, after)
  for key in (
    "Policy/g1_recon_loss",
    "Policy/g1_smpl_latent_loss",
    "Policy/reencoded_smpl_g1_latent_loss",
    "Policy/sonic_aux_loss",
  ):
    assert key in stats
    assert stats[key].ndim == 0 and torch.isfinite(stats[key])
