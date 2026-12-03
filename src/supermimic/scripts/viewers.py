"""World model visualization viewers for SuperMimic.

Provides mixin and concrete viewer classes that overlay world model
predictions as ghost entities on top of the ground-truth simulation.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import mujoco.viewer
import numpy as np
import torch
from mjlab.tasks.tracking.mdp import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_inv, quat_mul, yaw_quat
from mjlab.viewer import BaseViewer, NativeMujocoViewer, ViserPlayViewer

from supermimic.models import Dynamics
from supermimic.representations import (
  MaxCoordRepresentation,
  StateRepresentation,
  extract_actor_goal,
)
from supermimic.sim_context import SimContext
from supermimic.tasks.smpl import SMPL_FRAME_DIM, SMPL_JOINT_DIM, build_smpl_goal
from supermimic.tasks.task_spec import (
  ContinuousGoalSpec,
  DiscreteGoalSpec,
  TaskSpec,
  build_actor_obs_td,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

  from supermimic.scripts.pico_recording import PicoTrajectoryRecorder
  from supermimic.utils.pico_input import PicoReceiver
  from supermimic.utils.sonic_pose import SonicPoseStream


class _ViserMotionCommand(MotionCommand):
  """Reset to the selected clip whenever the simulator starts a new episode."""

  def __init__(self, cfg: MotionCommandCfg, env: ManagerBasedRlEnv) -> None:
    super().__init__(cfg, env)
    self._clip_start = 0
    self._just_reset = torch.zeros_like(self.time_steps, dtype=torch.bool)

  def select_clip(self, idx: int) -> None:
    self._clip_start = 0 if idx == 0 else int(self.motion.motion_ends[idx - 1])

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    self.reset_to_frame(env_ids, self._clip_start)
    self._just_reset[env_ids] = True
    self._pending_forward = True

  def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
    # The first observation after a reset should use the frame we reset to.
    if env_ids is None:
      advance_ids = torch.where(~self._just_reset)[0]
      self._just_reset.zero_()
    else:
      advance_ids = env_ids[~self._just_reset[env_ids]]
      self._just_reset[env_ids] = False

    if advance_ids.numel():
      super()._update_command(advance_ids)
      return

    if self._pending_forward:
      self._pending_forward = False
      self._env.sim.forward()
    self.update_relative_body_poses()


@dataclass(kw_only=True)
class ViserMotionCommandCfg(MotionCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> _ViserMotionCommand:
    return _ViserMotionCommand(self, env)


def create_wm_vis_model(base_model: mujoco.MjModel) -> mujoco.MjModel:
  model = copy.deepcopy(base_model)
  model.geom_rgba[:, 3] = 0.8
  model.geom_rgba[:, 0:3] = [0.5, 0.5, 0.8]
  return model


class SuperMimicViewerMixin:
  _keep_sim_history = False

  def setup_supermimic(
    self,
    dynamics: Dynamics,
    representation: StateRepresentation,
    num_steps_rollout: int,
    sim_context: SimContext,
    task_specs: list[TaskSpec],
    initial_task: str = "motion",
    pose_stream: SonicPoseStream | PicoReceiver | None = None,
  ) -> None:
    self.dynamics = dynamics
    self.representation = representation
    self.num_steps_rollout = num_steps_rollout
    self.sim_context = sim_context
    self.sim_ctx = sim_context.read(self.env.unwrapped)
    self.pose_stream = pose_stream
    self.pico_recorder: PicoTrajectoryRecorder | None = None

    self.task_specs: dict[str, TaskSpec] = {ts.name: ts for ts in task_specs}
    self.set_task(initial_task)
    device = next(self.policy.parameters()).device
    self._raw_goal_state: dict[str, torch.Tensor] = {
      name: torch.zeros(1, ts.raw_goal_dim, device=device)
      for name, ts in self.task_specs.items()
      if ts.raw_goal_dim > 0
    }
    motion = self.env.unwrapped.command_manager.get_term("motion").motion
    self._replay_goal_tables: dict[str, torch.Tensor] = {
      name: ts.precompute_replay_goal(motion).to(device)
      for name, ts in self.task_specs.items()
      if ts.precompute_replay_goal is not None
    }
    self._replay_mode: dict[str, bool] = dict.fromkeys(self._replay_goal_tables, False)

    mj_model = self.env.unwrapped.sim.mj_model
    joint_names = [mj_model.joint(i).name for i in range(mj_model.njnt)]
    self.joint_q_adr = np.array(
      [mj_model.joint(n).qposadr[0] for n in joint_names if mj_model.joint(n).type != 0]
    )
    # Find free joint
    free_joint_id = next(
      (i for i in range(mj_model.njnt) if mj_model.joint(i).type == 0), -1
    )
    self.free_joint_q_adr = None
    if free_joint_id >= 0:
      adr = mj_model.joint(free_joint_id).qposadr[0]
      self.free_joint_q_adr = np.arange(adr, adr + 7)

    self.reset_env_supermimic()

    # For per-body tracking: map entity-local body indexes to MuJoCo body IDs
    if isinstance(self.representation, MaxCoordRepresentation):
      motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
      entity_body_indexes = motion_cmd.body_indexes
      mj_body_ids = motion_cmd.robot.indexing.body_ids[entity_body_indexes]
      self.mj_body_ids = mj_body_ids.cpu().numpy()

  def reset_env_supermimic(self) -> None:
    if self.pico_recorder is not None:
      self.pico_recorder.finish_clip()
    self.step_in_rollout = 0
    self.curr_pred_rep_state = None
    self.curr_wm_aux = None
    self.last_actions = None
    self._pico_yaw = None
    self._pico_revision = None
    self._gt_history = None
    self._wm_history = None

  def set_task(self, name: str) -> None:
    """Switch the active task. Reroutes the actor through that task's encoder."""
    if name not in self.task_specs:
      raise ValueError(f"Unknown task {name!r}; have {list(self.task_specs)}")
    self.current_task = name
    self.policy.set_slot_mix({name: 1.0})

  def set_raw_goal(self, task_name: str, idx: int, value: float) -> None:
    """Update one dimension of a task's raw goal."""
    if task_name in self._raw_goal_state:
      self._raw_goal_state[task_name][0, idx] = value

  def _advance_history(
    self, history: torch.Tensor | None, sensor: torch.Tensor
  ) -> torch.Tensor:
    """Roll the policy's obs-history window forward by one frame and return it.
    A fresh window (``history is None``) repeats the current frame, matching the
    training reset padding; ``history_length == 1`` is just that single frame."""
    history_length = self.policy.history_length
    if history_length == 1:
      return sensor.unsqueeze(1)
    if history is None:
      return sensor.unsqueeze(1).repeat(1, history_length, 1)
    return torch.cat([history[:, 1:], sensor.unsqueeze(1)], dim=1)

  def _build_actor_goal(
    self,
    curr_goals: torch.Tensor,
    aux_state: torch.Tensor,
    motion_times: torch.Tensor,
    smpl_window: torch.Tensor | None,
  ) -> torch.Tensor:
    """Build the active encoder's goal from the clip, PICO, or viewer controls."""
    if self.current_task == "motion":
      return extract_actor_goal(curr_goals)
    ts = self.task_specs[self.current_task]
    if self.current_task == "smpl":
      if smpl_window is not None:
        return build_smpl_goal(smpl_window, aux_state[:, 3:7])
      motion = self.env.unwrapped.command_manager.get_term("motion").motion
      return ts.extract_training_goal(motion, motion_times, aux_state)
    if self._replay_mode.get(self.current_task, False):
      motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
      t = (
        motion_cmd.time_steps[0]
        .long()
        .clamp(max=self._replay_goal_tables[self.current_task].shape[0] - 1)
      )
      raw = self._replay_goal_tables[self.current_task][t : t + 1]
      raw = raw.expand(aux_state.shape[0], -1)
    else:
      raw = self._raw_goal_state[self.current_task].expand(aux_state.shape[0], -1)
    return ts.build_inference_goal_obs(raw)

  def _read_pico_window(self, robot_quat: torch.Tensor) -> torch.Tensor | None:
    assert self.pose_stream is not None
    frames = self.pose_stream.latest_window()
    revision = self.pose_stream.pose_revision
    if self._pico_revision is not None and (
      frames is None or self._pico_revision != revision
    ):
      self.reset_wm_visualizer()
      if frames is None:
        print("[INFO] Waiting for fresh SONIC PICO poses")
    if frames is None:
      return None
    self._pico_revision = revision
    window = torch.from_numpy(frames).unsqueeze(0).to(robot_quat)
    root_quat = window[..., SMPL_JOINT_DIM:SMPL_FRAME_DIM]
    if self._pico_yaw is None:
      # Keep the simulator's initial heading and follow subsequent human turns.
      self._pico_yaw = quat_mul(
        yaw_quat(robot_quat), quat_inv(yaw_quat(root_quat[:, 0]))
      )
      print(
        f"[INFO] SONIC PICO pose stream ready (frame {self.pose_stream.last_frame})"
      )
    root_quat = quat_mul(self._pico_yaw[:, None].expand_as(root_quat), root_quat)
    parts = [window[..., :SMPL_JOINT_DIM], root_quat]
    if window.shape[-1] > SMPL_FRAME_DIM:
      parts.append(window[..., SMPL_FRAME_DIM:])
    return torch.cat(parts, dim=-1)

  def setup_wm_visualizer(
    self, wm_vis_model: mujoco.MjModel, *, update_every_n_frames: int | None = None
  ) -> None:
    self.wm_vis_model = wm_vis_model
    self.wm_vis_qpos = None
    self.wm_vis_mocap_pos = None
    self.wm_vis_mocap_quat = None
    self.wm_vis_xpos = None
    self.wm_vis_xquat = None

    # For per-body tracking: hide geoms belonging to non-tracked bodies (needed
    # for native viewer's mjv_addGeoms which renders all visible geoms).
    if isinstance(self.representation, MaxCoordRepresentation):
      tracked_set = set(self.mj_body_ids.tolist())
      for geom_id in range(wm_vis_model.ngeom):
        if wm_vis_model.geom_bodyid[geom_id] not in tracked_set:
          wm_vis_model.geom_rgba[geom_id, 3] = 0

    base_env = self.env.unwrapped
    original_vis_callback = base_env.update_visualizers

    def combined_vis_callback(viz):
      original_vis_callback(viz)
      if (
        update_every_n_frames is not None and self._counter % update_every_n_frames != 0
      ):
        return
      if isinstance(self.representation, MaxCoordRepresentation):
        if self.wm_vis_xpos is not None:
          viz.add_ghost_bodies(
            model=self.wm_vis_model,
            body_ids=self.mj_body_ids,
            body_xpos=self.wm_vis_xpos,
            body_xquat=self.wm_vis_xquat,
            label="wm_prediction",
          )
      else:
        if self.wm_vis_qpos is not None:
          viz.add_ghost_entity(
            self.wm_vis_qpos,
            model=self.wm_vis_model,
            mocap_pos=self.wm_vis_mocap_pos,
            mocap_quat=self.wm_vis_mocap_quat,
            label="wm_prediction",
          )

    base_env.update_visualizers = combined_vis_callback

  def reset_wm_visualizer(self) -> None:
    self.reset_env_supermimic()
    self.wm_vis_qpos = None
    self.wm_vis_mocap_pos = None
    self.wm_vis_mocap_quat = None
    self.wm_vis_xpos = None
    self.wm_vis_xquat = None

  def step_wm_visualizer(self, *, force: bool = False) -> bool:
    return self.step_and_predict(force=force)

  def _execute_step(self) -> bool:
    # BaseViewer uses this for both running and paused single-step.
    return self.step_wm_visualizer(force=self._is_paused)

  def step_and_predict(self, *, force: bool = False) -> bool:
    if self._is_paused and not force:
      return False

    try:
      with torch.no_grad():
        obs = self.env.get_observations()
        curr_gt_states, curr_goals = obs["full_state"], obs["goal"]
        gt_aux = self.representation.extract_aux_state(curr_gt_states)
        smpl_window = None
        if self.pose_stream is not None:
          smpl_window = self._read_pico_window(gt_aux[:, 3:7])
          if smpl_window is None:
            return False

        # Pre-step motion frame for the WM goal; env.step advances time_steps below.
        motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
        wm_motion_times = motion_cmd.time_steps.clone()

        # Initialize wm state at start of rollout (or if reset)
        if self.curr_wm_aux is None or self.step_in_rollout == 0:
          self.curr_wm_aux = self.representation.extract_aux_state(curr_gt_states)
          self.curr_pred_rep_state = self.representation.represent(curr_gt_states)
          self.sim_ctx = self.sim_context.read(self.env.unwrapped)
          self._wm_history = None
          if not self._keep_sim_history:
            self._gt_history = None

        if self.last_actions is None:
          self.last_actions = torch.zeros(
            (1, self.dynamics.num_actions), device=curr_gt_states.device
          )

        # Actor step on ground-truth obs.
        actor_goal = self._build_actor_goal(
          curr_goals, gt_aux, wm_motion_times, smpl_window
        )
        gt_rep_state = self.representation.represent(curr_gt_states)
        proprio = self.representation.actor_obs_mode == "proprio"
        sensor = self.representation.compute_actor_sensor(
          gt_rep_state,
          self.sim_ctx,
          sim_actor_obs=obs["actor"] if proprio else None,
        )
        self._gt_history = self._advance_history(self._gt_history, sensor)
        actor_obs = build_actor_obs_td(
          {self.current_task: actor_goal}, self._gt_history
        )
        actions = self.policy(actor_obs)

        # Env Step (Ground Truth simulation)
        if smpl_window is not None and self.pico_recorder is not None:
          self.pico_recorder.capture(self.env.unwrapped, smpl_window)
        _, _, dones, _ = self.env.step(actions)
        self._step_count += 1
        self._stats_steps += 1

        # Predict Next State (WM)
        wm_goal, _ = self.representation.compute_wm_goal(
          motion_cmd.motion,
          wm_motion_times,
          self.curr_wm_aux,
        )

        # Closed-loop actor step on the WM-predicted state.
        wm_actor_goal = self._build_actor_goal(
          wm_goal, self.curr_wm_aux, wm_motion_times, smpl_window
        )
        wm_sensor = self.representation.compute_actor_sensor(
          self.curr_pred_rep_state,
          self.sim_ctx,
          aux_state=self.curr_wm_aux,
          joint_state=self.representation.joint_state(self.curr_pred_rep_state),
          last_action=self.last_actions,
        )
        self._wm_history = self._advance_history(self._wm_history, wm_sensor)
        wm_actor_obs = build_actor_obs_td(
          {self.current_task: wm_actor_goal}, self._wm_history
        )
        wm_actions = self.policy(wm_actor_obs)

        next_aux, next_rep_state = self.dynamics(
          self.curr_pred_rep_state, wm_actions, self.curr_wm_aux, self.sim_ctx
        )
        self.last_actions = wm_actions.clone().detach()

        self.curr_pred_rep_state = next_rep_state
        self.curr_wm_aux = next_aux

        # Visualization: reconstruct full state for ghost rendering
        full_state = self.representation.reconstruct_full_state(
          self.curr_wm_aux, self.curr_pred_rep_state
        )
        state = full_state[0]  # Take 0-th env

        if isinstance(self.representation, MaxCoordRepresentation):
          B = self.representation.num_bodies
          self.wm_vis_xpos = state[: B * 3].reshape(B, 3).cpu().numpy()
          self.wm_vis_xquat = state[B * 3 : B * 7].reshape(B, 4).cpu().numpy()
        else:
          nq = self.env.unwrapped.sim.mj_model.nq
          qpos = np.zeros(nq)
          root_pos = state[:3]
          root_quat = state[3:7]
          if self.free_joint_q_adr is not None:
            qpos[self.free_joint_q_adr[0:3]] = root_pos.cpu().numpy()
            qpos[self.free_joint_q_adr[3:7]] = root_quat.cpu().numpy()
            self.wm_vis_mocap_pos = None
            self.wm_vis_mocap_quat = None
            joint_state_start = 7
          else:
            # Fixed-base models may still need mocap pose for ghost visualization.
            self.wm_vis_mocap_pos = root_pos.cpu().numpy()
            self.wm_vis_mocap_quat = root_quat.cpu().numpy()
            joint_state_start = 0
          joint_state = state[
            joint_state_start : joint_state_start + len(self.joint_q_adr)
          ]
          qpos[self.joint_q_adr] = joint_state.cpu().numpy()
          self.wm_vis_qpos = qpos

        self.step_in_rollout += 1
        episode_ended = bool(dones.any())
        if episode_ended:
          self._gt_history = None
          if self.pico_recorder is not None:
            self.pico_recorder.finish_clip()
        if episode_ended or self.step_in_rollout >= self.num_steps_rollout:
          self.step_in_rollout = 0
          self.curr_wm_aux = None
          self.last_actions = None
      return True
    except Exception as exc:
      self._last_error = f"{type(exc).__name__}: {exc}"
      self.pause()
      return False


class SuperMimicNativeViewer(SuperMimicViewerMixin, NativeMujocoViewer):
  def __init__(
    self,
    env,
    actor,
    dynamics,
    representation,
    wm_vis_model,
    num_steps_rollout,
    sim_context: SimContext,
    task_specs: list[TaskSpec],
    initial_task: str = "motion",
    pose_stream: SonicPoseStream | PicoReceiver | None = None,
    **kwargs,
  ):
    super().__init__(env, actor, **kwargs)
    self.setup_supermimic(
      dynamics,
      representation,
      num_steps_rollout,
      sim_context,
      task_specs,
      initial_task,
      pose_stream,
    )
    self.setup_wm_visualizer(wm_vis_model)

  def reset_environment(self) -> None:
    super().reset_environment()
    self.reset_wm_visualizer()

  def close(self) -> None:
    super().close()
    # launch_passive requests exit asynchronously. Let the render thread release
    # GLFW and the model before the environment or Python interpreter shuts down.
    launcher = getattr(mujoco.viewer, "_launch_internal", None)
    for thread in threading.enumerate():
      if getattr(thread, "_target", None) is launcher and getattr(
        thread, "_args", ()
      ) == (self.mjm, self.mjd):
        thread.join(timeout=3.0)


class SuperMimicViserViewer(SuperMimicViewerMixin, ViserPlayViewer):
  def __init__(
    self,
    env,
    actor,
    dynamics,
    representation,
    wm_vis_model,
    num_steps_rollout,
    motion_names,
    sim_context: SimContext,
    task_specs: list[TaskSpec],
    initial_task: str = "motion",
    pose_stream: SonicPoseStream | PicoReceiver | None = None,
    initial_clip: int = 0,
    **kwargs,
  ):
    super().__init__(env, actor, **kwargs)
    self.setup_supermimic(
      dynamics,
      representation,
      num_steps_rollout,
      sim_context,
      task_specs,
      initial_task,
      pose_stream,
    )
    self.setup_wm_visualizer(wm_vis_model, update_every_n_frames=2)
    self.motion_names = motion_names
    self._selected_clip_idx = initial_clip

  def setup(self) -> None:
    super().setup()
    self._scene.camera_tracking_enabled = True
    self._setup_task_widgets()
    self._setup_motion_clip_widget()

  def _setup_task_widgets(self) -> None:
    """Task dropdown + one folder of widgets per task with raw goals."""
    task_names = tuple(self.task_specs.keys())
    if len(task_names) > 1:
      task_dropdown = self._server.gui.add_dropdown(
        "Task",
        options=task_names,
        initial_value=self.current_task,
        order=1,
      )

      @task_dropdown.on_update
      def _(event) -> None:
        self.set_task(event.target.value)

    for task_name, ts in self.task_specs.items():
      if not ts.goal_specs:
        continue
      with self._server.gui.add_folder(f"{task_name.capitalize()} Command"):
        if task_name in self._replay_goal_tables:
          replay_box = self._server.gui.add_checkbox(
            "Replay (motion-derived)",
            initial_value=self._replay_mode[task_name],
          )

          @replay_box.on_update
          def _(_ev, _name=task_name, _ctrl=replay_box) -> None:
            self._replay_mode[_name] = bool(_ctrl.value)

        for i, spec in enumerate(ts.goal_specs):
          if isinstance(spec, DiscreteGoalSpec):
            options = tuple(f"{c:g}" for c in spec.choices)
            widget = self._server.gui.add_dropdown(
              spec.name, options, initial_value=f"{spec.default:g}"
            )
          else:
            assert isinstance(spec, ContinuousGoalSpec)
            widget = self._server.gui.add_slider(
              spec.name,
              min=spec.min,
              max=spec.max,
              step=spec.step,
              initial_value=spec.default,
            )

          @widget.on_update
          def _(_ev, _name=task_name, _idx=i, _ctrl=widget) -> None:
            self.set_raw_goal(_name, _idx, float(_ctrl.value))

          self.set_raw_goal(task_name, i, float(spec.default))

  def _setup_motion_clip_widget(self) -> None:
    if not self.motion_names:
      return
    clip_dropdown = self._server.gui.add_dropdown(
      "Motion Clip",
      options=self.motion_names,
      initial_value=self.motion_names[self._selected_clip_idx],
      order=0,
    )

    @clip_dropdown.on_update
    def _(event) -> None:
      self._selected_clip_idx = self.motion_names.index(event.target.value)
      self.request_reset()

  def reset_environment(self) -> None:
    if self.motion_names:
      motion_cmd = self.env.unwrapped.command_manager.get_term("motion")
      assert isinstance(motion_cmd, _ViserMotionCommand)
      motion_cmd.select_clip(self._selected_clip_idx)
    super().reset_environment()
    self.reset_wm_visualizer()


class SuperMimicHeadlessViewer(SuperMimicViewerMixin, BaseViewer):
  """Run the same policy and physics loop without opening a GUI."""

  def __init__(self, env, actor, frame_rate=30.0, **kwargs):
    super().__init__(env, actor, frame_rate=frame_rate)
    self.setup_supermimic(**kwargs)

  def setup(self) -> None:
    pass

  def sync_env_to_viewer(self) -> None:
    pass

  def sync_viewer_to_env(self) -> None:
    pass

  def close(self) -> None:
    pass

  def is_running(self) -> bool:
    return self._last_error is None
