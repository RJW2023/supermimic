"""Adapt SONIC's simulator to the SMPL policy's training dynamics."""

from __future__ import annotations

import json
import os
import socket
import struct
import sys
from contextlib import closing, nullcontext
from enum import IntEnum
from math import isclose
from pathlib import Path

import mujoco
import numpy as np

if __package__:
  from supermimic.utils.g1_dds_bridge import (
    CONTROL_DT,
    G1_JOINTS,
    G1_TARGET,
    receive_latest,
  )
else:
  from g1_dds_bridge import CONTROL_DT, G1_JOINTS, G1_TARGET, receive_latest

G1_MOTION_SAMPLE = struct.Struct(f"<d{13 + 2 * len(G1_JOINTS)}f")
REPLAY_BEGIN_POSE = b"pose"
REPLAY_FALL = b"fall"
# The simulator and controller run on the same Linux host. An abstract socket
# is released by the kernel when the simulator exits, including after a crash.
SONIC_SIM_ADDRESS = f"\0supermimic-sonic-{os.getuid()}" if sys.platform == "linux" else None


class PoseSupport(IntEnum):
  SETTLING = 0
  SUSPENDED = 1
  GROUNDED = 2


class GroundContact:
  """Check a stationary double-support stance before handing off to Pose."""

  def __init__(self, model: mujoco.MjModel):
    self._floor = model.geom("floor").id
    self._feet = {
      model.body("left_ankle_roll_link").id,
      model.body("right_ankle_roll_link").id,
    }
    self._geom_bodies = model.geom_bodyid
    self._settle_steps = int(np.ceil(0.5 / model.opt.timestep))
    self._stable_steps = 0

  def update(self, data: mujoco.MjData, suspended: bool) -> PoseSupport:
    if suspended:
      self._stable_steps = 0
      return PoseSupport.SUSPENDED

    vx, vy, vz, wx, wy, wz = data.qvel[:6]
    roll_pitch = data.qpos[4:6]
    if (
      vx * vx + vy * vy < 0.16**2
      and abs(vz) < 0.14
      and wx * wx + wy * wy + wz * wz < 0.65**2
      and 1.0 - 2.0 * np.dot(roll_pitch, roll_pitch) > 0.98
      and self.feet_on_floor(data)
    ):
      self._stable_steps += 1
      if self._stable_steps >= self._settle_steps:
        return PoseSupport.GROUNDED
      return PoseSupport.SETTLING

    self._stable_steps = 0
    return PoseSupport.SETTLING

  def feet_on_floor(self, data: mujoco.MjData) -> bool:
    contacting = set()
    for contact in data.contact:
      first, second = contact.geom
      if first == self._floor:
        contacting.add(self._geom_bodies[second])
      elif second == self._floor:
        contacting.add(self._geom_bodies[first])
    return self._feet <= contacting


class PoseInertials:
  def __init__(self, model: mujoco.MjModel, reference: dict[str, list[float]]):
    self._model = model
    self._ids = [model.body(name).id for name in reference]
    self._training = np.asarray(list(reference.values()), dtype=np.float64)
    self._sonic = np.column_stack(
      (
        model.body_mass[self._ids],
        model.body_ipos[self._ids],
        model.body_inertia[self._ids],
        model.body_iquat[self._ids],
      )
    )
    self._scratch = mujoco.MjData(model)
    self._pose = False

  def update(self, data: mujoco.MjData, pose: bool) -> None:
    if pose == self._pose:
      return
    params = self._training if pose else self._sonic
    model, ids = self._model, self._ids
    model.body_mass[ids] = params[:, 0]
    model.body_ipos[ids] = params[:, 1:4]
    model.body_inertia[ids] = params[:, 4:7]
    model.body_iquat[ids] = params[:, 7:11]
    # Recompute derived model constants without resetting the live state.
    mujoco.mj_setConst(model, self._scratch)
    mujoco.mj_forward(model, data)
    self._pose = pose


class PoseEffortLimits:
  """Use the play actuator limits during Pose in the native SONIC scene."""

  def __init__(
    self,
    model: mujoco.MjModel,
    body_joints: np.ndarray,
    torque_limit: np.ndarray,
    reference: dict[str, float],
  ) -> None:
    self._model = model
    self._motors = body_joints - 1  # SONIC's body indices in the torque array.
    self._actuators = [
      int(np.flatnonzero(model.actuator_trnid[:, 0] == joint).item())
      for joint in body_joints
    ]
    self._torque_limit = torque_limit
    self._sonic_limits = torque_limit[self._motors].copy()
    self._sonic_ctrl = model.actuator_ctrlrange[self._actuators].copy()
    self._pose_limits = np.asarray(
      [reference[model.joint(joint).name] for joint in body_joints.tolist()]
    )
    self._pose_ctrl = np.column_stack((-self._pose_limits, self._pose_limits))

  def update(self, pose: bool) -> None:
    self._torque_limit[self._motors] = self._pose_limits if pose else self._sonic_limits
    self._model.actuator_ctrlrange[self._actuators] = (
      self._pose_ctrl if pose else self._sonic_ctrl
    )


def pack_g1_motion_sample(
  data: mujoco.MjData, joint_qpos: np.ndarray, joint_qvel: np.ndarray
) -> bytes:
  angular_vel = np.empty(3)
  mujoco.mju_rotVecQuat(angular_vel, data.qvel[3:6], data.qpos[3:7])
  return G1_MOTION_SAMPLE.pack(
    data.time,
    *data.qpos[:7],
    *data.qvel[:3],
    *angular_vel,
    *data.qpos[joint_qpos],
    *data.qvel[joint_qvel],
  )


class _ReplayPhysics:
  """Advance SONIC by one 50 Hz control interval per replay target."""

  def __init__(
    self, model: mujoco.MjModel, data: mujoco.MjData, body_joints: np.ndarray
  ) -> None:
    if tuple(model.joint(j).name for j in body_joints.tolist()) != G1_JOINTS:
      raise ValueError("Dataset replay requires the SONIC G1 joint order")
    self._data = data
    self._qpos = model.jnt_qposadr[body_joints]
    self._qvel = model.jnt_dofadr[body_joints]
    self._substeps = round(CONTROL_DT / model.opt.timestep)
    if self._substeps < 1 or not isclose(
      self._substeps * model.opt.timestep, CONTROL_DT
    ):
      raise ValueError("The SONIC time step must evenly divide the 20 ms replay frame")
    self.steps_left = 0
    self._target: np.ndarray | None = None

  def accept_target(self, packet: bytes) -> None:
    if self.steps_left or len(packet) != G1_TARGET.size:
      raise ValueError("Unexpected replay control packet")
    target = np.asarray(G1_TARGET.unpack(packet)).reshape(3, -1)
    if not np.isfinite(target).all():
      raise ValueError("Non-finite replay target")
    self._target = target
    self.steps_left = self._substeps

  def body_torques(self) -> np.ndarray:
    assert self._target is not None
    q, kp, kd = self._target
    return kp * (q - self._data.qpos[self._qpos]) - kd * self._data.qvel[self._qvel]

  def sample(self) -> bytes:
    return pack_g1_motion_sample(self._data, self._qpos, self._qvel)


class _ControllerSocket:
  def __init__(self, listener: socket.socket) -> None:
    self._listener = listener
    self._peer: socket.socket | None = None

  def receive(self, configured: bool) -> bytes | None:
    try:
      if self._peer is None:
        self._peer, _ = self._listener.accept()
        self._peer.setblocking(False)
      if configured:
        return receive_latest(self._peer)
      return self._peer.recv(8192)
    except BlockingIOError:
      return None
    except ConnectionError:
      return b""

  def send(self, packet: bytes) -> bool:
    assert self._peer is not None
    try:
      self._peer.send(packet)
    except (BlockingIOError, ConnectionError):
      return False
    return True

  def close(self) -> None:
    if self._peer is not None:
      self._peer.close()
      self._peer = None


def main() -> None:
  if SONIC_SIM_ADDRESS is None:
    raise RuntimeError("The live SONIC controller socket requires Linux")
  sys.path.insert(0, str(Path.cwd()))
  import tyro
  from gear_sonic.scripts import run_sim_loop
  from gear_sonic.utils.mujoco_sim import base_sim, simulator_factory

  config = tyro.cli(run_sim_loop.ArgsConfig, args=["--interface", "lo", *sys.argv[1:]])
  with (
    socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener,
    closing(_ControllerSocket(listener)) as controller,
  ):
    listener.bind(SONIC_SIM_ADDRESS)
    listener.listen(1)
    listener.setblocking(False)

    class PoseSimEnv(base_sim.DefaultEnv):
      def __init__(self, *env_args, **env_kwargs):
        super().__init__(*env_args, **env_kwargs)
        self._pose = False
        self._configured = False
        self._ground_contact = GroundContact(self.mj_model)
        self._support = None
        self._replay: _ReplayPhysics | None = None

      def _configure_controller(self, packet: bytes) -> None:
        profile = json.loads(packet)
        self._pose_inertials = PoseInertials(self.mj_model, profile["inertials"])
        self._pose_effort = PoseEffortLimits(
          self.mj_model,
          self.body_joint_index,
          self.torque_limit,
          profile["effort_limits"],
        )
        ankle_inertia = profile["ankle_inertia"]
        self._ankle_motors = [G1_JOINTS.index(name) for name in ankle_inertia]
        ankle_dofs = [self.mj_model.joint(name).dofadr.item() for name in ankle_inertia]
        # Scale the ankle PD torques by the nominal inertia ratio to match the
        # acceleration response in play. SONIC still applies its torque limits.
        self._ankle_inertia_ratio = self.mj_model.dof_M0[ankle_dofs] / list(
          ankle_inertia.values()
        )
        self._record_qpos = None
        record_joints = profile["record_joints"]
        if record_joints is not None:
          self._record_qpos = np.asarray(
            [self.mj_model.joint(name).qposadr.item() for name in record_joints]
          )
          self._record_qvel = np.asarray(
            [self.mj_model.joint(name).dofadr.item() for name in record_joints]
          )
        self._support = None
        replay_enabled = profile.get("replay", False)
        if type(replay_enabled) is not bool:
          raise ValueError("Restart the replay controller with the current code")
        replay = None
        if replay_enabled:
          if not self.use_floating_root_link:
            raise ValueError("Dataset replay requires SONIC's floating-base G1")
          replay = _ReplayPhysics(self.mj_model, self.mj_data, self.body_joint_index)
          if self.elastic_band:
            self.elastic_band.enable = False
            self.mj_data.xfrc_applied[self.band_attached_link] = 0.0
          self._ground_contact = GroundContact(self.mj_model)
          self._support = self._ground_contact.update(
            self.mj_data, bool(self.elastic_band and self.elastic_band.enable)
          )
        self._replay = replay
        # The controller opens DDS only after the simulator accepts its profile.
        self._configured = controller.send(bytes((bool(self.num_hand_dof),)))
        if self._configured and self._replay is not None:
          self._configured = self._send_replay_sample(self._replay)
        if not self._configured:
          self._close_controller()

      def _set_pose(self, pose: bool) -> None:
        if self._pose != pose:
          with self.viewer.lock() if self.viewer is not None else nullcontext():
            self._pose_effort.update(pose)
            self._pose_inertials.update(self.mj_data, pose)
          self._pose = pose

      def _begin_replay_pose(self, replay: _ReplayPhysics) -> None:
        if self._pose or replay.steps_left:
          raise ValueError("Replay is already in Pose or stepping")
        if self._support != PoseSupport.GROUNDED:
          raise ValueError("SMPL replay needs a stable stance")
        self._set_pose(True)
        if not self._send_replay_sample(replay):
          self._close_controller()

      def _send_replay_sample(self, replay: _ReplayPhysics) -> bool:
        assert self._support is not None
        return controller.send(bytes((self._support,)) + replay.sample())

      def _close_controller(self) -> None:
        self._set_pose(False)
        self._configured = False
        if self._replay is not None:
          # Leave the last replay frame visible until another controller connects.
          self._replay.steps_left = 0
        controller.close()

      def _read_controller(self) -> None:
        packet = controller.receive(self._configured)
        if packet is None:
          return
        if packet == b"":
          self._close_controller()
          return
        try:
          if not self._configured:
            self._configure_controller(packet)
          elif self._replay is not None:
            if packet == REPLAY_BEGIN_POSE:
              self._begin_replay_pose(self._replay)
            else:
              self._replay.accept_target(packet)
          elif packet in (b"\x00", b"\x01"):
            self._set_pose(packet == b"\x01")
        except (KeyError, TypeError, ValueError) as exc:
          print(f"[SuperMimic] Invalid controller packet ({exc})", flush=True)
          self._close_controller()

      def compute_body_torques(self):
        torques = (
          self._replay.body_torques()
          if self._replay is not None
          else super().compute_body_torques()
        )
        if self._pose:
          torques[self._ankle_motors] *= self._ankle_inertia_ratio
        return torques

      def sim_step(self):
        self._read_controller()
        if self._replay is not None:
          replay = self._replay
          if replay.steps_left:
            super().sim_step()
            replay.steps_left -= 1
            self._support = self._ground_contact.update(
              self.mj_data, bool(self.elastic_band and self.elastic_band.enable)
            )
            if self.fall:
              replay.steps_left = 0
              if not controller.send(REPLAY_FALL):
                self._close_controller()
            elif not replay.steps_left and not self._send_replay_sample(replay):
              self._close_controller()
          return
        super().sim_step()
        support = self._ground_contact.update(self.mj_data, self.elastic_band.enable)
        if not self._configured:
          return
        if self._record_qpos is None and support == self._support:
          return
        packet = bytes((support,))
        if self._record_qpos is not None:
          packet += pack_g1_motion_sample(
            self.mj_data, self._record_qpos, self._record_qvel
          )
        if controller.send(packet):
          self._support = support

    class PoseSimulator(base_sim.BaseSimulator):
      def close(self) -> None:
        # Report disconnection before SONIC waits for viewer cleanup.
        controller.close()
        super().close()

    base_sim.DefaultEnv = PoseSimEnv
    simulator_factory.BaseSimulator = PoseSimulator
    run_sim_loop.main(config)


if __name__ == "__main__":
  main()
