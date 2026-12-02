"""Run G1 DDS in SONIC's Python environment and exchange samples over a socketpair."""

from __future__ import annotations

import argparse
import select
import signal
import socket
import struct
import sys
import time
from pathlib import Path

G1_JOINTS = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
NUM_MOTORS = len(G1_JOINTS)
CONTROL_DT = 0.02
G1_STATE = struct.Struct(f"<d{7 + 2 * NUM_MOTORS}f")
G1_STATE_REAL = struct.Struct(f"<d{7 + 2 * NUM_MOTORS}fI")
G1_TARGET = struct.Struct(f"<{3 * NUM_MOTORS}f")
G1_HANDS = struct.Struct("<14f")
G1_STOP = b"\0"
# Simulation startup messages carry a hand command followed by optional body targets.
G1_INIT_OPEN = b"\x01"
G1_INIT_CLOSE = b"\x02"
G1_ACQUIRE = b"\x03"
STATE_TIMEOUT = 0.10
SONIC_INIT_STATE_TIMEOUT = 0.50
COMMAND_TIMEOUT = 0.25
REAL_STATE_INTERVAL = 0.005  # Poll latest KeepLast(1) LowState at 200 Hz (~1 ms lag).
REAL_CMD_INTERVAL = 0.01  # Re-publish real-robot LowCmd keepalive at 100 Hz.
_RELEASE_TIMEOUT = 10.0
_RELEASE_POLL_INTERVAL = 0.5

# Midpoints of the Unitree hand limits in SONIC dex3_hands.hpp.
_INIT_HANDS_CLOSED = (
  (0.0, 0.163, 0.875, -0.785, -0.875, -0.785, -0.875),
  (0.0, -0.154, -0.875, 0.785, 0.875, 0.785, 0.875),
)


def receive_latest(channel: socket.socket) -> bytes | None:
  latest = None
  while True:
    try:
      latest = channel.recv(4096)
    except BlockingIOError:
      return latest
    if not latest:
      return b""


class G1Dds:
  def __init__(self, channel: socket.socket, interface: str, real: bool, dex3: bool):
    from unitree_sdk2py.core.channel import (
      ChannelFactoryInitialize,
      ChannelPublisher,
      ChannelSubscriber,
    )
    from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
    from unitree_sdk2py.utils.crc import CRC

    ChannelFactoryInitialize(0, interface)
    self._channel = channel
    self._real = real
    self._crc = CRC()
    self._state: tuple[float, int] | None = None
    self._last_written: tuple[bytes, int] | None = None
    self._switcher = None
    if real:
      from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import (
        MotionSwitcherClient,
      )

      self._switcher = MotionSwitcherClient()
      self._switcher.SetTimeout(5.0)
      self._switcher.Init()
    self._cmd = unitree_hg_msg_dds__LowCmd_()
    self._writer = ChannelPublisher("rt/lowcmd", LowCmd_)
    self._writer.Init()
    self._reader = None
    self._state_topic = None
    self._state_reader = None
    self._invalid_sample_type = None
    if real:
      # Avoid Python Listener callbacks on the 1 kHz real-robot LowState stream:
      # CycloneDDS keeps only the newest sample in C memory (KeepLast(1)) while
      # the main loop polls it without GIL contention or FIFO backlog.
      from cyclonedds.core import Policy, Qos
      from cyclonedds.sub import DataReader, InvalidSample
      from cyclonedds.topic import Topic
      from unitree_sdk2py.core.channel import ChannelFactory

      participant = ChannelFactory()._ChannelFactory__participant
      self._state_topic = Topic(participant, "rt/lowstate", LowState_)
      self._state_reader = DataReader(
        participant, self._state_topic, Qos(Policy.History.KeepLast(1))
      )
      self._invalid_sample_type = InvalidSample
    else:
      self._reader = ChannelSubscriber("rt/lowstate", LowState_)
      self._reader.Init(self._on_state, 1)
    self._hands = []
    self._hand_readers = []
    self._hand_q: list[tuple[float, ...] | None] = [None, None]
    if dex3:
      sys.path.insert(0, str(Path.cwd() / "decoupled_wbc"))
      from control.envs.g1.utils.command_sender import HandCommandSender

      self._hands = [HandCommandSender(is_left=True), HandCommandSender(is_left=False)]
      if not real:
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_

        for index, side in enumerate(("left", "right")):
          reader = ChannelSubscriber(f"rt/dex3/{side}/state", HandState_)
          reader.Init(lambda msg, index=index: self._on_hand_state(index, msg), 1)
          self._hand_readers.append(reader)

  def _forward_state(self, now: float, message) -> None:
    motors = message.motor_state[:NUM_MOTORS]
    self._state = (now, message.mode_machine)
    values = (
      now,
      *message.imu_state.quaternion,
      *message.imu_state.gyroscope,
      *(motor.q for motor in motors),
      *(motor.dq for motor in motors),
    )
    if self._real and hasattr(message, "tick"):
      payload = G1_STATE_REAL.pack(*values, int(message.tick) & 0xFFFFFFFF)
    else:
      payload = G1_STATE.pack(*values)
    try:
      self._channel.send(payload)
    except (BlockingIOError, BrokenPipeError, ConnectionResetError):
      pass

  def _on_state(self, message) -> None:
    now = time.monotonic()
    if self._real:
      if self._state is not None and now - self._state[0] < REAL_STATE_INTERVAL:
        return
      if message.crc != self._crc.Crc(message):
        return
    self._forward_state(now, message)

  def poll_state(self, now: float) -> bool:
    """Drain the KeepLast(1) LowState reader and forward the newest valid sample."""
    if self._state_reader is None:
      return False
    samples = self._state_reader.take(16)
    if not samples:
      return False
    invalid = self._invalid_sample_type
    message = None
    for sample in reversed(samples):
      if invalid is None or not isinstance(sample, invalid):
        message = sample
        break
    if message is None:
      return False
    if self._real and message.crc != self._crc.Crc(message):
      return False
    self._forward_state(now, message)
    return True

  def _on_hand_state(self, index: int, message) -> None:
    if len(message.motor_state) == 7:
      self._hand_q[index] = tuple(motor.q for motor in message.motor_state)

  @property
  def has_state(self) -> bool:
    return self._state is not None

  def fresh(self, now: float, timeout: float = STATE_TIMEOUT) -> bool:
    return self._state is not None and now - self._state[0] <= timeout

  def acquire(self) -> None:
    if not self._real:
      return
    assert self._switcher is not None
    deadline = time.monotonic() + _RELEASE_TIMEOUT
    code, mode = self._switcher.CheckMode()
    if code != 0 or mode is None:
      raise RuntimeError(f"G1 motion mode query failed ({code})")
    while mode.get("name"):
      code, _ = self._switcher.ReleaseMode()
      if code != 0:
        raise RuntimeError(f"G1 motion mode release failed ({code})")
      time.sleep(_RELEASE_POLL_INTERVAL)
      code, mode = self._switcher.CheckMode()
      if code != 0 or mode is None:
        raise RuntimeError(f"G1 motion mode query failed ({code})")
      if not mode.get("name"):
        break
      if time.monotonic() >= deadline:
        raise RuntimeError(
          f"G1 has not released its previous motion mode ({mode.get('name')})"
        )

  def write(self, packet: bytes, send_hands: bool) -> None:
    assert self._state is not None
    motor_packet = packet[: G1_TARGET.size]
    cache_key = (motor_packet, self._state[1])
    if cache_key == self._last_written:
      self._writer.Write(self._cmd)
    else:
      targets = G1_TARGET.unpack_from(motor_packet)
      self._write_motors(
        targets[:NUM_MOTORS],
        targets[NUM_MOTORS : 2 * NUM_MOTORS],
        targets[2 * NUM_MOTORS :],
      )
      self._last_written = cache_key
    if send_hands and self._hands and len(packet) == G1_TARGET.size + G1_HANDS.size:
      left_right = G1_HANDS.unpack_from(packet, G1_TARGET.size)
      for sender, hand in zip(
        self._hands, (left_right[:7], left_right[7:]), strict=True
      ):
        sender.send_command(hand)

  def _write_motors(
    self, positions: tuple[float, ...], kp: tuple[float, ...], kd: tuple[float, ...]
  ) -> None:
    assert self._state is not None
    self._cmd.mode_pr = 0
    self._cmd.mode_machine = self._state[1]
    for motor, q, stiffness, damping in zip(
      self._cmd.motor_cmd[:NUM_MOTORS], positions, kp, kd, strict=True
    ):
      motor.mode = 1
      motor.q = q
      motor.dq = 0.0
      motor.tau = 0.0
      motor.kp = stiffness
      motor.kd = damping
    self._cmd.crc = self._crc.Crc(self._cmd)
    self._writer.Write(self._cmd)

  def write_init_hands(self, closed: bool) -> None:
    for index, sender in enumerate(self._hands):
      target = _INIT_HANDS_CLOSED[index] if closed else (0.0,) * 7
      measured = self._hand_q[index]
      for i, (motor, q) in enumerate(zip(sender.cmd.motor_cmd, target, strict=True)):
        if measured is not None:
          q = min(measured[i] + 0.25, max(measured[i] - 0.25, q))
        motor.mode = 0x10 | i
        motor.q = q
        motor.dq = 0.0
        motor.tau = 0.0
        motor.kp = 1.5
        motor.kd = 0.1
      sender.cmd_pub.Write(sender.cmd)

  def damp(self) -> None:
    # Match SONIC's stop command: zero position gain and damping.
    self._last_written = None
    zero = (0.0,) * NUM_MOTORS
    self._write_motors(zero, zero, (8.0,) * NUM_MOTORS)

  def close(self) -> None:
    if self._reader is not None:
      self._reader.Close()
    self._state_reader = None
    self._state_topic = None
    self._writer.Close()
    for reader in self._hand_readers:
      reader.Close()
    for hand in self._hands:
      hand.cmd_pub.Close()


def run(channel: socket.socket, interface: str, real: bool, dex3: bool) -> None:
  channel.setblocking(False)
  running = True

  def stop(*_):
    nonlocal running
    running = False

  signal.signal(signal.SIGTERM, stop)
  signal.signal(signal.SIGINT, stop)
  robot = G1Dds(channel, interface, real, dex3)
  acquired = False
  controlled = False
  needs_stop = False
  pending = None
  init_hands = None
  last_command = 0.0
  next_state_poll = 0.0
  next_cmd_write = 0.0
  try:
    while running:
      now = time.monotonic()
      if real and now >= next_state_poll:
        if robot.poll_state(now):
          next_state_poll = now + REAL_STATE_INTERVAL
        else:
          next_state_poll = now + 0.001
      try:
        packet = receive_latest(channel)
      except ConnectionError:
        break
      if packet == b"":
        break
      if packet == G1_ACQUIRE:
        pending = None
        init_hands = None
        needs_stop = False
        if not acquired:
          robot.acquire()
          acquired = True
        if real:
          now = time.monotonic()
          robot.poll_state(now)
          next_state_poll = now + REAL_STATE_INTERVAL
        try:
          channel.send(G1_ACQUIRE)
        except (BlockingIOError, BrokenPipeError, ConnectionResetError):
          break
        continue
      new_command = False
      if packet == G1_STOP:
        pending = None
        init_hands = None
        needs_stop = False
      elif packet is not None:
        init_hands = None
        if (
          not real
          and len(packet) in (1, 1 + G1_TARGET.size)
          and packet[:1] in (G1_INIT_OPEN, G1_INIT_CLOSE)
        ):
          init_hands, packet = packet[:1], packet[1:]
        if packet and len(packet) not in (
          G1_TARGET.size,
          G1_TARGET.size + G1_HANDS.size,
        ):
          raise ValueError("Malformed G1 command")
        pending = packet or None
        last_command = now
        new_command = pending is not None

      state_timeout = (
        SONIC_INIT_STATE_TIMEOUT if init_hands is not None else STATE_TIMEOUT
      )
      if (
        pending is None
        or now - last_command > COMMAND_TIMEOUT
        or not robot.fresh(now, state_timeout)
      ):
        if controlled:
          robot.damp()
          controlled = False
          acquired = False
        needs_stop |= pending is not None
      elif not needs_stop:
        if not controlled:
          if not acquired:
            robot.acquire()
            acquired = True
            controlled = True
            if real:
              # Re-read the latest state & command after the SDK's motion-mode handshake.
              now = time.monotonic()
              robot.poll_state(now)
              next_state_poll = now + REAL_STATE_INTERVAL
              next_cmd_write = 0.0
              continue
          else:
            controlled = True
            next_cmd_write = 0.0
        if not real or new_command or now >= next_cmd_write:
          robot.write(pending, send_hands=packet is not None)
          if real:
            next_cmd_write = now + REAL_CMD_INTERVAL
      if init_hands is not None and now - last_command <= COMMAND_TIMEOUT:
        robot.write_init_hands(closed=init_hands == G1_INIT_CLOSE)
      if real:
        next_wake = next_state_poll
        if controlled and pending is not None and not needs_stop:
          next_wake = min(next_wake, next_cmd_write)
        wait = max(0.0, next_wake - time.monotonic())
        if wait > 0.0:
          try:
            select.select([channel], [], [], wait)
          except (InterruptedError, OSError):
            pass
      else:
        time.sleep(max(0.0, now + 0.002 - time.monotonic()))
  finally:
    try:
      if (controlled or acquired) and robot.has_state:
        robot.damp()
    finally:
      robot.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--fd", type=int, required=True)
  parser.add_argument("--interface", required=True)
  parser.add_argument("--real", action="store_true")
  parser.add_argument("--dex3", action="store_true")
  args = parser.parse_args()
  with socket.socket(fileno=args.fd) as channel:
    run(channel, args.interface, args.real, args.dex3)


if __name__ == "__main__":
  main()
