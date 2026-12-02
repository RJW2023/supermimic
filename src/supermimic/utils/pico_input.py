"""Nonblocking input for the managed SONIC PICO publisher."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import zmq

from supermimic.utils.pico_protocol import (
  PICO_TIMEOUT,
  PICO_TOPIC,
  PicoMessage,
  PicoMode,
)
from supermimic.utils.sonic_pose import (
  SonicPoseStream,
  SonicPoseWindow,
  decode_sonic_pose,
)


@dataclass(frozen=True)
class PicoControl:
  mode: PicoMode
  window: np.ndarray | None = None
  hands: tuple[np.ndarray, np.ndarray] | None = None
  pose_revision: int | None = None
  stop_requested: bool = False


class PicoReceiver:
  def __init__(self, endpoint: str, *, accept_sonic_pose: bool = False) -> None:
    self._window = SonicPoseWindow(PICO_TIMEOUT)
    self._sonic_stream: SonicPoseStream | None = None
    self._message: PicoMessage | None = None
    self._last_seen = 0.0
    self._observed_off = False
    self._clear_pose()
    self._socket = zmq.Context.instance().socket(zmq.SUB)
    self._socket.setsockopt(zmq.SUBSCRIBE, PICO_TOPIC)
    self._socket.setsockopt(zmq.CONFLATE, 1)
    self._socket.setsockopt(zmq.MAXMSGSIZE, 1024 * 1024)
    try:
      self._socket.connect(endpoint)
      if accept_sonic_pose:
        # With CONFLATE, subscribing to two topics on one socket can lose a filter.
        self._sonic_stream = SonicPoseStream(endpoint)
    except zmq.ZMQError:
      self.close()
      raise

  def close(self) -> None:
    self._socket.close(linger=0)
    if self._sonic_stream is not None:
      self._sonic_stream.close()

  @property
  def _raw_stream(self) -> SonicPoseStream | None:
    return self._sonic_stream if self._message is None else None

  @property
  def last_frame(self) -> int | None:
    stream = self._raw_stream
    return stream.last_frame if stream is not None else self._window.last_frame

  @property
  def pose_revision(self) -> tuple[bool, int]:
    stream = self._raw_stream
    return (
      (False, stream.pose_revision)
      if stream is not None
      else (True, self._window.generation)
    )

  def latest_window(self) -> np.ndarray | None:
    control = self.poll(allow_buffered_pose=True)
    # Once a managed session has been seen, its stop and mode transitions apply.
    stream = self._raw_stream
    return stream.latest_window() if stream is not None else control.window

  def poll(self, *, allow_buffered_pose: bool = False) -> PicoControl:
    try:
      packet = self._socket.recv(flags=zmq.NOBLOCK)
      message = PicoMessage.unpack(packet)
    except (zmq.Again, ValueError):
      message = None
    return self._update(
      message, time.monotonic(), allow_buffered_pose=allow_buffered_pose
    )

  def _update(
    self, message: PicoMessage | None, now: float, *, allow_buffered_pose: bool = False
  ) -> PicoControl:
    previous = self._message
    if (
      message is not None
      and previous is not None
      and previous.session == message.session
    ):
      if message.transition < previous.transition or (
        message.transition == previous.transition and message.mode != previous.mode
      ):
        message = None

    # Viser can spend longer than the heartbeat interval compiling a GPU step.
    # A new packet waiting in its socket can reinitialize the pose window.
    if now - self._last_seen > PICO_TIMEOUT and (
      not allow_buffered_pose or message is None
    ):
      self._observed_off = False
      self._clear_pose()

    pose = None
    if message is not None:
      if previous is None or message.session != previous.session:
        self._observed_off = False
        self._clear_pose()
      elif message.transition != previous.transition:
        self._clear_pose()
      self._message = message
      self._last_seen = now

      if message.mode == PicoMode.OFF:
        self._observed_off = True
      elif (
        message.mode == PicoMode.POSE
        and self._observed_off
        and message.pose
        and message.pose != self._pose_packet
      ):
        self._pose_packet = message.pose
        try:
          decoded = decode_sonic_pose(message.pose)
        except ValueError:
          pass
        else:
          frame = int(decoded.indices[-1])
          if frame > self._last_pose_index:
            self._last_pose_index = frame
            self._hands = decoded.hands
            pose = decoded

    if (
      self._message is None
      or not self._observed_off
      or self._message.mode == PicoMode.OFF
    ):
      stop_requested = (
        message is not None
        and message.stop_requested
        and previous is not None
        and message.session == previous.session
        and message.transition > previous.transition
      )
      return PicoControl(PicoMode.OFF, stop_requested=stop_requested)

    if self._message.mode == PicoMode.POSE:
      window = self._window.update(pose, now)
      if window is not None:
        self._pose_started = True
        return PicoControl(PicoMode.POSE, window, self._hands, self._window.generation)
      if self._pose_started:
        self._observed_off = False
        self._clear_pose()
        return PicoControl(PicoMode.OFF)
    return PicoControl(PicoMode.PLANNER)

  def _clear_pose(self) -> None:
    self._window.clear()
    self._pose_packet = b""
    self._last_pose_index = -1
    self._hands = None
    self._pose_started = False
