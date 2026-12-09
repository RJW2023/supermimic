"""Nonblocking input for the managed SONIC PICO publisher."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import zmq

from supermimic.representations import NUM_GOAL_FRAMES
from supermimic.utils.pico_protocol import (
  HAND_TRIGGER_TOPIC,
  PICO_TIMEOUT,
  PICO_TOPIC,
  PicoMessage,
  PicoMode,
)
from supermimic.utils.revo2_trigger_bridge import TriggerSample, decode_trigger_message
from supermimic.utils.sonic_pose import (
  SonicPoseStream,
  SonicPoseWindow,
  decode_sonic_pose,
  split_zmq_endpoints,
)


@dataclass(frozen=True)
class PicoControl:
  mode: PicoMode
  window: np.ndarray | None = None
  hands: tuple[np.ndarray, np.ndarray] | None = None
  pose_revision: int | None = None
  stop_requested: bool = False
  pose_frame: int | None = None
  pose_held: bool = False
  pose_age_ms: float | None = None
  triggers: tuple[float, float] | None = None
  trigger_age_ms: float | None = None


class PicoReceiver:
  def __init__(
    self,
    endpoint: str | Sequence[str],
    *,
    accept_sonic_pose: bool = False,
    subscribe_triggers: bool = False,
    include_wrist: bool = False,
  ) -> None:
    endpoints = split_zmq_endpoints(endpoint)
    self._endpoints = endpoints
    self._window = SonicPoseWindow(PICO_TIMEOUT, include_wrist=include_wrist)
    self._sonic_stream: SonicPoseStream | None = None
    self._trigger_socket: zmq.Socket | None = None
    self._message: PicoMessage | None = None
    self._observed_off = False
    self._last_triggers: tuple[float, float] | None = None
    self._last_trigger_time: float | None = None
    self._clear_pose()
    self._socket = zmq.Context.instance().socket(zmq.SUB)
    self._socket.setsockopt(zmq.SUBSCRIBE, PICO_TOPIC)
    self._socket.setsockopt(zmq.CONFLATE, 1)
    self._socket.setsockopt(zmq.MAXMSGSIZE, 1024 * 1024)
    try:
      for ep in endpoints:
        self._socket.connect(ep)
      if accept_sonic_pose:
        # With CONFLATE, subscribing to two topics on one socket can lose a filter.
        self._sonic_stream = SonicPoseStream(endpoints, include_wrist=include_wrist)
      if subscribe_triggers:
        trigger_sock = zmq.Context.instance().socket(zmq.SUB)
        trigger_sock.setsockopt(zmq.SUBSCRIBE, HAND_TRIGGER_TOPIC)
        trigger_sock.setsockopt(zmq.CONFLATE, 1)
        trigger_sock.setsockopt(zmq.MAXMSGSIZE, 65536)
        for ep in endpoints:
          trigger_sock.connect(ep)
        self._trigger_socket = trigger_sock
    except zmq.ZMQError:
      self.close()
      raise

  @property
  def connected(self) -> bool:
    """True once at least one valid managed PICO heartbeat has been received."""
    return self._message is not None

  def close(self) -> None:
    self._socket.close(linger=0)
    if self._sonic_stream is not None:
      self._sonic_stream.close()
    if self._trigger_socket is not None:
      self._trigger_socket.close(linger=0)
      self._trigger_socket = None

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
      else (True, self._pose_revision)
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
    trigger_sample: TriggerSample | None = None
    if self._trigger_socket is not None:
      try:
        trigger_packet = self._trigger_socket.recv(flags=zmq.NOBLOCK)
      except zmq.Again:
        trigger_packet = None
      if trigger_packet is not None:
        trigger_sample = decode_trigger_message(trigger_packet)
    return self._update(
      message,
      time.monotonic(),
      allow_buffered_pose=allow_buffered_pose,
      trigger_sample=trigger_sample,
    )

  def _update(
    self,
    message: PicoMessage | None,
    now: float,
    *,
    allow_buffered_pose: bool = False,
    trigger_sample: TriggerSample | None = None,
  ) -> PicoControl:
    del allow_buffered_pose
    if trigger_sample is not None:
      self._last_triggers = (trigger_sample.left, trigger_sample.right)
      self._last_trigger_time = now
    trigger_age_ms = (
      None
      if self._last_trigger_time is None
      else max(0.0, (now - self._last_trigger_time) * 1000.0)
    )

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

    # SONIC-aligned timeout handling: once active in PLANNER or POSE, never
    # auto-drop to OFF (damping) on transient network/tracking jitter.
    pose = None
    if message is not None:
      if previous is None or message.session != previous.session:
        self._observed_off = False
        self._clear_pose()
      elif message.transition != previous.transition:
        self._clear_pose()
      self._message = message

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
            self._last_pose_time = now
            self._last_pose_frame = frame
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
      return PicoControl(
        PicoMode.OFF,
        stop_requested=stop_requested,
        triggers=self._last_triggers,
        trigger_age_ms=trigger_age_ms,
      )

    if self._message.mode == PicoMode.POSE:
      window = self._window.update(pose, now)
      pose_age_ms = (
        None
        if self._last_pose_time is None
        else max(0.0, (now - self._last_pose_time) * 1000.0)
      )
      if window is not None:
        self._pose_started = True
        self._pose_revision = self._window.generation
        self._last_pose_window = window.copy()
        return PicoControl(
          PicoMode.POSE,
          window,
          self._hands,
          self._pose_revision,
          pose_frame=self._last_pose_frame,
          pose_held=False,
          pose_age_ms=pose_age_ms,
          triggers=self._last_triggers,
          trigger_age_ms=trigger_age_ms,
        )
      if self._pose_started and self._last_pose_window is not None:
        # Match SONIC STREAMED_MOTION: hold the last pose frame while waiting
        # for following motion instead of dropping into OFF damping.
        held = np.repeat(self._last_pose_window[-1:], NUM_GOAL_FRAMES, axis=0)
        return PicoControl(
          PicoMode.POSE,
          held,
          self._hands,
          self._pose_revision,
          pose_frame=self._last_pose_frame,
          pose_held=True,
          pose_age_ms=pose_age_ms,
          triggers=self._last_triggers,
          trigger_age_ms=trigger_age_ms,
        )
    return PicoControl(
      PicoMode.PLANNER,
      triggers=self._last_triggers,
      trigger_age_ms=trigger_age_ms,
    )

  def _clear_pose(self) -> None:
    self._window.clear()
    self._pose_packet = b""
    self._last_pose_index = -1
    self._last_pose_frame: int | None = None
    self._last_pose_time: float | None = None
    self._hands = None
    self._pose_started = False
    self._pose_revision = self._window.generation
    self._last_pose_window: np.ndarray | None = None
