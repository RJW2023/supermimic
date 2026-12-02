"""Mode and pose messages shared by the SONIC publisher and G1 deployment."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

PICO_TOPIC = b"supermimic.pico.v1 "
PICO_TIMEOUT = 0.25
_HEADER = struct.Struct("!16sQB")
_STOP_PAYLOAD = b"\x01"  # Reserved in the OFF packet; POSE payloads are unchanged.


class PicoMode(IntEnum):
  OFF = 0
  PLANNER = 1
  POSE = 2


@dataclass(frozen=True)
class PicoMessage:
  session: bytes
  transition: int
  mode: PicoMode
  pose: bytes = b""
  stop_requested: bool = False

  def pack(self) -> bytes:
    payload = self.pose
    if self.mode == PicoMode.OFF and self.stop_requested:
      payload = _STOP_PAYLOAD
    return PICO_TOPIC + _HEADER.pack(self.session, self.transition, self.mode) + payload

  @classmethod
  def unpack(cls, packet: bytes) -> PicoMessage:
    offset = len(PICO_TOPIC)
    if not packet.startswith(PICO_TOPIC) or len(packet) < offset + _HEADER.size:
      raise ValueError("Invalid PICO message")
    session, transition, mode = _HEADER.unpack_from(packet, offset)
    payload = packet[offset + _HEADER.size :]
    if mode == PicoMode.OFF and payload == _STOP_PAYLOAD:
      return cls(session, transition, PicoMode.OFF, stop_requested=True)
    return cls(session, transition, PicoMode(mode), payload)


class PicoButtons:
  """Translate controller chords into OFF, PLANNER (idle), and POSE."""

  def __init__(self) -> None:
    self.mode = PicoMode.OFF
    self.stop_requested = False
    self._four_consumed = False
    self._ax_consumed = False
    self._ax_since: float | None = None

  def update(
    self, buttons: tuple[bool, bool, bool, bool], tracking: bool, now: float
  ) -> PicoMode:
    a, b, x, y = buttons
    ax = a and x
    four = all(buttons)
    if not any(buttons):
      self._four_consumed = False
    if not ax:
      self._ax_consumed = False
      self._ax_since = None

    if four and not self._four_consumed and (tracking or self.mode != PicoMode.OFF):
      self.stop_requested = self.mode != PicoMode.OFF
      self.mode = PicoMode.OFF if self.stop_requested else PicoMode.PLANNER
      self._four_consumed = True
      self._ax_consumed = True
    elif not tracking:
      self.mode = PicoMode.OFF
      self._ax_consumed = ax
      self._four_consumed |= four
    elif four:
      self._ax_consumed = True
    elif b or y:
      self._ax_since = None
    elif ax and not self._ax_consumed:
      if self._ax_since is None:
        self._ax_since = now
      # Give the four-button chord time to settle before accepting A + X.
      if now - self._ax_since >= 0.08:
        if self.mode != PicoMode.OFF:
          self.mode = (
            PicoMode.POSE if self.mode == PicoMode.PLANNER else PicoMode.PLANNER
          )
        self._ax_consumed = True
    return self.mode
