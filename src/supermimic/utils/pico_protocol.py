"""Mode and pose messages shared by the SONIC publisher and G1 deployment."""

from __future__ import annotations

import json
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

PICO_TOPIC = b"supermimic.pico.v1 "
HAND_TRIGGER_TOPIC = b"hand_trigger"
HAND_TRIGGER_HEADER_SIZE = 1280
PICO_TIMEOUT = 0.25
_HEADER = struct.Struct("!16sQB")
_STOP_PAYLOAD = b"\x01"  # Reserved in the OFF packet; POSE payloads are unchanged.
_HAND_TRIGGER_HEADER = json.dumps(
  {
    "v": 1,
    "endian": "le",
    "count": 1,
    "fields": [
      {"name": "left_trigger", "dtype": "f32", "shape": [1]},
      {"name": "right_trigger", "dtype": "f32", "shape": [1]},
    ],
  },
  separators=(",", ":"),
).encode("utf-8").ljust(HAND_TRIGGER_HEADER_SIZE, b"\x00")


def split_zmq_endpoints(endpoint: str | Sequence[str]) -> tuple[str, ...]:
  """Parse a single ZMQ endpoint, comma-separated endpoints, or sequence of endpoints."""
  raw = endpoint.split(",") if isinstance(endpoint, str) else endpoint
  endpoints: list[str] = []
  for item in raw:
    for part in str(item).split(","):
      cleaned = part.strip()
      if cleaned and cleaned not in endpoints:
        endpoints.append(cleaned)
  if not endpoints:
    raise ValueError("At least one non-empty ZMQ endpoint is required")
  return tuple(endpoints)


def build_hand_trigger_message(left_trigger: float, right_trigger: float) -> bytes:
  """Build SONIC's ``hand_trigger`` ZMQ packet for BrainCo Revo2 hands."""
  payload = struct.pack("<ff", float(left_trigger), float(right_trigger))
  return HAND_TRIGGER_TOPIC + _HAND_TRIGGER_HEADER + payload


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
  """Translate controller chords into OFF, PLANNER (idle), and POSE (SONIC-aligned).

  Matches GEAR-SONIC ``pico_manager_thread_server.py`` rising-edge logic without
  the VR_3PT / PLANNER_FROZEN_UPPER_BODY / POSE_PAUSE modes:
  - OFF + rising edge of A+B+X+Y -> PLANNER (idle)
  - PLANNER / POSE + rising edge of A+B+X+Y -> OFF (stop_requested=True, exit)
  - PLANNER <-> POSE on rising edge of A+X
  - Never auto-drops to OFF on tracking blips.
  """

  def __init__(self) -> None:
    self.mode = PicoMode.OFF
    self.stop_requested = False
    self._prev_ax = False
    self._prev_four = False

  def update(
    self,
    buttons: tuple[bool, bool, bool, bool],
    tracking: bool = True,
    now: float = 0.0,
  ) -> PicoMode:
    del tracking, now
    a, b, x, y = buttons
    ax = a and x
    four = a and b and x and y
    new_mode = self.mode

    if self.mode == PicoMode.OFF:
      if four and not self._prev_four:
        new_mode = PicoMode.PLANNER
        self.stop_requested = False
    elif self.mode == PicoMode.PLANNER:
      if four and not self._prev_four:
        new_mode = PicoMode.OFF
        self.stop_requested = True
      elif ax and not self._prev_ax:
        new_mode = PicoMode.POSE
    elif self.mode == PicoMode.POSE:
      if four and not self._prev_four:
        new_mode = PicoMode.OFF
        self.stop_requested = True
      elif ax and not self._prev_ax:
        new_mode = PicoMode.PLANNER

    self.mode = new_mode
    self._prev_ax = ax
    self._prev_four = four
    return self.mode
