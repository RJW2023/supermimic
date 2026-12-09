"""Control a pair of BrainCo Revo2 hands from raw PICO trigger ZMQ messages.

Matches GEAR-SONIC's ``revo2_trigger_bridge.py`` protocol and safety behavior:

* Subscribes to ``pose`` and ``hand_trigger`` on the PICO ZMQ PUB endpoint.
* Extracts ``left_trigger`` and ``right_trigger`` (``[0.0, 1.0]``) and sends
  normalized Modbus commands to the corresponding Revo2 hand (all 6 motors move
  together: ``[close_position] * 6`` when closed, ``[0] * 6`` when open).
* Applies hysteresis (default ``close >= 0.55``, ``open <= 0.45``) and only
  writes to Modbus when a hand's state changes.
* Verifies both hands on startup and commands both open before touching
  ``--ready-file``; re-opens both hands on trigger-stream timeout (default
  ``0.25 s``) and during orderly shutdown.
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import math
import os
import signal
import stat
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from supermimic.utils.pico_protocol import (
  HAND_TRIGGER_HEADER_SIZE,
  HAND_TRIGGER_TOPIC,
  split_zmq_endpoints,
)

HEADER_SIZE = HAND_TRIGGER_HEADER_SIZE
TOPICS = (b"pose", HAND_TRIGGER_TOPIC)
DTYPE_FORMATS = {
  "f32": "f",
  "f64": "d",
  "i8": "b",
  "u8": "B",
  "i16": "h",
  "i32": "i",
  "i64": "q",
  "bool": "?",
}


@dataclass(frozen=True)
class TriggerSample:
  left: float
  right: float


def _field_element_count(shape: list[int]) -> int:
  return math.prod(shape) if shape else 0


def decode_trigger_message(message: bytes) -> TriggerSample | None:
  """Decode raw trigger values from a packed ``pose`` or ``hand_trigger`` message."""
  topic = next((candidate for candidate in TOPICS if message.startswith(candidate)), None)
  if topic is None:
    return None

  packed = memoryview(message)[len(topic) :]
  if len(packed) < HEADER_SIZE:
    return None

  raw_header = bytes(packed[:HEADER_SIZE]).split(b"\0", 1)[0]
  try:
    header = json.loads(raw_header.decode("utf-8"))
  except (UnicodeDecodeError, json.JSONDecodeError):
    return None
  if not isinstance(header, dict):
    return None

  endian = "<" if header.get("endian", "le") == "le" else ">"
  payload = packed[HEADER_SIZE:]
  offset = 0
  triggers: dict[str, float] = {}

  fields = header.get("fields", [])
  if not isinstance(fields, list):
    return None
  for field in fields:
    if not isinstance(field, dict):
      return None
    dtype = field.get("dtype")
    fmt = DTYPE_FORMATS.get(dtype)
    if fmt is None:
      return None
    shape = field.get("shape", [])
    if not isinstance(shape, list) or any(
      type(size) is not int or size < 0 for size in shape
    ):
      return None
    element_count = _field_element_count(shape)
    field_size = struct.calcsize(fmt) * element_count
    if offset + field_size > len(payload):
      return None

    name = field.get("name")
    if name in ("left_trigger", "right_trigger") and element_count >= 1:
      triggers[name] = float(struct.unpack_from(endian + fmt, payload, offset)[0])
    offset += field_size

  if "left_trigger" not in triggers or "right_trigger" not in triggers:
    return None
  left = triggers["left_trigger"]
  right = triggers["right_trigger"]
  if not math.isfinite(left) or not math.isfinite(right):
    return None
  return TriggerSample(
    left=max(0.0, min(1.0, left)),
    right=max(0.0, min(1.0, right)),
  )


def trigger_requests_close(
  value: float,
  currently_closed: bool,
  close_threshold: float,
  open_threshold: float,
) -> bool:
  """Apply hysteresis to an analog trigger without delaying release-to-open."""
  if currently_closed:
    return value > open_threshold
  return value >= close_threshold


def parse_device_id(value: str) -> int | None:
  if value.lower() == "auto":
    return None
  try:
    device_id = int(value, 0)
  except ValueError as error:
    raise argparse.ArgumentTypeError("device ID must be auto or an integer") from error
  if not 1 <= device_id <= 247:
    raise argparse.ArgumentTypeError("device ID must be in [1, 247]")
  return device_id


def validate_revo2_ports(left_port: str, right_port: str) -> None:
  """Ensure both BrainCo Revo2 serial devices are distinct, readable, and writable."""
  if left_port == right_port or os.path.realpath(left_port) == os.path.realpath(
    right_port
  ):
    raise RuntimeError(
      f"Left and right Revo2 serial ports must be different: {left_port!r}, {right_port!r}"
    )
  for label, device in (("left", left_port), ("right", right_port)):
    try:
      mode = os.stat(device).st_mode
    except OSError as exc:
      raise RuntimeError(
        f"Revo2 {label} serial device is missing: {device}"
      ) from exc
    if not stat.S_ISCHR(mode) or not os.access(device, os.R_OK | os.W_OK):
      raise RuntimeError(
        f"Revo2 {label} serial device is not readable/writable: {device}. "
        "Check USB connection and dialout group permissions."
      )


class Revo2HandController:
  def __init__(
    self,
    sdk: Any,
    left_port: str,
    right_port: str,
    left_id: int | None,
    right_id: int | None,
    baudrate: int,
    speed: int,
    close_position: int,
  ) -> None:
    self.sdk = sdk
    self.left_port = left_port
    self.right_port = right_port
    self.left_id = left_id
    self.right_id = right_id
    self.baudrate = baudrate
    self.speeds = [speed] * 6
    self.open_positions = [0] * 6
    self.closed_positions = [close_position] * 6
    self.left_client: Any | None = None
    self.right_client: Any | None = None
    self.left_verified = False
    self.right_verified = False
    self.left_closed = False
    self.right_closed = False

  async def connect(self) -> None:
    connections = await asyncio.gather(
      self._open_hand("left", self.left_port, self.left_id),
      self._open_hand("right", self.right_port, self.right_id),
      return_exceptions=True,
    )
    errors = []
    if isinstance(connections[0], BaseException):
      errors.append(str(connections[0]))
    else:
      self.left_client, self.left_id = connections[0]
    if isinstance(connections[1], BaseException):
      errors.append(str(connections[1]))
    else:
      self.right_client, self.right_id = connections[1]
    if errors:
      raise RuntimeError("; ".join(errors))

    assert self.left_client is not None and self.right_client is not None
    info_results = await asyncio.gather(
      self.left_client.get_device_info(self.left_id),
      self.right_client.get_device_info(self.right_id),
      return_exceptions=True,
    )
    left_info, right_info = info_results
    self.left_verified = not isinstance(left_info, BaseException) and bool(left_info)
    self.right_verified = not isinstance(right_info, BaseException) and bool(right_info)
    identity_errors = []
    if not self.left_verified:
      assert self.left_id is not None
      identity_errors.append(
        self._identity_error("left", self.left_port, self.left_id, left_info)
      )
    if not self.right_verified:
      assert self.right_id is not None
      identity_errors.append(
        self._identity_error("right", self.right_port, self.right_id, right_info)
      )
    if identity_errors:
      raise RuntimeError("; ".join(identity_errors))
    print(f"[Revo2] Left hand: {left_info.description}", flush=True)
    print(f"[Revo2] Right hand: {right_info.description}", flush=True)

    await asyncio.gather(
      self.left_client.set_finger_unit_mode(
        self.left_id, self.sdk.FingerUnitMode.Normalized
      ),
      self.right_client.set_finger_unit_mode(
        self.right_id, self.sdk.FingerUnitMode.Normalized
      ),
    )
    await self.set_closed(False, False, force=True)

  async def _open_hand(
    self, label: str, port: str, configured_id: int | None
  ) -> tuple[Any, int]:
    if configured_id is None:
      try:
        protocol, detected_port, detected_baudrate, detected_id = (
          await self.sdk.auto_detect_modbus_revo2(port, True)
        )
      except Exception as error:
        raise RuntimeError(
          f"{label} Revo2 auto-detection failed on {port}: {error}. "
          "Check hand power, serial cable, and host device mapping"
        ) from error

      modbus_protocol = getattr(
        getattr(self.sdk, "StarkProtocolType", None), "Modbus", protocol
      )
      if protocol != modbus_protocol:
        raise RuntimeError(
          f"{label} Revo2 on {port} reported a non-Modbus protocol: {protocol}"
        )
      client = await self.sdk.modbus_open(detected_port, detected_baudrate)
      if not client:
        raise RuntimeError(
          f"failed to open detected {label} Revo2 serial port {detected_port}"
        )
      detected_id = int(detected_id)
      print(
        f"[Revo2] Auto-detected {label}: port={detected_port}, "
        f"id=0x{detected_id:02x}, baud={detected_baudrate}",
        flush=True,
      )
      return client, detected_id

    client = await self.sdk.modbus_open(port, self._baudrate_enum(self.baudrate))
    if not client:
      raise RuntimeError(f"failed to open {label} Revo2 serial port {port}")
    return client, configured_id

  @staticmethod
  def _identity_error(label: str, port: str, device_id: int, result: Any) -> str:
    detail = str(result) if isinstance(result, BaseException) else "no response"
    return (
      f"{label} Revo2 did not respond on {port} at ID 0x{device_id:02x}: "
      f"{detail}. Use --revo2-{label}-id auto or the hand's configured ID"
    )

  def _baudrate_enum(self, value: int) -> Any:
    if hasattr(self.sdk.Baudrate, "from_int"):
      return self.sdk.Baudrate.from_int(value)
    names = {
      115200: "Baud115200",
      460800: "Baud460800",
      1000000: "Baud1Mbps",
      2000000: "Baud2Mbps",
      3000000: "Baud3Mbps",
      5000000: "Baud5Mbps",
    }
    name = names.get(value)
    if name is None or not hasattr(self.sdk.Baudrate, name):
      raise ValueError(f"unsupported Revo2 baud rate: {value}")
    return getattr(self.sdk.Baudrate, name)

  async def set_closed(self, left: bool, right: bool, force: bool = False) -> None:
    if (
      self.left_client is None
      or self.right_client is None
      or self.left_id is None
      or self.right_id is None
    ):
      raise RuntimeError("Revo2 hands are not connected")
    commands = []
    labels = []
    if force or left != self.left_closed:
      commands.append(
        self.left_client.set_finger_positions_and_speeds(
          self.left_id,
          self.closed_positions if left else self.open_positions,
          self.speeds,
        )
      )
      labels.append(f"left={'closed' if left else 'open'}")
    if force or right != self.right_closed:
      commands.append(
        self.right_client.set_finger_positions_and_speeds(
          self.right_id,
          self.closed_positions if right else self.open_positions,
          self.speeds,
        )
      )
      labels.append(f"right={'closed' if right else 'open'}")
    if commands:
      await asyncio.gather(*commands)
      self.left_closed = left
      self.right_closed = right
      print(f"[Revo2] {', '.join(labels)}", flush=True)

  async def shutdown(self) -> None:
    open_commands = []
    if self.left_client and self.left_id is not None and self.left_verified:
      open_commands.append(
        self.left_client.set_finger_positions_and_speeds(
          self.left_id, self.open_positions, self.speeds
        )
      )
    if self.right_client and self.right_id is not None and self.right_verified:
      open_commands.append(
        self.right_client.set_finger_positions_and_speeds(
          self.right_id, self.open_positions, self.speeds
        )
      )
    if open_commands:
      results = await asyncio.gather(*open_commands, return_exceptions=True)
      for result in results:
        if isinstance(result, BaseException):
          print(
            f"[Revo2] WARNING: failed to open a hand during shutdown: {result}",
            flush=True,
          )
    await asyncio.gather(
      self._close_client(self.left_client),
      self._close_client(self.right_client),
      return_exceptions=True,
    )
    self.left_client = None
    self.right_client = None
    self.left_verified = False
    self.right_verified = False

  async def _close_client(self, client: Any | None) -> None:
    if client is None:
      return
    result = self.sdk.modbus_close(client)
    if inspect.isawaitable(result):
      await result


def load_sdk() -> Any:
  try:
    from bc_stark_sdk import main_mod as sdk
  except ImportError as error:
    raise RuntimeError(
      "bc-stark-sdk is unavailable in this Python environment. "
      "Install bc-stark-sdk==2.0.2 on the G1 (e.g. deploy/install-g1 --with-revo2)."
    ) from error
  sdk.init_logging()
  return sdk


async def run_bridge(
  args: argparse.Namespace,
  *,
  sdk: Any | None = None,
  stop_event: asyncio.Event | None = None,
) -> None:
  try:
    import zmq
    import zmq.asyncio
  except ImportError as error:
    raise RuntimeError("pyzmq is required for the Revo2 trigger bridge") from error

  endpoint = args.zmq_endpoint or f"tcp://{args.zmq_host}:{args.zmq_port}"
  endpoints = split_zmq_endpoints(endpoint)
  controller = Revo2HandController(
    sdk=load_sdk() if sdk is None else sdk,
    left_port=args.left_port,
    right_port=args.right_port,
    left_id=args.left_id,
    right_id=args.right_id,
    baudrate=args.baudrate,
    speed=args.speed,
    close_position=args.close_position,
  )
  context = zmq.asyncio.Context()
  socket = context.socket(zmq.SUB)
  socket.setsockopt(zmq.LINGER, 0)
  socket.setsockopt(zmq.RCVHWM, 5)
  for topic in TOPICS:
    socket.setsockopt(zmq.SUBSCRIBE, topic)
  for ep in endpoints:
    socket.connect(ep)

  managed_stop = stop_event is None
  if stop_event is None:
    stop_event = asyncio.Event()
  if managed_stop:
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
      try:
        loop.add_signal_handler(signum, stop_event.set)
      except NotImplementedError:
        pass

  try:
    await controller.connect()
    if args.ready_file:
      Path(args.ready_file).touch()
    print(
      f"[Revo2] Listening for PICO triggers at {', '.join(endpoints)}; "
      f"timeout={args.timeout:.3f}s",
      flush=True,
    )

    last_sample_time = time.monotonic()
    while not stop_event.is_set():
      try:
        message = await asyncio.wait_for(socket.recv(), timeout=0.05)
      except asyncio.TimeoutError:
        if time.monotonic() - last_sample_time > args.timeout:
          await controller.set_closed(False, False)
        continue

      # Drain any queued packets so Modbus always follows the freshest trigger.
      sample = decode_trigger_message(message)
      while True:
        try:
          newer_bytes = await socket.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
          break
        decoded = decode_trigger_message(newer_bytes)
        if decoded is not None:
          sample = decoded
      if sample is None:
        if time.monotonic() - last_sample_time > args.timeout:
          await controller.set_closed(False, False)
        continue
      last_sample_time = time.monotonic()
      left_closed = trigger_requests_close(
        sample.left,
        controller.left_closed,
        args.close_threshold,
        args.open_threshold,
      )
      right_closed = trigger_requests_close(
        sample.right,
        controller.right_closed,
        args.close_threshold,
        args.open_threshold,
      )
      await controller.set_closed(left_closed, right_closed)
  finally:
    if args.ready_file:
      Path(args.ready_file).unlink(missing_ok=True)
    await controller.shutdown()
    socket.close(linger=0)
    context.term()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--zmq-endpoint", default="")
  parser.add_argument("--zmq-host", default="localhost")
  parser.add_argument("--zmq-port", type=int, default=5556)
  parser.add_argument(
    "--left-port", default=os.environ.get("REVO2_LEFT_PORT", "/dev/ttyUSB0")
  )
  parser.add_argument(
    "--right-port", default=os.environ.get("REVO2_RIGHT_PORT", "/dev/ttyUSB1")
  )
  parser.add_argument("--left-id", type=parse_device_id, default=None)
  parser.add_argument("--right-id", type=parse_device_id, default=None)
  parser.add_argument("--baudrate", type=int, default=460800)
  parser.add_argument("--speed", type=int, default=1000)
  parser.add_argument("--close-position", type=int, default=1000)
  parser.add_argument("--close-threshold", type=float, default=0.55)
  parser.add_argument("--open-threshold", type=float, default=0.45)
  parser.add_argument(
    "--timeout",
    type=float,
    default=0.25,
    help="Open both hands after this many seconds without valid trigger data",
  )
  parser.add_argument("--ready-file", default="")
  args = parser.parse_args(argv)

  if not 0.0 <= args.open_threshold < args.close_threshold <= 1.0:
    parser.error("thresholds must satisfy 0 <= open < close <= 1")
  if args.timeout <= 0.0:
    parser.error("--timeout must be positive")
  for name in ("speed", "close_position"):
    if not 0 <= getattr(args, name) <= 1000:
      parser.error(f"--{name.replace('_', '-')} must be in [0, 1000]")
  return args


def main(argv: list[str] | None = None) -> int:
  try:
    asyncio.run(run_bridge(parse_args(argv)))
    return 0
  except KeyboardInterrupt:
    return 130
  except Exception as error:
    print(f"[Revo2] FATAL: {error}", file=sys.stderr, flush=True)
    return 1


if __name__ == "__main__":
  raise SystemExit(main())
