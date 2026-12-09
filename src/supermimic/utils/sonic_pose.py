"""Read the 50 Hz SMPL pose stream from GEAR-SONIC's PICO publisher."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import zmq

from supermimic.representations import NUM_GOAL_FRAMES
from supermimic.tasks.smpl import (
  SMPL_FRAME_DIM,
  SMPL_JOINT_DIM,
  SMPL_WRIST_DIM,
  SMPL_WRIST_FRAME_DIM,
  SMPL_WRIST_ISAACLAB_INDICES,
)

_TOPIC = b"pose"
_HEADER_SIZE = 1280
_DTYPES = {
  "f32": np.dtype("<f4"),
  "f64": np.dtype("<f8"),
  "i32": np.dtype("<i4"),
  "i64": np.dtype("<i8"),
  "bool": np.dtype("?"),
}
_POSE_FIELDS = {"smpl_joints", "body_quat_w", "frame_index"}
_HAND_FIELDS = ("left_hand_joints", "right_hand_joints")
_OPTIONAL_FIELDS = {"joint_pos", *_HAND_FIELDS}


@dataclass(frozen=True)
class SonicPose:
  indices: np.ndarray
  frames: np.ndarray
  hands: tuple[np.ndarray, np.ndarray] | None
  wrist: np.ndarray | None = None

  @property
  def frames_with_wrist(self) -> np.ndarray:
    wrist = (
      np.zeros((len(self.frames), SMPL_WRIST_DIM), dtype=np.float32)
      if self.wrist is None
      else self.wrist
    )
    return np.concatenate((self.frames, wrist), axis=-1)


def decode_sonic_pose(packet: bytes) -> SonicPose:
  """Decode the SMPL frames and optional Dex3 targets in a SONIC v3 message."""
  data_offset = len(_TOPIC) + _HEADER_SIZE
  if not packet.startswith(_TOPIC) or len(packet) < data_offset:
    raise ValueError("Invalid SONIC pose header")
  header = json.loads(packet[len(_TOPIC) : data_offset].rstrip(b"\0"))
  if (
    not isinstance(header, dict)
    or header.get("v") != 3
    or header.get("endian") != "le"
    or not isinstance(header.get("fields"), list)
  ):
    raise ValueError("Expected a SONIC v3 little-endian pose message")

  fields: dict[str, np.ndarray] = {}
  offset = data_offset
  for field in header["fields"]:
    if not isinstance(field, dict):
      raise ValueError("Invalid SONIC field descriptor")
    name, dtype, shape = (field.get(key) for key in ("name", "dtype", "shape"))
    if (
      not isinstance(name, str)
      or not isinstance(dtype, str)
      or dtype not in _DTYPES
      or not isinstance(shape, list)
      or any(type(size) is not int or size < 0 for size in shape)
    ):
      raise ValueError("Invalid SONIC field descriptor")
    count = math.prod(shape)
    end = offset + count * _DTYPES[dtype].itemsize
    if end > len(packet):
      raise ValueError("Truncated SONIC pose payload")
    if name in _POSE_FIELDS or name in _OPTIONAL_FIELDS:
      if name in fields:
        raise ValueError(f"Duplicate SONIC field: {name}")
      fields[name] = np.frombuffer(packet, _DTYPES[dtype], count, offset).reshape(shape)
    offset = end
  if offset != len(packet) or not _POSE_FIELDS <= fields.keys():
    raise ValueError("Incomplete SONIC SMPL pose")

  indices = fields["frame_index"]
  joints = fields["smpl_joints"]
  quats = fields["body_quat_w"]
  n = indices.size
  if (
    n == 0
    or indices.shape != (n,)
    or indices.dtype.kind != "i"
    or indices[0] < 0
    or np.any(np.diff(indices) != 1)
    or joints.shape != (n, SMPL_JOINT_DIM // 3, 3)
    or quats.shape != (n, 4)
    or joints.dtype.kind != "f"
    or quats.dtype.kind != "f"
    or not np.isfinite(joints).all()
    or not np.isfinite(quats).all()
  ):
    raise ValueError("Invalid SONIC SMPL frames")
  norms = np.linalg.norm(quats, axis=-1, keepdims=True)
  if (norms <= 1e-6).any() or not np.isfinite(norms).all():
    raise ValueError("Invalid SONIC root quaternion")
  local_joints = (joints - joints[:, :1]).reshape(n, SMPL_JOINT_DIM)
  frames = np.concatenate((local_joints, quats / norms), axis=-1).astype(np.float32)
  if not np.isfinite(frames).all():
    raise ValueError("Non-finite SONIC SMPL frames")
  left, right = (fields.get(name) for name in _HAND_FIELDS)
  hands = None
  if (
    left is not None
    and right is not None
    and left.shape == right.shape == (7,)
    and left.dtype.kind == right.dtype.kind == "f"
    and np.isfinite(left).all()
    and np.isfinite(right).all()
  ):
    hands = (left, right)
  joint_pos = fields.get("joint_pos")
  wrist = None
  min_joint_cols = max(SMPL_WRIST_ISAACLAB_INDICES) + 1
  if (
    joint_pos is not None
    and joint_pos.ndim == 2
    and joint_pos.shape[0] == n
    and joint_pos.shape[1] >= min_joint_cols
    and joint_pos.dtype.kind == "f"
  ):
    selected = joint_pos[:, SMPL_WRIST_ISAACLAB_INDICES].astype(np.float32, copy=True)
    if np.isfinite(selected).all():
      wrist = selected
  return SonicPose(indices, frames, hands, wrist)


def unpack_sonic_pose(packet: bytes) -> tuple[np.ndarray, np.ndarray]:
  pose = decode_sonic_pose(packet)
  return pose.indices, pose.frames


class SonicPoseWindow:
  """Collect the freshest contiguous sequence of 50 Hz SMPL frames."""

  def __init__(
    self, stale_after: float = 0.25, *, include_wrist: bool = False
  ) -> None:
    self._stale_after = stale_after
    self._include_wrist = include_wrist
    self._frame_dim = SMPL_WRIST_FRAME_DIM if include_wrist else SMPL_FRAME_DIM
    self.generation = 0
    self.clear()

  def clear(self) -> None:
    self.generation += 1
    self._frames = np.empty((0, self._frame_dim), dtype=np.float32)
    self.last_frame: int | None = None
    self._last_update = 0.0

  def update(self, pose: SonicPose | None, now: float) -> np.ndarray | None:
    if self.last_frame is not None and now - self._last_update > self._stale_after:
      self.clear()
    if pose is not None:
      indices = pose.indices
      if self.last_frame is not None and (
        indices[-1] < self.last_frame or indices[0] > self.last_frame + 1
      ):
        self.clear()
      start = (
        0
        if self.last_frame is None
        else int(np.searchsorted(indices, self.last_frame, side="right"))
      )
      if start < len(indices):
        source = pose.frames_with_wrist if self._include_wrist else pose.frames
        self._frames = np.concatenate((self._frames, source[start:]))[
          -NUM_GOAL_FRAMES:
        ]
        self.last_frame = int(indices[-1])
        self._last_update = now
    return self._frames if len(self._frames) == NUM_GOAL_FRAMES else None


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


class SonicPoseStream:
  """Give the policy the latest contiguous goal window without blocking sim."""

  def __init__(
    self,
    endpoint: str | Sequence[str],
    stale_after: float = 0.25,
    *,
    include_wrist: bool = False,
  ):
    endpoints = split_zmq_endpoints(endpoint)
    self._socket = zmq.Context.instance().socket(zmq.SUB)
    self._socket.setsockopt(zmq.SUBSCRIBE, _TOPIC)
    self._socket.setsockopt(zmq.CONFLATE, 1)
    self._socket.setsockopt(zmq.MAXMSGSIZE, 1024 * 1024)
    try:
      for ep in endpoints:
        self._socket.connect(ep)
    except zmq.ZMQError:
      self.close()
      raise
    self._window = SonicPoseWindow(stale_after, include_wrist=include_wrist)

  @property
  def last_frame(self) -> int | None:
    return self._window.last_frame

  @property
  def pose_revision(self) -> int:
    return self._window.generation

  def close(self) -> None:
    self._socket.close(linger=0)

  def latest_window(self) -> np.ndarray | None:
    try:
      packet = self._socket.recv(flags=zmq.NOBLOCK)
      pose = decode_sonic_pose(packet)
    except (zmq.Again, ValueError):
      pose = None
    return self._window.update(pose, time.monotonic())
