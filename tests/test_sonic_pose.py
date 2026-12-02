import json
from contextlib import closing
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest


def _pose_packet(start: int, n: int, *, hands: bool = False) -> bytes:
  indices = np.arange(start, start + n, dtype="<i8")
  joints = np.full((n, 24, 3), 0.25, dtype="<f4")
  joints[:, 1, 0] += indices
  quats = np.zeros((n, 4), dtype="<f8")
  quats[:, 0] = 2
  fields = [
    ("smpl_joints", "f32", joints),
    ("flag", "bool", np.array([True])),
    ("frame_index", "i64", indices),
    ("body_quat_w", "f64", quats),
  ]
  if hands:
    fields.extend(
      (f"{side}_hand_joints", "f32", np.full(7, 0.2, dtype="<f4"))
      for side in ("left", "right")
    )
  header = {
    "v": 3,
    "endian": "le",
    "count": 1,
    "fields": [
      {"name": name, "dtype": dtype, "shape": arr.shape} for name, dtype, arr in fields
    ],
  }
  return (
    b"pose"
    + json.dumps(header).encode().ljust(1280, b"\0")
    + b"".join(arr.tobytes() for _, _, arr in fields)
  )


def test_sonic_pose_packet_matches_the_smpl_training_layout():
  pytest.importorskip("zmq")
  from supermimic.utils.sonic_pose import unpack_sonic_pose

  packet = _pose_packet(10, 5)
  indices, frames = unpack_sonic_pose(packet)

  np.testing.assert_array_equal(indices, np.arange(10, 15))
  assert frames.shape == (5, 76)
  assert frames.dtype == np.float32
  np.testing.assert_array_equal(frames[:, :3], 0)
  np.testing.assert_array_equal(frames[:, 3], indices)
  np.testing.assert_array_equal(frames[:, 72:], np.tile([1, 0, 0, 0], (5, 1)))
  with pytest.raises(ValueError, match="Truncated"):
    unpack_sonic_pose(packet[:-1])


def test_sonic_pose_stream_reassembles_overlaps_and_expires(monkeypatch):
  zmq = pytest.importorskip("zmq")
  from supermimic.utils import sonic_pose

  clock = SimpleNamespace(now=100.0)
  monkeypatch.setattr(sonic_pose, "time", SimpleNamespace(monotonic=lambda: clock.now))
  endpoint = f"inproc://test-sonic-pose-{uuid4().hex}"
  with zmq.Context.instance().socket(zmq.XPUB) as pub:
    pub.bind(endpoint)
    with closing(sonic_pose.SonicPoseStream(endpoint)) as stream:
      assert pub.poll(1000) and pub.recv() == b"\x01pose"

      def send(start: int, size: int = 5):
        pub.send(_pose_packet(start, size))
        assert stream._socket.poll(1000)
        return stream.latest_window()

      assert send(10) is None
      assert send(13) is None
      window = send(15)
      np.testing.assert_array_equal(window[:, 3], np.arange(10, 20))
      assert stream.last_frame == 19

      clock.now += 0.2
      assert send(15) is not None
      clock.now += 0.1
      assert stream.latest_window() is None
      assert stream.last_frame is None

      window = send(0, 10)
      np.testing.assert_array_equal(window[:, 3], np.arange(10))


def test_viser_receiver_supports_raw_poses_and_honors_managed_mode(monkeypatch):
  zmq = pytest.importorskip("zmq")
  from supermimic.utils import pico_input
  from supermimic.utils.pico_input import PicoReceiver
  from supermimic.utils.pico_protocol import (
    PICO_TIMEOUT,
    PICO_TOPIC,
    PicoMessage,
    PicoMode,
  )

  clock = SimpleNamespace(now=100.0)
  monkeypatch.setattr(pico_input, "time", SimpleNamespace(monotonic=lambda: clock.now))
  endpoint = f"inproc://test-viser-pico-{uuid4().hex}"
  session = uuid4().bytes
  with zmq.Context.instance().socket(zmq.XPUB) as pub:
    pub.bind(endpoint)
    with closing(PicoReceiver(endpoint, accept_sonic_pose=True)) as stream:
      subscriptions = set()
      for _ in range(2):
        assert pub.poll(1000)
        subscriptions.add(pub.recv())
      assert subscriptions == {b"\x01pose", b"\x01" + PICO_TOPIC}
      assert stream._sonic_stream is not None

      def send(packet):
        pub.send(packet)
        receiver = stream if packet.startswith(PICO_TOPIC) else stream._sonic_stream
        assert receiver._socket.poll(1000)
        return stream.latest_window()

      assert send(_pose_packet(10, 10)) is not None
      raw_revision = stream.pose_revision
      assert send(PicoMessage(session, 0, PicoMode.OFF).pack()) is None
      assert send(PicoMessage(session, 1, PicoMode.PLANNER).pack()) is None
      assert (
        send(PicoMessage(session, 2, PicoMode.POSE, _pose_packet(0, 10)).pack())
        is not None
      )
      pose_revision = stream.pose_revision
      assert pose_revision != raw_revision

      # A slow GPU step leaves newer input queued for the simulation.
      clock.now += PICO_TIMEOUT + 0.01
      assert (
        send(PicoMessage(session, 2, PicoMode.POSE, _pose_packet(5, 10)).pack())
        is not None
      )
      assert stream.pose_revision != pose_revision
      pose_revision = stream.pose_revision
      assert (
        send(PicoMessage(session, 4, PicoMode.POSE, _pose_packet(0, 10)).pack())
        is not None
      )
      assert stream.pose_revision != pose_revision
      assert send(PicoMessage(session, 5, PicoMode.PLANNER).pack()) is None
      assert send(_pose_packet(20, 10)) is None
