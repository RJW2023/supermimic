"""SONIC g1_debug feedback from the onboard controller to the PICO host."""

from __future__ import annotations

import msgpack
import zmq

TOPIC = b"g1_debug"


def send_feedback(socket: zmq.Socket, joint_positions, base_quaternion) -> None:
  # DDS already reports absolute joint angles in SONIC's MuJoCo order.
  payload = msgpack.packb(
    {
      "body_q_measured": joint_positions.tolist(),
      "base_quat_measured": base_quaternion.tolist(),
    },
    use_bin_type=True,
  )
  try:
    socket.send(TOPIC + payload, flags=zmq.DONTWAIT)
  except zmq.Again:
    pass


def read_feedback(socket: zmq.Socket) -> bool:
  try:
    packet = socket.recv(flags=zmq.DONTWAIT)
  except zmq.Again:
    return False
  try:
    data = msgpack.unpackb(packet[len(TOPIC) :], raw=False)
    return isinstance(data, dict) and len(data.get("body_q_measured", ())) == 29
  except (TypeError, ValueError):
    return False
