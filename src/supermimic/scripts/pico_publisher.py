"""Publish SuperMimic teleop from SONIC's XRoboToolkit and pose streamer."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import zmq

from supermimic.utils.pico_protocol import (
  PicoButtons,
  PicoMessage,
  PicoMode,
  build_hand_trigger_message,
)
from supermimic.utils.sonic_preview import create_sonic_preview

_STOP_FLUSH_BURSTS = 5
_STOP_FLUSH_INTERVAL = 0.02
_ROBOTICS_SERVICE_SCRIPT = "/opt/apps/roboticsservice/runService.sh"


def _ensure_robotics_service() -> None:
  """Start XRoboToolkit RoboticsServiceProcess only if it is not already running."""
  running = subprocess.run(
    ["pgrep", "-x", "RoboticsServiceProcess"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    check=False,
  )
  if running.returncode == 0:
    return
  subprocess.run(["bash", _ROBOTICS_SERVICE_SCRIPT], check=True)
  time.sleep(0.5)


class _PoseCapture:
  """Keep SONIC's latest complete pose packet for the mode heartbeat."""

  packet = b""

  def send(self, packet: bytes) -> None:
    self.packet = packet


def run(
  sonic_root: Path,
  bind: str,
  preview: bool,
  start_service: bool,
  feedback_endpoint: str | None = None,
) -> None:
  sonic_root = sonic_root.expanduser().resolve()
  if not (sonic_root / "gear_sonic/scripts/pico_manager_thread_server.py").is_file():
    raise FileNotFoundError(f"SONIC checkout required at {sonic_root}")
  sys.path.insert(0, str(sonic_root))
  # SONIC resolves its human joint assets relative to the checkout.
  os.chdir(sonic_root)
  from gear_sonic.scripts import pico_manager_thread_server as sonic

  if sonic.xrt is None:
    raise RuntimeError("Run this publisher with SONIC's .venv_teleop/bin/python")
  sonic_torch = getattr(sonic, "torch", None)
  if sonic_torch is not None and hasattr(sonic_torch, "set_num_threads"):
    # Keep tiny CPU FK ops fast without starving the onboard G1 500 Hz DDS loop.
    sonic_torch.set_num_threads(2)
  if start_service:
    _ensure_robotics_service()
  sonic.xrt.init()

  buttons = PicoButtons()
  capture = _PoseCapture()
  session = uuid4().bytes
  transition = 0
  reader = sonic.PicoReader()
  preview_pose = None
  try:
    preview_pose = create_sonic_preview(sonic, preview)
    streamer = sonic.PoseStreamer(
      socket=capture,
      reader=reader,
      three_point=preview_pose,
      num_frames_to_send=10,
      target_fps=50,
      use_cuda=False,
      record_dir="",
      record_format="npz",
    )
    with ExitStack() as sockets:
      context = zmq.Context.instance()
      publisher = sockets.enter_context(context.socket(zmq.PUB))
      feedback = None
      if feedback_endpoint:
        from supermimic.utils.g1_feedback import TOPIC, read_feedback

        feedback = sockets.enter_context(context.socket(zmq.SUB))
        feedback.setsockopt(zmq.CONFLATE, 1)
        feedback.setsockopt(zmq.MAXMSGSIZE, 65536)
        feedback.setsockopt(zmq.SUBSCRIBE, TOPIC)
        feedback.connect(feedback_endpoint)
        print(f"[PICO] Waiting for G1 state at {feedback_endpoint}.", flush=True)
      last_feedback = float("-inf")
      receiving_feedback = False
      publisher.setsockopt(zmq.LINGER, 0)
      publisher.setsockopt(zmq.SNDHWM, 8)
      publisher.bind(bind)
      reader.start()
      get_controller_inputs = getattr(sonic, "get_controller_inputs", None)
      print(
        f"[PICO] OFF. Waiting for XRoboToolkit body tracking. Publishing at {bind}.",
        flush=True,
      )
      try:
        while True:
          now = time.monotonic()
          if feedback is not None:
            if read_feedback(feedback):
              last_feedback = now
            fresh = now - last_feedback < 1.0
            if fresh != receiving_feedback:
              print(
                "[PICO] G1 state received." if fresh else "[PICO] G1 state timed out.",
                flush=True,
              )
              receiving_feedback = fresh
          sample = reader.get_latest()
          if get_controller_inputs is not None:
            _, left_trigger, right_trigger, _, _ = get_controller_inputs()
          else:
            left_trigger = 0.0
            right_trigger = 0.0
          prev_mode = buttons.mode
          mode = buttons.update(sonic.get_abxy_buttons(), sample is not None, now)
          stopping = mode == PicoMode.OFF and buttons.stop_requested and mode != prev_mode
          if mode != prev_mode:
            transition += 1
            capture.packet = b""
            if prev_mode == PicoMode.POSE:
              streamer.on_mode_exit()
            if mode == PicoMode.PLANNER and prev_mode == PicoMode.OFF:
              if sample is not None:
                preview_pose.calibrate_now(sample["body_poses_np"])
              else:
                print("[PICO] WARNING: No SMPL data available for calibration")
            if mode == PicoMode.POSE:
              streamer.reset_yaw()
            if stopping:
              print("[PICO] OFF (stop chord). Exiting publisher.", flush=True)
            else:
              print(
                f"[PICO] {mode.name}{' (idle)' if mode == PicoMode.PLANNER else ''}",
                flush=True,
              )

          if stopping:
            stop_packet = PicoMessage(
              session, transition, PicoMode.OFF, stop_requested=True
            ).pack()
            for idx in range(_STOP_FLUSH_BURSTS):
              publisher.send(stop_packet)
              if idx + 1 < _STOP_FLUSH_BURSTS:
                time.sleep(_STOP_FLUSH_INTERVAL)
            break

          if sample is not None and (preview or mode == PicoMode.POSE):
            streamer.run_once()
          packet = capture.packet if mode == PicoMode.POSE else b""
          publisher.send(
            PicoMessage(
              session, transition, mode, packet, stop_requested=buttons.stop_requested
            ).pack()
          )
          # Dedicated SONIC hand_trigger topic for BrainCo Revo2 hands; leaves
          # supermimic.pico.v1 unchanged and streams in both PLANNER and POSE.
          if mode != PicoMode.OFF:
            publisher.send(build_hand_trigger_message(left_trigger, right_trigger))
          time.sleep(max(0.0, now + 0.02 - time.monotonic()))
      finally:
        reader.stop()
  except KeyboardInterrupt:
    pass
  finally:
    try:
      if preview_pose is not None:
        preview_pose.close()
    finally:
      sonic.xrt.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sonic-root", type=Path, required=True)
  parser.add_argument("--bind", default="tcp://127.0.0.1:5556")
  parser.add_argument("--feedback-endpoint", help="Subscribe to the G1 state publisher")
  parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True)
  parser.add_argument(
    "--start-service", action=argparse.BooleanOptionalAction, default=True
  )
  cfg = parser.parse_args()
  run(cfg.sonic_root, cfg.bind, cfg.preview, cfg.start_service, cfg.feedback_endpoint)


if __name__ == "__main__":
  main()
