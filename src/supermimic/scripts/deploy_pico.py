"""Run PICO control or dataset replay with the SuperMimic SMPL policy."""

from __future__ import annotations

import argparse
import errno
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import termios
import time
from collections.abc import Sequence
from contextlib import ExitStack, closing
from math import isfinite
from pathlib import Path
from select import select

import mujoco
import numpy as np
import torch
import zmq

from supermimic.runners.run_config import DEFAULT_DEPLOY_CHECKPOINT
from supermimic.scripts.pico_recording import PicoTrajectoryRecorder
from supermimic.tasks.smpl import SMPL_FRAME_DIM, SMPL_WRIST_FRAME_DIM
from supermimic.utils import g1_dds_bridge
from supermimic.utils.g1_dds_bridge import (
  CONTROL_DT,
  G1_ACQUIRE,
  G1_HANDS,
  G1_INIT_CLOSE,
  G1_INIT_OPEN,
  G1_JOINTS,
  G1_STATE,
  G1_STATE_REAL,
  G1_STOP,
  G1_TARGET,
  SONIC_INIT_STATE_TIMEOUT,
  STATE_TIMEOUT,
)
from supermimic.utils.g1_teleop_policy import G1State, G1Targets, G1TeleopPolicy
from supermimic.utils.pico_input import PicoControl, PicoReceiver
from supermimic.utils.pico_protocol import PicoMode
from supermimic.utils.real_deploy_logger import (
  RealDeployLogger,
  Revo2TriggerDiagnostics,
  SmplInputDiagnostics,
  default_real_log_dir,
)
from supermimic.utils.revo2_trigger_bridge import (
  parse_device_id as _parse_revo2_device_id,
)
from supermimic.utils.revo2_trigger_bridge import (
  trigger_requests_close as _revo2_trigger_requests_close,
)
from supermimic.utils.revo2_trigger_bridge import (
  validate_revo2_ports as _validate_revo2_ports,
)
from supermimic.utils.smpl_replay import MotionReplayClip, SmplReplayClip
from supermimic.utils.sonic_idle_policy import (
  SONIC_DEFAULT_Q as _SONIC_INIT_Q,
)
from supermimic.utils.sonic_idle_policy import (
  SONIC_INIT_DURATION as _SONIC_INIT_DURATION,
)
from supermimic.utils.sonic_idle_policy import (
  SONIC_KD as _SONIC_INIT_KD,
)
from supermimic.utils.sonic_idle_policy import (
  SONIC_KP as _SONIC_INIT_KP,
)
from supermimic.utils.sonic_pose_sim import (
  G1_MOTION_SAMPLE,
  REPLAY_BEGIN_POSE,
  REPLAY_FALL,
  SONIC_SIM_ADDRESS,
  PoseSupport,
)

MIN_UPRIGHT = 0.2  # Same gravity deviation as the standing tracking termination.
_REPLAY_IDLE_SECONDS = 5.0


class _SonicSimStartup:
  def __init__(self, *, real: bool = False) -> None:
    self._elapsed = 0.0
    self._real = real

  @property
  def ready(self) -> bool:
    return self._elapsed >= _SONIC_INIT_DURATION

  def command(self, state: G1State | None) -> bytes:
    if state is None:
      return b"" if self._real else G1_INIT_OPEN
    self._elapsed = min(self._elapsed + CONTROL_DT, _SONIC_INIT_DURATION)
    ratio = self._elapsed / _SONIC_INIT_DURATION
    q = (
      float(measured) * (1.0 - ratio) + target * ratio
      for measured, target in zip(state.q, _SONIC_INIT_Q, strict=True)
    )
    payload = G1_TARGET.pack(*q, *_SONIC_INIT_KP, *_SONIC_INIT_KD)
    if self._real:
      return payload
    hands = G1_INIT_OPEN if self.ready else G1_INIT_CLOSE
    return hands + payload


def _stop_process(process: subprocess.Popen) -> None:
  if process.poll() is None:
    process.send_signal(signal.SIGINT)
    try:
      process.wait(timeout=4)
    except subprocess.TimeoutExpired:
      process.kill()
      process.wait()


def _unpack_g1_state(packet: bytes) -> G1State | None:
  if len(packet) == G1_STATE.size:
    return G1State.from_values(G1_STATE.unpack(packet))
  if len(packet) == G1_STATE_REAL.size:
    *values, tick_ms = G1_STATE_REAL.unpack(packet)
    return G1State.from_values(tuple(values), robot_tick_ms=int(tick_ms))
  return None


class _G1Connection:
  def __init__(
    self, sonic: Path, interface: str, real: bool, dex3: bool, sdk_python: Path
  ):
    # Keep the simulator and SDK on SONIC's matching CycloneDDS version.
    channel, worker = socket.socketpair(type=socket.SOCK_SEQPACKET)
    try:
      args = [
        str(sdk_python),
        "-u",
        str(Path(g1_dds_bridge.__file__).resolve()),
        "--fd",
        str(worker.fileno()),
        "--interface",
        interface,
      ]
      if real:
        args.append("--real")
      if dex3:
        args.append("--dex3")
      self._worker = subprocess.Popen(args, cwd=sonic, pass_fds=(worker.fileno(),))
    except BaseException:
      channel.close()
      raise
    finally:
      worker.close()
    self._channel = channel
    self._channel.setblocking(False)
    self._state: G1State | None = None

  def _worker_exit_code(self) -> int | None:
    code = self._worker.poll()
    if code is None:
      try:
        code = self._worker.wait(timeout=0.5)
      except subprocess.TimeoutExpired:
        code = None
    return code

  def state(self, now: float, timeout: float = STATE_TIMEOUT) -> G1State | None:
    try:
      packet = g1_dds_bridge.receive_latest(self._channel)
    except ConnectionError:
      packet = b""
    if packet == b"" or self._worker.poll() is not None:
      raise RuntimeError(f"Unitree DDS process exited ({self._worker_exit_code()})")
    if packet is not None:
      parsed = _unpack_g1_state(packet)
      if parsed is not None:
        self._state = parsed
    if self._state is None or now - self._state.stamp > timeout:
      return None
    return self._state

  def acquire(self, timeout: float = 15.0) -> None:
    self.send(G1_ACQUIRE)
    deadline = time.monotonic() + timeout
    while True:
      remaining = deadline - time.monotonic()
      if remaining <= 0.0:
        raise RuntimeError("Timed out waiting for G1 motion mode release")
      if not select([self._channel], [], [], min(CONTROL_DT, remaining))[0]:
        if self._worker.poll() is not None:
          raise RuntimeError(f"Unitree DDS process exited ({self._worker_exit_code()})")
        continue
      try:
        packet = self._channel.recv(4096)
      except BlockingIOError:
        continue
      except ConnectionError:
        packet = b""
      if packet == b"":
        raise RuntimeError(f"Unitree DDS process exited ({self._worker_exit_code()})")
      if packet == G1_ACQUIRE:
        return
      parsed = _unpack_g1_state(packet)
      if parsed is not None:
        self._state = parsed

  def send(self, packet: bytes) -> None:
    try:
      self._channel.send(packet)
    except BlockingIOError:
      pass

  def close(self) -> None:
    try:
      self.send(G1_STOP)
    except (BrokenPipeError, ConnectionResetError):
      pass
    finally:
      self._channel.close()
      _stop_process(self._worker)


class _Revo2BridgeConnection:
  """Supervise the BrainCo Revo2 trigger bridge alongside real G1 control."""

  def __init__(
    self,
    *,
    python_exe: Path,
    zmq_endpoint: str,
    left_port: str,
    right_port: str,
    left_id: str,
    right_id: str,
    baudrate: int,
    speed: int,
    close_position: int,
    close_threshold: float,
    open_threshold: float,
    timeout: float,
    startup_timeout: float = 10.0,
  ) -> None:
    _validate_revo2_ports(left_port, right_port)
    self._runtime_dir = Path(tempfile.mkdtemp(prefix="supermimic-revo2-"))
    self._ready_file = self._runtime_dir / "ready"
    args = [
      str(python_exe),
      "-u",
      "-m",
      "supermimic.utils.revo2_trigger_bridge",
      "--zmq-endpoint",
      zmq_endpoint,
      "--left-port",
      left_port,
      "--right-port",
      right_port,
      "--left-id",
      left_id,
      "--right-id",
      right_id,
      "--baudrate",
      str(baudrate),
      "--speed",
      str(speed),
      "--close-position",
      str(close_position),
      "--close-threshold",
      str(close_threshold),
      "--open-threshold",
      str(open_threshold),
      "--timeout",
      str(timeout),
      "--ready-file",
      str(self._ready_file),
    ]
    self._worker: subprocess.Popen | None = None
    try:
      self._worker = subprocess.Popen(args)
      deadline = time.monotonic() + startup_timeout
      while not self._ready_file.exists():
        code = self._worker.poll()
        if code is not None:
          raise RuntimeError(
            f"Revo2 trigger bridge exited during initialization ({code}); "
            "robot deployment was not started"
          )
        if time.monotonic() >= deadline:
          raise RuntimeError(
            "Timed out initializing Revo2 hands; robot deployment was not started"
          )
        time.sleep(0.1)
      print(
        "[Revo2] Bridge ready; both hands verified and commanded open.", flush=True
      )
    except BaseException:
      self.close()
      raise

  def poll(self) -> bool:
    return self._worker is not None and self._worker.poll() is None

  def exit_code(self) -> int | None:
    return None if self._worker is None else self._worker.poll()

  def close(self) -> None:
    try:
      if self._worker is not None and self._worker.poll() is None:
        self._worker.send_signal(signal.SIGTERM)
        try:
          self._worker.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
          self._worker.kill()
          self._worker.wait()
    finally:
      self._ready_file.unlink(missing_ok=True)
      shutil.rmtree(self._runtime_dir, ignore_errors=True)


class _SonicSimConnection:
  def __init__(
    self,
    pose_inertials: dict[str, list[float]],
    pose_ankle_inertia: dict[str, float],
    pose_effort_limits: dict[str, float],
    record_joints: Sequence[str] | None = None,
    *,
    replay: bool = False,
  ):
    channel = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    try:
      channel.settimeout(5.0)
      try:
        channel.connect(SONIC_SIM_ADDRESS)
      except ConnectionRefusedError as exc:
        raise RuntimeError(
          "Start supermimic.utils.sonic_pose_sim in the simulation terminal first"
        ) from exc
      profile = dict(
        inertials=pose_inertials,
        ankle_inertia=pose_ankle_inertia,
        effort_limits=pose_effort_limits,
        record_joints=record_joints,
      )
      if replay:
        profile["replay"] = True
      channel.sendall(json.dumps(profile).encode())
      try:
        response = channel.recv(1)
      except TimeoutError as exc:
        raise RuntimeError(
          "SONIC MuJoCo did not accept the controller connection"
        ) from exc
      if response not in (b"\x00", b"\x01"):
        raise RuntimeError("SONIC MuJoCo closed the controller connection during setup")
      self.dex3 = response == b"\x01"
    except BaseException:
      channel.close()
      raise
    self._channel = channel
    if not replay:
      self._channel.setblocking(False)
    self._support = PoseSupport.SUSPENDED
    self.motion_sample: tuple[float, np.ndarray] | None = None

  def poll(self) -> bool:
    self.motion_sample = None
    try:
      packet = g1_dds_bridge.receive_latest(self._channel)
    except ConnectionError:
      return False
    if packet == b"":
      return False
    if packet:
      self._support = PoseSupport(packet[0])
      if len(packet) > 1:
        sim_time, *state = G1_MOTION_SAMPLE.unpack_from(packet, 1)
        self.motion_sample = (sim_time, np.asarray(state, dtype=np.float32))
    return True

  def can_run_pose(self, already_active: bool) -> bool:
    return self._support == PoseSupport.GROUNDED or (
      already_active and self._support == PoseSupport.SETTLING
    )

  def set_pose(self, pose: bool) -> None:
    try:
      self._channel.send(b"\x01" if pose else b"\x00")
    except ConnectionError:
      pass  # A closed simulator is reported by poll on the next tick.

  def read_replay_sample(self) -> tuple[float, np.ndarray]:
    try:
      packet = self._channel.recv(1 + G1_MOTION_SAMPLE.size)
    except TimeoutError as exc:
      raise RuntimeError("Timed out waiting for a SONIC replay frame") from exc
    if packet == REPLAY_FALL:
      raise RuntimeError("SONIC reset the simulated robot after a fall")
    if len(packet) != 1 + G1_MOTION_SAMPLE.size:
      raise RuntimeError(
        "SONIC did not return a replay frame. Restart the MuJoCo simulator with the current code."
      )
    self._support = PoseSupport(packet[0])
    stamp, *motion = G1_MOTION_SAMPLE.unpack_from(packet, 1)
    return stamp, np.asarray(motion, dtype=np.float64)

  def step_replay(self, targets: G1Targets) -> tuple[float, np.ndarray]:
    self._channel.sendall(G1_TARGET.pack(*targets.q, *targets.kp, *targets.kd))
    return self.read_replay_sample()

  def begin_replay_pose(self) -> tuple[float, np.ndarray]:
    self._channel.sendall(REPLAY_BEGIN_POSE)
    return self.read_replay_sample()

  def close(self) -> None:
    self._channel.close()


def _read_enter(timeout: float | None) -> bool:
  fd = sys.stdin.fileno()
  if not select([fd], [], [], timeout)[0]:
    return False
  data = os.read(fd, 4096)
  if not data:
    raise EOFError
  return b"\n" in data


def _replay_robot_state(sim_time: float, motion: np.ndarray) -> G1State:
  quat = motion[3:7]
  # The sample stores world angular velocity and observations use body axes.
  gyro = np.empty(3)
  mujoco.mju_rotVecQuat(gyro, motion[10:13], quat * [1, -1, -1, -1])
  state = G1State.from_values((sim_time, *quat, *gyro, *motion[13:]))
  if state is None:
    raise RuntimeError("Invalid simulated G1 observations during replay")
  return state


def _wait_in_replay_planner(sim: _SonicSimConnection, policy: G1TeleopPolicy) -> None:
  sim_time, motion = sim.read_replay_sample()
  grounded_since = None
  planner = PicoControl(PicoMode.PLANNER)
  prompted = False
  print("[Replay] Planner Idle active. Waiting for a stable stance.", flush=True)
  while True:
    if sim.can_run_pose(already_active=False):
      if grounded_since is None:
        grounded_since = sim_time
      if prompted or sim_time - grounded_since + CONTROL_DT / 2 >= _REPLAY_IDLE_SECONDS:
        if not prompted:
          if sys.stdin.isatty():
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
          print(
            "[Replay] Press Enter to deploy the SMPL policy (Ctrl+C to cancel).",
            flush=True,
          )
          prompted = True
        if _read_enter(timeout=0):
          return
    else:
      grounded_since = None
    state = _replay_robot_state(sim_time, motion)
    sim_time, motion = sim.step_replay(policy.step(state, planner, sim_time))


def _run_replay(
  sim: _SonicSimConnection,
  policy: G1TeleopPolicy,
  clip: SmplReplayClip | MotionReplayClip,
  recorder: PicoTrajectoryRecorder | None,
  *,
  encoder: str = "smpl",
) -> None:
  _wait_in_replay_planner(sim, policy)
  sim_time, motion = sim.begin_replay_pose()
  start_time = sim_time
  frame_count = len(clip.frames)
  label = "G1 motion" if encoder == "g1" else "SMPL"
  print(
    f"[Replay] {clip.name}: {frame_count} {label} frames at {1 / CONTROL_DT:g} Hz.",
    flush=True,
  )
  for frame in range(frame_count):
    state = _replay_robot_state(sim_time, motion)
    control = PicoControl(PicoMode.POSE, clip.window(frame), pose_revision=0)
    targets = policy.step(state, control, sim_time)
    try:
      next_sample = sim.step_replay(targets)
    except (OSError, RuntimeError) as exc:
      raise RuntimeError(
        f"Replay of {clip.name} stopped at frame {frame + 1}/{frame_count}: {exc}"
      ) from exc
    if recorder is not None:
      reference = policy.smpl_reference
      assert reference is not None
      recorder.append(motion, reference)
    sim_time, motion = next_sample
  print(
    f"[Replay] Completed {frame_count} frames in {sim_time - start_time:.2f} s of simulation."
  )


def _check_real_replay_state(g1: _G1Connection, now: float) -> G1State:
  state = g1.state(now)
  if state is None:
    raise RuntimeError("LowState timed out during real G1 replay")
  if state.upright < MIN_UPRIGHT:
    raise RuntimeError("Excessive tilt during real G1 replay")
  return state


def _send_target(g1: _G1Connection, target: G1Targets) -> None:
  g1.send(G1_TARGET.pack(*target.q, *target.kp, *target.kd))


class _Revo2TriggerTracker:
  """Mirror revo2_trigger_bridge hysteresis + timeout state for diagnostic logs."""

  def __init__(
    self,
    *,
    close_threshold: float = 0.55,
    open_threshold: float = 0.45,
    timeout: float = 0.25,
  ) -> None:
    self._close_threshold = close_threshold
    self._open_threshold = open_threshold
    self._timeout_ms = timeout * 1000.0
    self.left_closed = False
    self.right_closed = False

  def update(self, control: PicoControl) -> Revo2TriggerDiagnostics:
    triggers = control.triggers
    age_ms = control.trigger_age_ms
    if triggers is None or age_ms is None or age_ms > self._timeout_ms:
      self.left_closed = False
      self.right_closed = False
      left, right = (0.0, 0.0) if triggers is None else triggers
      return Revo2TriggerDiagnostics(
        left_trigger=left,
        right_trigger=right,
        left_closed=False,
        right_closed=False,
        trigger_age_ms=age_ms,
        valid=False,
      )
    left, right = triggers
    self.left_closed = _revo2_trigger_requests_close(
      left, self.left_closed, self._close_threshold, self._open_threshold
    )
    self.right_closed = _revo2_trigger_requests_close(
      right, self.right_closed, self._close_threshold, self._open_threshold
    )
    return Revo2TriggerDiagnostics(
      left_trigger=left,
      right_trigger=right,
      left_closed=self.left_closed,
      right_closed=self.right_closed,
      trigger_age_ms=age_ms,
      valid=True,
    )


def _record_init_packet(
  diag_logger: RealDeployLogger | None,
  tick: float,
  state: G1State | None,
  packet: bytes,
  *,
  ready: bool,
  revo2_trigger: Revo2TriggerDiagnostics | None = None,
) -> None:
  if diag_logger is None or state is None or len(packet) != G1_TARGET.size:
    return
  unpacked = G1_TARGET.unpack(packet)
  n = len(_SONIC_INIT_Q)
  diag_logger.record(
    tick=tick,
    state=state,
    phase="init_hold" if ready else "init_ramp",
    mode="INIT",
    cmd_q=unpacked[:n],
    cmd_kp=unpacked[n : 2 * n],
    cmd_kd=unpacked[2 * n :],
    revo2_trigger=revo2_trigger,
  )


def _wait_in_real_replay_planner(
  g1: _G1Connection,
  policy: G1TeleopPolicy,
  clip_name: str,
  *,
  hold_seconds: float,
  prompt: str,
  diag_logger: RealDeployLogger | None = None,
  phase: str = "planner_idle",
) -> None:
  planner = PicoControl(PicoMode.PLANNER)
  started_at = time.monotonic()
  prompted = False
  while True:
    tick = time.monotonic()
    state = _check_real_replay_state(g1, tick)
    if not prompted and tick - started_at >= hold_seconds:
      if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
      print(prompt.format(clip=clip_name), flush=True)
      prompted = True
    if prompted and _read_enter(timeout=0):
      if diag_logger is not None:
        diag_logger.record_event(f"exit_{phase}", clip_name)
      return
    t0 = time.perf_counter()
    target = policy.step(state, planner, tick)
    step_ms = (time.perf_counter() - t0) * 1000.0
    _send_target(g1, target)
    if diag_logger is not None:
      diag_logger.record(
        tick=tick,
        state=state,
        phase=phase,
        mode="PLANNER",
        cmd_q=target.q,
        cmd_kp=target.kp,
        cmd_kd=target.kd,
        step_ms=step_ms,
        info=getattr(policy, "last_step_info", None),
      )
    time.sleep(max(0.0, tick + CONTROL_DT - time.monotonic()))


def _run_real_init_control(
  g1: _G1Connection,
  prompt: str,
  *,
  diag_logger: RealDeployLogger | None = None,
) -> None:
  """Match SONIC g1_deploy_onnx_ref InitControl (3s ramp) and WAIT_FOR_CONTROL hold."""
  startup = _SonicSimStartup(real=True)
  print(
    f"[Real Replay] InitControl active ({_SONIC_INIT_DURATION:g} s ramp to default standing pose).",
    flush=True,
  )
  prompted = False
  while True:
    tick = time.monotonic()
    state = _check_real_replay_state(g1, tick)
    was_ready = startup.ready
    packet = startup.command(state)
    g1.send(packet)
    _record_init_packet(diag_logger, tick, state, packet, ready=was_ready)
    if startup.ready and not was_ready:
      if diag_logger is not None:
        diag_logger.record_event("init_done")
      if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
      print(prompt, flush=True)
      prompted = True
    if prompted and _read_enter(timeout=0):
      if diag_logger is not None:
        diag_logger.record_event("enter_planner_idle")
      time.sleep(max(0.0, tick + CONTROL_DT - time.monotonic()))
      return
    time.sleep(max(0.0, tick + CONTROL_DT - time.monotonic()))


def _run_real_replay(
  g1: _G1Connection,
  policy: G1TeleopPolicy,
  clip: SmplReplayClip | MotionReplayClip,
  diag_logger: RealDeployLogger | None = None,
  *,
  encoder: str = "smpl",
) -> None:
  frame_count = len(clip.frames)
  label = "G1" if encoder == "g1" else "SMPL"
  pose_phase = "g1_motion" if encoder == "g1" else "smpl_pose"
  print("[Real Replay] Waiting for LowState from G1.", flush=True)
  while True:
    tick = time.monotonic()
    state = g1.state(tick)
    if state is not None:
      break
    time.sleep(CONTROL_DT)

  if sys.stdin.isatty():
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
  print(
    f"[Real Replay] LowState ready for {clip.name} ({frame_count} frames, {label} encoder). "
    "Ensure G1 is safely supported on the hoist, then press Enter to release built-in mode and run 3s InitControl (Ctrl+C to cancel).",
    flush=True,
  )
  while True:
    tick = time.monotonic()
    state = g1.state(tick)
    if _read_enter(timeout=CONTROL_DT):
      if state is None:
        raise RuntimeError("LowState timed out before starting InitControl")
      if state.upright < MIN_UPRIGHT:
        raise RuntimeError("G1 is not upright; aborting before engaging InitControl")
      break

  print("[Real Replay] Releasing G1 built-in motion mode...", flush=True)
  g1.acquire()
  if diag_logger is not None:
    diag_logger.record_event("acquired_mode")
  exit_reason = "completed"
  try:
    _run_real_init_control(
      g1,
      "[Real Replay] Init Done. Holding default standing pose. "
      "Lower G1 so both feet rest on the ground, then press Enter to start Planner Idle (Ctrl+C to damp and exit).",
      diag_logger=diag_logger,
    )
    policy.seed_command(_SONIC_INIT_Q, _SONIC_INIT_KP, _SONIC_INIT_KD)
    idle_name = getattr(policy, "standing_policy_name", "Planner Idle")
    print(
      f"[Real Replay] Planner Idle active ({idle_name}). Holding stance for {_REPLAY_IDLE_SECONDS:g} s.",
      flush=True,
    )
    _wait_in_real_replay_planner(
      g1,
      policy,
      clip.name,
      hold_seconds=_REPLAY_IDLE_SECONDS,
      prompt=f"[Real Replay] Press Enter to deploy {label} policy for {{clip}} (Ctrl+C to damp and exit).",
      diag_logger=diag_logger,
      phase="planner_idle",
    )
    print(
      f"[Real Replay] {clip.name}: {frame_count} {label} frames at {1 / CONTROL_DT:g} Hz.",
      flush=True,
    )
    if diag_logger is not None:
      diag_logger.record_event(f"enter_{pose_phase}", clip.name)
    started = time.monotonic()
    for frame in range(frame_count):
      tick = time.monotonic()
      state = _check_real_replay_state(g1, tick)
      control = PicoControl(PicoMode.POSE, clip.window(frame), pose_revision=0)
      t0 = time.perf_counter()
      target = policy.step(state, control, tick)
      step_ms = (time.perf_counter() - t0) * 1000.0
      _send_target(g1, target)
      if diag_logger is not None:
        smpl_diag = (
          SmplInputDiagnostics(
            window=control.window,
            reference=getattr(policy, "smpl_reference", None),
            pose_frame=frame,
            pose_revision=0,
            pose_held=False,
            pose_age_ms=0.0,
          )
          if encoder == "smpl" and control.window is not None
          else None
        )
        diag_logger.record(
          tick=tick,
          state=state,
          phase=pose_phase,
          mode="POSE",
          cmd_q=target.q,
          cmd_kp=target.kp,
          cmd_kd=target.kd,
          step_ms=step_ms,
          info=getattr(policy, "last_step_info", None),
          smpl_input=smpl_diag,
        )
      time.sleep(max(0.0, tick + CONTROL_DT - time.monotonic()))
    elapsed = time.monotonic() - started
    print(
      f"[Real Replay] Completed {frame_count} frames in {elapsed:.2f} s. "
      "Returning to Planner Idle.",
      flush=True,
    )
    if diag_logger is not None:
      diag_logger.record_event("enter_post_idle", clip.name)
    _wait_in_real_replay_planner(
      g1,
      policy,
      clip.name,
      hold_seconds=0.0,
      prompt="[Real Replay] Holding Planner Idle. Support G1, then press Enter or Ctrl+C to damp and exit.",
      diag_logger=diag_logger,
      phase="post_idle",
    )
  except KeyboardInterrupt:
    exit_reason = "keyboard_interrupt"
    raise
  except BaseException as exc:
    exit_reason = f"{type(exc).__name__}: {exc}"
    raise
  finally:
    try:
      g1.send(G1_STOP)
    except (BrokenPipeError, ConnectionResetError):
      pass
    policy.reset()
    if diag_logger is not None:
      diag_logger.close(exit_reason=exit_reason)


def _run_loop(
  receiver: PicoReceiver,
  g1: _G1Connection,
  policy: G1TeleopPolicy,
  sim: _SonicSimConnection | None,
  recorder: PicoTrajectoryRecorder | None = None,
  feedback: zmq.Socket | None = None,
  diag_logger: RealDeployLogger | None = None,
  revo2: _Revo2BridgeConnection | None = None,
  revo2_trigger_cfg: tuple[float, float, float] = (0.55, 0.45, 0.25),
) -> None:
  if feedback is not None:
    from supermimic.utils.g1_feedback import send_feedback

  mode = PicoMode.OFF
  needs_stop = False
  ready = False
  startup = _SonicSimStartup(real=sim is None)
  real_init_confirmed = sim is not None
  real_init_prompted = False
  real_init_wait_for_off = False
  pico_connected_logged = False
  start_queued = False
  waiting_for_ground = False
  record_revision = None
  last_sample_time = None
  trigger_tracker = _Revo2TriggerTracker(
    close_threshold=revo2_trigger_cfg[0],
    open_threshold=revo2_trigger_cfg[1],
    timeout=revo2_trigger_cfg[2],
  )
  if sim is None:
    print("[G1] Waiting for LowState from G1.", flush=True)
  else:
    print("[G1] Waiting for LowState and a PICO start chord.")
  exit_reason = "completed"
  try:
    while True:
      tick = time.monotonic()
      if sim is not None and not sim.poll():
        print("[G1] SONIC MuJoCo closed. Exiting control.", flush=True)
        return
      if revo2 is not None and not revo2.poll():
        raise RuntimeError(
          f"Revo2 trigger bridge exited ({revo2.exit_code()}); stopping robot controller"
        )
      control = receiver.poll(allow_buffered_pose=sim is not None)
      if (
        sim is None
        and not pico_connected_logged
        and getattr(receiver, "connected", False)
      ):
        pico_connected_logged = True
        print("[G1] PICO publisher connected.", flush=True)
        if diag_logger is not None:
          diag_logger.record_event("pico_connected")
      trigger_diag = trigger_tracker.update(control) if diag_logger is not None else None
      if real_init_confirmed and control.stop_requested:
        if sim is not None and mode == PicoMode.POSE:
          sim.set_pose(False)
        g1.send(G1_STOP)
        print("[G1] PICO stop chord received. Exiting control.", flush=True)
        exit_reason = "pico_stop"
        return
      state = g1.state(
        tick, SONIC_INIT_STATE_TIMEOUT if sim is not None and startup else STATE_TIMEOUT
      )
      if feedback is not None and state is not None:
        send_feedback(feedback, state.q, state.quat)
      if state is not None and not ready:
        if sim is not None:
          print("[G1] LowState ready. Initializing SONIC's default pose.")
        elif not real_init_confirmed and not real_init_prompted:
          if sys.stdin.isatty():
            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
          print(
            "[G1] LowState ready. Ensure G1 is safely supported on the hoist, "
            "then press Enter to release built-in mode and run 3s InitControl (Ctrl+C to cancel).",
            flush=True,
          )
          real_init_prompted = True
      elif state is None and ready:
        print("[G1] LowState timed out.", flush=True)
      ready = state is not None
      if not real_init_confirmed:
        if real_init_prompted and _read_enter(timeout=0):
          if state is None:
            raise RuntimeError("LowState timed out before starting InitControl")
          if state.upright < MIN_UPRIGHT:
            raise RuntimeError("G1 is not upright; aborting before engaging InitControl")
          print("[G1] Releasing G1 built-in motion mode...", flush=True)
          g1.acquire()
          if diag_logger is not None:
            diag_logger.record_event("acquired_mode")
          print(
            f"[G1] InitControl active ({_SONIC_INIT_DURATION:g} s ramp to default standing pose).",
            flush=True,
          )
          real_init_confirmed = True
        time.sleep(max(0.0, tick + CONTROL_DT - time.monotonic()))
        continue
      if startup is not None:
        if sim is None and (state is None or state.upright < MIN_UPRIGHT):
          try:
            g1.send(G1_STOP)
          except (BrokenPipeError, ConnectionResetError):
            pass
          raise RuntimeError(
            "Lost LowState during real G1 InitControl"
            if state is None
            else "Excessive tilt during real G1 InitControl"
          )
        if startup.ready and state is None:
          raise RuntimeError("Lost LowState while waiting for the PICO start chord")
        if real_init_wait_for_off and control.mode == PicoMode.OFF:
          real_init_wait_for_off = False
          print(
            "[G1] PICO is OFF. Lower G1 onto its feet, then press A+B+X+Y to start Planner (idle).",
            flush=True,
          )
        stopped = start_queued and control.mode == PicoMode.OFF
        hold_for_init = (
          not startup.ready
          or control.mode == PicoMode.OFF
          or (sim is None and real_init_wait_for_off)
        )
        if not stopped and hold_for_init:
          start_queued = sim is not None and control.mode != PicoMode.OFF
          was_ready = startup.ready
          packet = startup.command(state)
          if packet:
            g1.send(packet)
            if sim is None:
              _record_init_packet(
                diag_logger,
                tick,
                state,
                packet,
                ready=was_ready,
                revo2_trigger=trigger_diag,
              )
          if startup.ready and not was_ready:
            if sim is None:
              if diag_logger is not None:
                diag_logger.record_event("init_done")
              if control.mode != PicoMode.OFF:
                real_init_wait_for_off = True
                print(
                  "[G1] Init Done, but PICO was already active before Init Done. "
                  "Keeping InitControl hold; press A+B+X+Y to stop and exit, or return PICO to OFF first.",
                  flush=True,
                )
              else:
                print(
                  "[G1] Init Done. Holding default standing pose. "
                  "Lower G1 onto its feet, then press A+B+X+Y to start Planner (idle).",
                  flush=True,
                )
            else:
              print("[G1] Init Done. A+B+X+Y starts Planner (idle).")
          time.sleep(max(0.0, tick + CONTROL_DT - time.monotonic()))
          continue
        if sim is None:
          policy.seed_command(_SONIC_INIT_Q, _SONIC_INIT_KP, _SONIC_INIT_KD)
          if diag_logger is not None:
            diag_logger.record_event("enter_planner_idle")
        startup = None

      if control.mode == PicoMode.OFF:
        needs_stop = False
      elif state is None:
        needs_stop = True
      elif state.upright < MIN_UPRIGHT:
        if not needs_stop:
          print("[G1] Excessive tilt. Stop before re-engaging.")
        needs_stop = True

      next_mode = PicoMode.OFF if needs_stop or state is None else control.mode
      wait_for_ground = (
        sim is not None
        and next_mode == PicoMode.POSE
        and not sim.can_run_pose(already_active=mode == PicoMode.POSE)
      )
      if wait_for_ground:
        next_mode = PicoMode.PLANNER
        control = PicoControl(next_mode)
        if not waiting_for_ground:
          print("[G1] Pose queued until the band is released and both feet settle.")
      waiting_for_ground = wait_for_ground
      if next_mode != mode:
        if sim is not None and (next_mode == PicoMode.POSE) != (mode == PicoMode.POSE):
          sim.set_pose(next_mode == PicoMode.POSE)
        print(
          f"[G1] {next_mode.name}{' (idle)' if next_mode == PicoMode.PLANNER else ''}",
          flush=True,
        )
        if diag_logger is not None:
          diag_logger.record_event("mode_change", next_mode.name)
        if next_mode == PicoMode.OFF:
          policy.reset()
        mode = next_mode

      if mode == PicoMode.OFF:
        g1.send(G1_STOP)
      else:
        assert state is not None
        t0 = time.perf_counter()
        target = policy.step(state, control, tick)
        step_ms = (time.perf_counter() - t0) * 1000.0
        packet = G1_TARGET.pack(*target.q, *target.kp, *target.kd)
        if control.hands is not None:
          packet += G1_HANDS.pack(*control.hands[0], *control.hands[1])
        g1.send(packet)
        if diag_logger is not None:
          smpl_diag = (
            SmplInputDiagnostics(
              window=control.window,
              reference=getattr(policy, "smpl_reference", None),
              pose_frame=control.pose_frame,
              pose_revision=control.pose_revision,
              pose_held=control.pose_held,
              pose_age_ms=control.pose_age_ms,
            )
            if mode == PicoMode.POSE and control.window is not None
            else None
          )
          diag_logger.record(
            tick=tick,
            state=state,
            phase="smpl_pose" if mode == PicoMode.POSE else "planner_idle",
            mode=mode.name,
            cmd_q=target.q,
            cmd_kp=target.kp,
            cmd_kd=target.kd,
            step_ms=step_ms,
            info=getattr(policy, "last_step_info", None),
            smpl_input=smpl_diag,
            revo2_trigger=trigger_diag,
          )
      if recorder is not None and sim is not None:
        sample = sim.motion_sample
        revision = control.pose_revision if mode == PicoMode.POSE else None
        if mode != PicoMode.POSE or revision != record_revision:
          recorder.finish_clip()
          last_sample_time = None
        record_revision = revision
        if mode == PicoMode.POSE and sample is not None:
          sim_time, motion = sample
          if last_sample_time is not None and sim_time < last_sample_time:
            recorder.finish_clip()
          reference = policy.smpl_reference
          if sim_time != last_sample_time and reference is not None:
            recorder.append(motion, reference)
            last_sample_time = sim_time
      time.sleep(max(0.0, tick + CONTROL_DT - time.monotonic()))
  except KeyboardInterrupt:
    exit_reason = "keyboard_interrupt"
    raise
  except BaseException as exc:
    exit_reason = f"{type(exc).__name__}: {exc}"
    raise
  finally:
    if sim is None and exit_reason != "pico_stop":
      try:
        g1.send(G1_STOP)
      except (BrokenPipeError, ConnectionResetError):
        pass
    if diag_logger is not None:
      diag_logger.close(exit_reason=exit_reason)


def _build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sonic-root", type=Path)
  parser.add_argument(
    "--sdk-python", type=Path, help="Unitree SDK interpreter on the physical G1"
  )
  parser.add_argument(
    "--smpl-checkpoint",
    "--checkpoint",
    dest="smpl_checkpoint",
    type=Path,
    default=DEFAULT_DEPLOY_CHECKPOINT,
  )
  parser.add_argument(
    "--encoder",
    choices=("smpl", "g1"),
    default="smpl",
    help="SuperMimic pose encoder for dataset replay ('smpl' or 'g1'; default: smpl)",
  )
  parser.add_argument(
    "--record-dir", type=Path, help="Save SMPL input and measured G1 states for replay"
  )
  parser.add_argument(
    "--action-noise",
    type=float,
    default=0.0,
    help="Gaussian action noise standard deviation in simulation (default: 0)",
  )
  parser.add_argument(
    "--planner-checkpoint",
    "--idle-motion-dir",
    "--idle-clip",
    dest="legacy_idle_options",
    action="append",
    help=argparse.SUPPRESS,
  )
  reference = parser.add_mutually_exclusive_group()
  reference.add_argument("--pico-endpoint", default="tcp://127.0.0.1:5556")
  reference.add_argument(
    "--motion-file", type=Path, help="Packed SMPL dataset directory for SONIC replay"
  )
  parser.add_argument(
    "--clip", help="Name of the dataset clip to replay with --motion-file"
  )
  parser.add_argument(
    "--feedback-bind", help="Publish measured G1 state to the PICO host"
  )
  parser.add_argument("--target", choices=("sim", "real"), default="sim")
  parser.add_argument(
    "--interface", help="Robot-facing Ethernet interface for --target real"
  )
  parser.add_argument("--device")
  parser.add_argument(
    "--backend",
    choices=("auto", "trt", "cpu"),
    default=None,
    help="Inference backend for real G1 deployment ('auto', 'trt', or 'cpu'; default: auto on real, cpu on sim)",
  )
  parser.add_argument(
    "--fp16",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Use FP16 TensorRT precision (default: False, matching SONIC FP32 policy)",
  )
  parser.add_argument("--dex3", action=argparse.BooleanOptionalAction, default=None)
  parser.add_argument(
    "--hand-type",
    choices=("none", "dex3", "revo2"),
    default=None,
    help="Real-robot hand backend ('none', 'dex3', or 'revo2'; revo2 disables Unitree Dex3 DDS)",
  )
  parser.add_argument(
    "--revo2-left-port",
    default=os.environ.get("REVO2_LEFT_PORT", "/dev/ttyUSB0"),
    help="BrainCo Revo2 left hand Modbus serial device (default: $REVO2_LEFT_PORT or /dev/ttyUSB0)",
  )
  parser.add_argument(
    "--revo2-right-port",
    default=os.environ.get("REVO2_RIGHT_PORT", "/dev/ttyUSB1"),
    help="BrainCo Revo2 right hand Modbus serial device (default: $REVO2_RIGHT_PORT or /dev/ttyUSB1)",
  )
  parser.add_argument(
    "--revo2-left-id",
    default="auto",
    help="BrainCo Revo2 left Modbus device ID or 'auto' (default: auto)",
  )
  parser.add_argument(
    "--revo2-right-id",
    default="auto",
    help="BrainCo Revo2 right Modbus device ID or 'auto' (default: auto)",
  )
  parser.add_argument(
    "--revo2-baudrate",
    type=int,
    default=460800,
    help="BrainCo Revo2 Modbus baud rate when ID is explicit (default: 460800)",
  )
  parser.add_argument(
    "--revo2-speed",
    type=int,
    default=1000,
    help="BrainCo Revo2 normalized motor speed 0-1000 (default: 1000)",
  )
  parser.add_argument(
    "--revo2-close-position",
    type=int,
    default=1000,
    help="BrainCo Revo2 normalized closed target 0-1000 (default: 1000)",
  )
  parser.add_argument(
    "--revo2-close-threshold",
    type=float,
    default=0.55,
    help="Analog trigger threshold to close a Revo2 hand (default: 0.55)",
  )
  parser.add_argument(
    "--revo2-open-threshold",
    type=float,
    default=0.45,
    help="Analog trigger threshold to open a closed Revo2 hand (default: 0.45)",
  )
  parser.add_argument(
    "--revo2-timeout",
    type=float,
    default=0.25,
    help="Open both Revo2 hands if trigger data is absent for this many seconds (default: 0.25)",
  )
  parser.add_argument(
    "--revo2-python",
    type=Path,
    help="Python interpreter with bc-stark-sdk and pyzmq for the Revo2 bridge (default: current Python)",
  )
  parser.add_argument(
    "--diag-log-dir",
    type=Path,
    help="Directory for real-robot state/action diagnostic trajectory logs (defaults to logs/real_deploy/<timestamp> on --target real)",
  )
  return parser


def _resolve_hand_config(
  parser: argparse.ArgumentParser, cfg: argparse.Namespace
) -> tuple[str, bool | None]:
  """Validate hand backend flags and return ``(hand_type, dex3_flag)``."""
  real = cfg.target == "real"
  hand_type = cfg.hand_type
  dex3_flag = cfg.dex3
  if hand_type == "dex3":
    if dex3_flag is False:
      parser.error("--hand-type dex3 conflicts with --no-dex3")
    dex3_flag = True
  elif hand_type == "none":
    if dex3_flag is True:
      parser.error("--hand-type none conflicts with --dex3")
    dex3_flag = False
  elif hand_type == "revo2":
    if dex3_flag is True:
      parser.error("--hand-type revo2 cannot be combined with --dex3")
    if not real:
      parser.error("--hand-type revo2 is restricted to real-robot deployment (--target real)")
    if cfg.motion_file is not None:
      parser.error("--hand-type revo2 requires live PICO teleoperation (cannot be used with --motion-file)")
    if not 0.0 <= cfg.revo2_open_threshold < cfg.revo2_close_threshold <= 1.0:
      parser.error("Revo2 thresholds must satisfy 0 <= open < close <= 1")
    if not isfinite(cfg.revo2_timeout) or cfg.revo2_timeout <= 0.0:
      parser.error("--revo2-timeout must be positive")
    for name in ("revo2_speed", "revo2_close_position"):
      value = getattr(cfg, name)
      if not 0 <= value <= 1000:
        parser.error(f"--{name.replace('_', '-')} must be in [0, 1000]")
    for flag, raw in (("--revo2-left-id", cfg.revo2_left_id), ("--revo2-right-id", cfg.revo2_right_id)):
      try:
        _parse_revo2_device_id(raw)
      except argparse.ArgumentTypeError as exc:
        parser.error(f"{flag}: {exc}")
    if cfg.revo2_left_port == cfg.revo2_right_port:
      parser.error("--revo2-left-port and --revo2-right-port must be different")
    dex3_flag = False
  else:
    hand_type = "dex3" if dex3_flag else "none"
  return hand_type, dex3_flag


def main() -> None:
  parser = _build_parser()
  cfg = parser.parse_args()

  real = cfg.target == "real"
  hand_type, dex3_flag = _resolve_hand_config(parser, cfg)
  if (cfg.motion_file is None) != (cfg.clip is None):
    parser.error("--motion-file and --clip must be used together")
  if cfg.encoder == "g1" and cfg.motion_file is None:
    parser.error("--encoder g1 requires --motion-file and --clip")
  if cfg.encoder == "g1" and cfg.record_dir is not None:
    parser.error("--record-dir currently requires --encoder smpl")
  if cfg.feedback_bind and (not real or cfg.motion_file is not None):
    parser.error("--feedback-bind requires real PICO teleoperation")
  if real and (not cfg.interface or cfg.interface == "lo"):
    parser.error("--target real requires a robot-facing Ethernet --interface")
  if not real and cfg.interface not in (None, "lo"):
    parser.error("Simulation uses the loopback interface (lo)")
  if not isfinite(cfg.action_noise) or cfg.action_noise < 0.0:
    parser.error("action noise must be finite and nonnegative")
  if real and (cfg.record_dir is not None or cfg.action_noise > 0.0):
    parser.error("--record-dir and action noise require simulation")
  if cfg.sonic_root is None:
    parser.error("--sonic-root is required for SONIC deployment")
  sonic = cfg.sonic_root.expanduser().resolve()
  if cfg.sdk_python and not real:
    parser.error("--sdk-python requires --target real")
  sdk_python = (
    (cfg.sdk_python or sonic / ".venv_teleop/bin/python").expanduser().absolute()
  )
  if not sdk_python.is_file():
    parser.error(f"Unitree SDK interpreter is missing: {sdk_python}")
  revo2_python = (
    cfg.revo2_python.expanduser().absolute()
    if cfg.revo2_python is not None
    else Path(sys.executable).absolute()
  )
  if hand_type == "revo2":
    if not revo2_python.is_file():
      parser.error(f"Revo2 Python interpreter is missing: {revo2_python}")
    try:
      _validate_revo2_ports(cfg.revo2_left_port, cfg.revo2_right_port)
    except RuntimeError as exc:
      parser.error(str(exc))
  replay: SmplReplayClip | MotionReplayClip | None = None
  if cfg.motion_file is not None:
    try:
      if cfg.encoder == "g1":
        replay = MotionReplayClip.load(cfg.motion_file.expanduser(), cfg.clip)
      else:
        replay = SmplReplayClip.load(
          cfg.motion_file.expanduser(), cfg.clip, include_wrist="auto"
        )
    except (OSError, ValueError) as exc:
      parser.error(str(exc))
  device = cfg.device or "cpu"
  backend = cfg.backend or ("auto" if real else "cpu")
  if not real and backend == "trt":
    parser.error("--backend trt requires --target real")
  if device == "cpu":
    if real:
      # Leave 2 cores for the 500 Hz Unitree DDS bridge and OS on Jetson Orin.
      torch.set_num_threads(max(2, min(6, (os.cpu_count() or 4) - 2)))
    else:
      torch.set_num_threads(2)

  if cfg.legacy_idle_options:
    print("[G1] Planner (idle) uses the standing model in the SONIC checkout.")
  try:
    if replay is not None and not real:
      print(
        f"[Replay] Start deployment for {replay.name}? Press Enter to start Planner Idle (Ctrl+C to cancel).",
        flush=True,
      )
      while not _read_enter(timeout=None):
        pass
    policy = G1TeleopPolicy(
      sonic,
      cfg.smpl_checkpoint.expanduser(),
      device,
      action_noise=cfg.action_noise,
      simulation=not real,
      pose_encoder=cfg.encoder,
      backend=backend,
      use_fp16=cfg.fp16,
    )
    if real and policy.inference_backend.startswith("tensorrt"):
      # Neural inference runs on GPU; 1 CPU thread avoids OpenMP sync spikes on tiny tensors.
      torch.set_num_threads(1)
    if isinstance(replay, SmplReplayClip):
      if policy.smpl_include_wrist:
        if replay.frames.shape[-1] != SMPL_WRIST_FRAME_DIM:
          raise ValueError(
            f"SMPL checkpoint requires 6-DOF wrist angles, but clip {replay.name!r} "
            f"in {cfg.motion_file} has no smpl_wrist.npy or joint_pos.npy"
          )
      elif replay.frames.shape[-1] != SMPL_FRAME_DIM:
        replay = SmplReplayClip(replay.name, replay.frames[:, :SMPL_FRAME_DIM])
    diag_logger = None
    if real:
      print(
        f"[G1] Idle policy: {policy.standing_policy_name}; "
        f"pose encoder: {cfg.encoder} ({cfg.smpl_checkpoint.expanduser()}); "
        f"backend: {policy.inference_backend}; hand: {hand_type}; "
        f"model: {policy.hand_model}; smpl_wrist: {policy.smpl_include_wrist}",
        flush=True,
      )
      if replay is None:
        print(
          f"[G1] PICO endpoint: {cfg.pico_endpoint}; feedback bind: {cfg.feedback_bind}",
          flush=True,
        )
      log_dir = cfg.diag_log_dir or default_real_log_dir()
      metadata = {
        "target": cfg.target,
        "interface": cfg.interface,
        "pico_endpoint": cfg.pico_endpoint if replay is None else None,
        "feedback_bind": cfg.feedback_bind,
        "hand_type": hand_type,
        "hand_model": policy.hand_model,
        "smpl_include_wrist": policy.smpl_include_wrist,
        "idle_policy": policy.standing_policy_name,
        "encoder": cfg.encoder,
        "inference_backend": policy.inference_backend,
        "clip": replay.name if replay is not None else None,
        "sonic_root": str(sonic),
        "checkpoint": str(cfg.smpl_checkpoint.expanduser()),
        "smpl_checkpoint": str(cfg.smpl_checkpoint.expanduser()),
        "torch_threads": torch.get_num_threads(),
      }
      if hand_type == "revo2":
        metadata.update(
          {
            "revo2_left_port": cfg.revo2_left_port,
            "revo2_right_port": cfg.revo2_right_port,
            "revo2_left_id": cfg.revo2_left_id,
            "revo2_right_id": cfg.revo2_right_id,
            "revo2_timeout": cfg.revo2_timeout,
            "revo2_close_threshold": cfg.revo2_close_threshold,
            "revo2_open_threshold": cfg.revo2_open_threshold,
          }
        )
      diag_logger = RealDeployLogger(
        log_dir, metadata=metadata, smpl_frame_dim=policy.smpl_frame_dim
      )
      print(f"[Real Log] Will save deployment trajectory to {log_dir}", flush=True)
    with ExitStack() as stack:
      stack.enter_context(closing(policy))
      recorder = None
      if cfg.record_dir is not None:
        joints = policy.joint_names if replay is None else G1_JOINTS
        recorder = stack.enter_context(
          closing(PicoTrajectoryRecorder(cfg.record_dir, joints))
        )
      receiver = (
        stack.enter_context(
          closing(
            PicoReceiver(
              cfg.pico_endpoint,
              subscribe_triggers=real,
              include_wrist=policy.smpl_include_wrist,
            )
          )
        )
        if replay is None
        else None
      )
      feedback = None
      if cfg.feedback_bind:
        feedback = stack.enter_context(zmq.Context.instance().socket(zmq.PUB))
        feedback.setsockopt(zmq.LINGER, 0)
        feedback.setsockopt(zmq.SNDHWM, 1)
        try:
          feedback.bind(cfg.feedback_bind)
        except zmq.ZMQError as exc:
          if exc.errno == errno.EADDRINUSE:
            raise RuntimeError(
              f"Feedback port {cfg.feedback_bind} is already in use; "
              "another deploy_pico process may already be running. "
              "Stop the existing controller safely before starting a new one."
            ) from exc
          raise
      sim = None
      dex3 = bool(dex3_flag)
      if not real:
        sim = stack.enter_context(
          closing(
            _SonicSimConnection(
              policy.pose_sim_inertials,
              policy.pose_sim_ankle_inertia,
              policy.pose_sim_effort_limits,
              record_joints=(
                policy.joint_names if recorder is not None and replay is None else None
              ),
              replay=replay is not None,
            )
          )
        )
        if dex3_flag is not None and dex3_flag != sim.dex3:
          parser.error(
            "Match the simulator's hand setting (--with-hands or --no-with-hands)"
          )
        dex3 = sim.dex3
      if replay is not None and not real:
        assert sim is not None
        _run_replay(sim, policy, replay, recorder, encoder=cfg.encoder)
        return
      revo2 = None
      if hand_type == "revo2":
        # Start and verify BrainCo Revo2 hands (commanding both open) before
        # starting the body controller, matching SONIC deploy.sh.
        revo2 = stack.enter_context(
          closing(
            _Revo2BridgeConnection(
              python_exe=revo2_python,
              zmq_endpoint=cfg.pico_endpoint,
              left_port=cfg.revo2_left_port,
              right_port=cfg.revo2_right_port,
              left_id=cfg.revo2_left_id,
              right_id=cfg.revo2_right_id,
              baudrate=cfg.revo2_baudrate,
              speed=cfg.revo2_speed,
              close_position=cfg.revo2_close_position,
              close_threshold=cfg.revo2_close_threshold,
              open_threshold=cfg.revo2_open_threshold,
              timeout=cfg.revo2_timeout,
            )
          )
        )
      g1 = stack.enter_context(
        closing(_G1Connection(sonic, cfg.interface or "lo", real, dex3, sdk_python))
      )
      if replay is not None:
        _run_real_replay(
          g1, policy, replay, diag_logger=diag_logger, encoder=cfg.encoder
        )
        return
      assert receiver is not None
      _run_loop(
        receiver,
        g1,
        policy,
        sim,
        recorder,
        feedback,
        diag_logger=diag_logger,
        revo2=revo2,
        revo2_trigger_cfg=(
          cfg.revo2_close_threshold,
          cfg.revo2_open_threshold,
          cfg.revo2_timeout,
        ),
      )
  except KeyboardInterrupt:
    pass
  except EOFError:
    if replay is not None:
      print("[Replay] Terminal input closed. Replay cancelled.", flush=True)
    else:
      print("[G1] Terminal input closed. Control cancelled.", flush=True)


if __name__ == "__main__":
  main()
