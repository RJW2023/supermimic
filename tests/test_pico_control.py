import json
import socket
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import numpy as np
import pytest
import torch

from supermimic.utils.pico_protocol import (
  PICO_TIMEOUT,
  PicoButtons,
  PicoMessage,
  PicoMode,
)

RELEASED = (False, False, False, False)
FOUR = (True, True, True, True)
POSE_CHORD = (True, False, True, False)


def test_pico_buttons_only_toggle_planner_and_pose_until_stopped():
  buttons = PicoButtons()
  assert buttons.update(POSE_CHORD, True, 0.0) == PicoMode.OFF
  assert buttons.update(POSE_CHORD, True, 0.2) == PicoMode.OFF
  assert buttons.update(FOUR, True, 0.3) == PicoMode.PLANNER
  # Holding or partially releasing A+B+X+Y into A+X must not trigger POSE
  # because ax_pressed was already True (rising-edge detection matches SONIC).
  assert buttons.update(FOUR, True, 0.4) == PicoMode.PLANNER
  assert buttons.update(POSE_CHORD, True, 0.6) == PicoMode.PLANNER
  assert buttons.update(RELEASED, True, 0.7) == PicoMode.PLANNER

  # Immediate rising-edge toggle PLANNER <-> POSE on A+X (no 0.08 s hold delay).
  assert buttons.update(POSE_CHORD, True, 1.0) == PicoMode.POSE
  assert buttons.update(POSE_CHORD, True, 1.02) == PicoMode.POSE
  # Tracking blips never auto-drop POSE or PLANNER to OFF (matches SONIC).
  assert buttons.update(RELEASED, False, 1.04) == PicoMode.POSE
  assert buttons.update(POSE_CHORD, True, 1.06) == PicoMode.PLANNER
  assert buttons.update(RELEASED, False, 1.08) == PicoMode.PLANNER

  # Even if A+X lands one tick before B+Y while pressing A+B+X+Y,
  # the rising edge of four-button chord immediately stops from POSE -> OFF.
  assert buttons.update(POSE_CHORD, True, 1.7) == PicoMode.POSE
  assert buttons.update(FOUR, True, 1.72) == PicoMode.OFF
  assert buttons.stop_requested
  assert buttons.update(FOUR, False, 2.0) == PicoMode.OFF
  assert buttons.update(FOUR, True, 2.1) == PicoMode.OFF

  # Partial release of B+Y resets four-button edge; next A+B+X+Y starts PLANNER
  # (even if tracking is absent, matching SONIC) and a 2nd A+B+X+Y from PLANNER stops.
  assert buttons.update(POSE_CHORD, True, 2.2) == PicoMode.OFF
  assert buttons.update(FOUR, False, 2.3) == PicoMode.PLANNER
  assert not buttons.stop_requested
  assert buttons.update(RELEASED, True, 2.4) == PicoMode.PLANNER
  assert buttons.update(FOUR, True, 2.5) == PicoMode.OFF
  assert buttons.stop_requested


def test_receiver_reports_only_a_new_stop_chord():
  pytest.importorskip("zmq")
  from supermimic.utils.pico_input import PicoReceiver

  session = uuid4().bytes
  off = PicoMessage(session, 2, PicoMode.OFF, stop_requested=True)
  stop = PicoMessage.unpack(off.pack())
  assert stop == off
  with closing(PicoReceiver(f"inproc://test-stop-pico-{uuid4().hex}")) as receiver:
    update = receiver._update
    assert not update(PicoMessage(session, 0, PicoMode.OFF), 1.0).stop_requested
    assert (
      update(PicoMessage(session, 1, PicoMode.PLANNER), 1.02).mode == PicoMode.PLANNER
    )
    assert update(stop, 1.04).stop_requested
    assert not update(stop, 1.06).stop_requested
    assert (
      update(PicoMessage(session, 3, PicoMode.PLANNER), 1.08).mode == PicoMode.PLANNER
    )
    loss = update(PicoMessage(session, 4, PicoMode.OFF), 1.1)
    assert loss.mode == PicoMode.OFF and not loss.stop_requested

  with closing(PicoReceiver(f"inproc://test-restart-pico-{uuid4().hex}")) as receiver:
    assert not receiver._update(stop, 1.12).stop_requested
    assert (
      receiver._update(PicoMessage(session, 3, PicoMode.PLANNER), 1.14).mode
      == PicoMode.PLANNER
    )


def test_pico_holds_last_pose_and_planner_on_timeout_until_explicit_stop():
  pytest.importorskip("zmq")
  from supermimic.utils.pico_input import PicoReceiver
  from tests.test_sonic_pose import _pose_packet

  session = uuid4().bytes
  idle = PicoMessage(session, 1, PicoMode.PLANNER)
  with closing(PicoReceiver(f"inproc://test-managed-pico-{uuid4().hex}")) as receiver:
    update = receiver._update
    # Must observe OFF in the session before accepting active modes.
    assert update(idle, 1.0).mode == PicoMode.OFF
    assert update(PicoMessage(session, 0, PicoMode.OFF), 1.01).mode == PicoMode.OFF
    # A restarted publisher starts with OFF in its own session.
    session = uuid4().bytes
    assert update(PicoMessage(session, 0, PicoMode.OFF), 1.02).mode == PicoMode.OFF
    assert (
      update(PicoMessage(session, 1, PicoMode.PLANNER), 1.03).mode == PicoMode.PLANNER
    )
    # Heartbeat gap while in PLANNER keeps standing instead of dropping to OFF.
    assert update(None, 1.03 + PICO_TIMEOUT * 4).mode == PicoMode.PLANNER

    partial = PicoMessage(session, 2, PicoMode.POSE, _pose_packet(0, 5))
    assert update(partial, 2.2).mode == PicoMode.PLANNER
    full = PicoMessage(session, 2, PicoMode.POSE, _pose_packet(5, 5))
    control = update(PicoMessage.unpack(full.pack()), 2.24)
    assert control.mode == PicoMode.POSE
    assert control.window is not None and control.window.shape == (10, 76)
    rev0 = control.pose_revision

    # Pose jitter/pause > PICO_TIMEOUT holds the last frame frozen (SONIC-aligned),
    # never dropping to OFF damping.
    held = update(full, 2.25 + PICO_TIMEOUT * 2)
    assert held.mode == PicoMode.POSE
    assert held.pose_revision == rev0
    assert held.window is not None
    np.testing.assert_array_equal(held.window[:, 3], np.full(10, 9.0, dtype=np.float32))

    # Resuming with fresh pose frames seamlessly updates the window & revision.
    resumed = update(PicoMessage(session, 2, PicoMode.POSE, _pose_packet(20, 10)), 3.0)
    assert resumed.mode == PicoMode.POSE
    assert resumed.pose_revision != rev0
    np.testing.assert_array_equal(
      resumed.window[:, 3], np.arange(20, 30, dtype=np.float32)
    )

    # Explicit 2nd A+B+X+Y stop chord returns OFF + stop_requested=True even after a gap.
    stop = update(PicoMessage(session, 3, PicoMode.OFF, stop_requested=True), 4.0)
    assert stop.mode == PicoMode.OFF and stop.stop_requested


def test_pico_publisher_exits_and_flushes_stop_chord_on_second_abxy(
  monkeypatch, tmp_path
):
  zmq = pytest.importorskip("zmq")
  import sys
  import types

  from supermimic.scripts import pico_publisher
  from supermimic.utils.pico_input import PicoReceiver

  sonic_root = tmp_path / "sonic"
  script_path = sonic_root / "gear_sonic/scripts/pico_manager_thread_server.py"
  script_path.parent.mkdir(parents=True)
  script_path.write_text("# stub\n")

  button_seq = iter([
    RELEASED,
    FOUR,      # 1st A+B+X+Y -> PLANNER
    RELEASED,
    POSE_CHORD,  # A+X -> POSE
    RELEASED,
    FOUR,      # 2nd A+B+X+Y -> OFF (stop_requested=True) + exit
  ])
  xrt_closed = []
  preview_closed = []
  calibrated = []
  reader_stopped = []

  class _FakeReader:
    def start(self):
      pass

    def stop(self):
      reader_stopped.append(True)

    def get_latest(self):
      return {"body_poses_np": np.zeros((24, 7), dtype=np.float32), "timestamp_monotonic": 0.0}

  class _FakeStreamer:
    def __init__(self, **kwargs):
      self._socket = kwargs["socket"]

    def on_mode_exit(self):
      pass

    def reset_yaw(self):
      pass

    def run_once(self):
      pass

  fake_sonic = types.ModuleType("gear_sonic.scripts.pico_manager_thread_server")
  fake_sonic.xrt = SimpleNamespace(init=lambda: None, close=lambda: xrt_closed.append(True))
  fake_sonic.PicoReader = _FakeReader
  fake_sonic.PoseStreamer = _FakeStreamer
  fake_sonic.get_abxy_buttons = lambda: next(button_seq, RELEASED)
  fake_sonic.get_controller_inputs = lambda: (False, 0.75, 0.25, 0.0, 0.0)

  fake_pkg = types.ModuleType("gear_sonic")
  fake_scripts = types.ModuleType("gear_sonic.scripts")
  fake_scripts.pico_manager_thread_server = fake_sonic
  fake_pkg.scripts = fake_scripts

  monkeypatch.setitem(sys.modules, "gear_sonic", fake_pkg)
  monkeypatch.setitem(sys.modules, "gear_sonic.scripts", fake_scripts)
  monkeypatch.setitem(
    sys.modules, "gear_sonic.scripts.pico_manager_thread_server", fake_sonic
  )
  monkeypatch.setattr(
    pico_publisher,
    "create_sonic_preview",
    lambda sonic, preview: SimpleNamespace(
      calibrate_now=lambda arr: calibrated.append(arr),
      close=lambda: preview_closed.append(True),
    ),
  )
  monkeypatch.setattr(pico_publisher.time, "sleep", lambda _: None)
  monkeypatch.chdir(tmp_path)

  from supermimic.utils.pico_protocol import HAND_TRIGGER_TOPIC, PICO_TOPIC
  from supermimic.utils.revo2_trigger_bridge import decode_trigger_message

  sent_messages: list[PicoMessage] = []
  sent_triggers: list[tuple[float, float]] = []
  orig_socket = zmq.Context.socket

  class _CapturingPub:
    def __init__(self):
      self.bound = None

    def __enter__(self):
      return self

    def __exit__(self, *args):
      pass

    def setsockopt(self, *args):
      pass

    def bind(self, addr):
      self.bound = addr

    def send(self, packet: bytes):
      if packet.startswith(PICO_TOPIC):
        sent_messages.append(PicoMessage.unpack(packet))
      elif packet.startswith(HAND_TRIGGER_TOPIC):
        sample = decode_trigger_message(packet)
        assert sample is not None
        sent_triggers.append((sample.left, sample.right))
      else:
        raise AssertionError(f"Unexpected ZMQ topic packet: {packet[:24]!r}")

  monkeypatch.setattr(
    zmq.Context, "socket", lambda self, kind: _CapturingPub() if kind == zmq.PUB else orig_socket(self, kind)
  )

  pico_publisher.run(sonic_root, "inproc://fake-pub", preview=False, start_service=False)

  assert len(calibrated) == 1
  assert reader_stopped == [True]
  assert preview_closed == [True]
  assert xrt_closed == [True]
  # Must transition OFF -> PLANNER -> POSE -> OFF(stop_requested=True) and exit cleanly
  # without overwriting the stop burst with a non-stop OFF packet.
  modes = [(m.transition, m.mode, m.stop_requested) for m in sent_messages]
  assert modes[0] == (0, PicoMode.OFF, False)
  assert (1, PicoMode.PLANNER, False) in modes
  assert (2, PicoMode.POSE, False) in modes
  assert modes[-1] == (3, PicoMode.OFF, True)
  assert sum(1 for m in sent_messages if m.stop_requested) == pico_publisher._STOP_FLUSH_BURSTS
  # Dedicated hand_trigger packets stream only during active modes (PLANNER & POSE), never in OFF.
  active_ticks = sum(1 for m in sent_messages if m.mode != PicoMode.OFF)
  assert len(sent_triggers) == active_ticks
  assert all(left == pytest.approx(0.75) and right == pytest.approx(0.25) for left, right in sent_triggers)

  # Feed the exact published sequence into PicoReceiver and verify stop_requested fires!
  with closing(PicoReceiver(f"inproc://test-e2e-pub-{uuid4().hex}")) as receiver:
    stop_seen = False
    for idx, msg in enumerate(sent_messages):
      ctrl = receiver._update(msg, 10.0 + idx * 0.02)
      if ctrl.stop_requested:
        stop_seen = True
    assert stop_seen


def test_ensure_robotics_service_skips_when_already_running(monkeypatch):
  from supermimic.scripts import pico_publisher

  calls = []

  def fake_run(cmd, **kwargs):
    del kwargs
    calls.append(cmd)
    if cmd[0] == "pgrep":
      return SimpleNamespace(returncode=0 if len(calls) == 1 else 1)
    return SimpleNamespace(returncode=0)

  monkeypatch.setattr(pico_publisher.subprocess, "run", fake_run)
  monkeypatch.setattr(pico_publisher.time, "sleep", lambda _: None)

  # Already running -> only pgrep, no runService.sh invocation.
  pico_publisher._ensure_robotics_service()
  assert calls == [["pgrep", "-x", "RoboticsServiceProcess"]]

  # Not running -> pgrep followed by runService.sh.
  pico_publisher._ensure_robotics_service()
  assert calls[-1] == ["bash", pico_publisher._ROBOTICS_SERVICE_SCRIPT]


def test_deploy_g1_script_supports_onboard_and_remote_pico_modes(tmp_path):
  import os
  import shutil
  import subprocess
  from pathlib import Path

  repo_root = Path(__file__).resolve().parents[1]
  fake_root = tmp_path / "supermimic"
  (fake_root / "deploy").mkdir(parents=True)
  shutil.copy2(repo_root / "deploy/g1", fake_root / "deploy/g1")

  stub_script = '#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n'
  for rel in (".venv/bin/python", ".runtime/teleop/bin/python"):
    py = fake_root / rel
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text(stub_script)
    py.chmod(0o755)

  sonic_root = tmp_path / "GR00T-WholeBodyControl"
  sonic_py = sonic_root / ".venv_teleop/bin/python"
  sonic_py.parent.mkdir(parents=True, exist_ok=True)
  sonic_py.write_text(stub_script)
  sonic_py.chmod(0o755)

  # Pick any real non-lo net interface present on this host for G1_INTERFACE check.
  net_ifaces = [name for name in os.listdir("/sys/class/net") if name != "lo"]
  assert net_ifaces
  iface = net_ifaces[0]

  def invoke(args: list[str], extra_env: dict[str, str]) -> list[str]:
    env = {
      "PATH": os.environ["PATH"],
      "HOME": str(tmp_path),
      "SONIC_ROOT": str(sonic_root),
      "G1_INTERFACE": iface,
      **extra_env,
    }
    proc = subprocess.run(
      [str(fake_root / "deploy/g1"), *args],
      env=env,
      capture_output=True,
      text=True,
      check=True,
    )
    # Last stdout line is the stubbed python argv JSON.
    return json.loads(proc.stdout.strip().splitlines()[-1])

  # 1) Default `control` listens on both onboard loopback and wired workstation PICO
  #    and binds feedback on 0.0.0.0 so both onboard and split-host `deploy/g1 pico` work.
  expected_default_ckpt = str(
    fake_root
    / "checkpoints/acp-joint/logs/SuperMimic-GenCoord-G1/2026-12-08_01-31-42/step_80000"
  )
  ctrl_default = invoke(["control", "--hand-type", "revo2"], {"G1_ONBOARD": "1"})
  assert "--pico-endpoint" in ctrl_default
  assert (
    ctrl_default[ctrl_default.index("--pico-endpoint") + 1]
    == "tcp://127.0.0.1:5556,tcp://192.168.123.222:5556"
  )
  assert ctrl_default[ctrl_default.index("--feedback-bind") + 1] == "tcp://0.0.0.0:5557"
  assert ctrl_default[ctrl_default.index("--smpl-checkpoint") + 1] == expected_default_ckpt
  assert "--hand-type" in ctrl_default and "revo2" in ctrl_default

  ctrl_loopback_only = invoke(["control"], {"G1_ONBOARD": "1", "PICO_HOST": "127.0.0.1"})
  assert ctrl_loopback_only[ctrl_loopback_only.index("--pico-endpoint") + 1] == "tcp://127.0.0.1:5556"
  assert ctrl_loopback_only[ctrl_loopback_only.index("--feedback-bind") + 1] == "tcp://127.0.0.1:5557"

  replay_smpl = invoke(["replay", "dancing_routine_1_003__A082_M"], {"G1_ONBOARD": "1"})
  assert replay_smpl[replay_smpl.index("--encoder") + 1] == "smpl"
  assert replay_smpl[replay_smpl.index("--checkpoint") + 1] == expected_default_ckpt

  replay_g1 = invoke(["replay-g1", "dancing_routine_1_003__A082_M"], {"G1_ONBOARD": "1"})
  assert replay_g1[replay_g1.index("--encoder") + 1] == "g1"
  assert replay_g1[replay_g1.index("--checkpoint") + 1] == expected_default_ckpt

  pico_onboard = invoke(["pico"], {"G1_ONBOARD": "1", "DISPLAY": ":0"})
  assert pico_onboard[pico_onboard.index("--bind") + 1] == "tcp://127.0.0.1:5556"
  assert pico_onboard[pico_onboard.index("--feedback-endpoint") + 1] == "tcp://127.0.0.1:5557"
  assert "--no-preview" in pico_onboard

  # 2) Preserved remote PC mode (wired default and explicit Wi-Fi IP).
  ctrl_remote_wired = invoke(["control", "--remote-pico"], {"G1_ONBOARD": "1"})
  assert ctrl_remote_wired[ctrl_remote_wired.index("--pico-endpoint") + 1] == "tcp://192.168.123.222:5556"
  assert ctrl_remote_wired[ctrl_remote_wired.index("--feedback-bind") + 1] == "tcp://192.168.123.164:5557"

  ctrl_remote_wifi = invoke(["control", "--remote-pico", "192.168.5.8"], {"G1_ONBOARD": "1"})
  assert ctrl_remote_wifi[ctrl_remote_wifi.index("--pico-endpoint") + 1] == "tcp://192.168.5.8:5556"
  assert ctrl_remote_wifi[ctrl_remote_wifi.index("--feedback-bind") + 1] == "tcp://0.0.0.0:5557"

  # 3) Local PC pico keeps wired defaults and preview when DISPLAY is set.
  pico_local = invoke(["pico"], {"G1_ONBOARD": "0", "DISPLAY": ":0"})
  assert pico_local[pico_local.index("--bind") + 1] == "tcp://192.168.123.222:5556"
  assert pico_local[pico_local.index("--feedback-endpoint") + 1] == "tcp://192.168.123.164:5557"
  assert "--no-preview" not in pico_local

  pico_local_headless = invoke(["pico"], {"G1_ONBOARD": "0"})
  assert "--no-preview" in pico_local_headless


def test_pico_receiver_connects_to_multiple_comma_separated_endpoints():
  zmq = pytest.importorskip("zmq")
  import time
  from supermimic.utils.pico_input import PicoReceiver
  from supermimic.utils.pico_protocol import build_hand_trigger_message

  ctx = zmq.Context.instance()
  pub = ctx.socket(zmq.PUB)
  port = pub.bind_to_random_port("tcp://127.0.0.1")
  live_ep = f"tcp://127.0.0.1:{port}"
  # Unbound endpoint simulates the inactive host (e.g. onboard vs workstation).
  unused_ep = f"tcp://127.0.0.1:{port + 1 if port < 65534 else port - 1}"
  session = uuid4().bytes
  try:
    with closing(
      PicoReceiver(f"{unused_ep},{live_ep}", subscribe_triggers=True)
    ) as receiver:
      assert not receiver.connected
      deadline = time.monotonic() + 2.0
      # 1) Send OFF heartbeat until PicoReceiver observes the session.
      while time.monotonic() < deadline and not receiver.connected:
        pub.send(PicoMessage(session, 0, PicoMode.OFF).pack())
        receiver.poll()
        time.sleep(0.01)
      assert receiver.connected

      # 2) Transition to PLANNER + send hand trigger; verify both arrive.
      control = None
      deadline = time.monotonic() + 2.0
      while time.monotonic() < deadline:
        pub.send(PicoMessage(session, 1, PicoMode.PLANNER).pack())
        pub.send(build_hand_trigger_message(0.8, 0.2))
        control = receiver.poll()
        if control.mode == PicoMode.PLANNER and control.triggers is not None:
          break
        time.sleep(0.01)
      assert control is not None and control.mode == PicoMode.PLANNER
      assert control.triggers is not None
      assert control.triggers[0] == pytest.approx(0.8, abs=1e-5)
      assert control.triggers[1] == pytest.approx(0.2, abs=1e-5)

      # 3) Stop chord arrives cleanly too.
      stopped = False
      deadline = time.monotonic() + 2.0
      while time.monotonic() < deadline:
        pub.send(PicoMessage(session, 2, PicoMode.OFF, stop_requested=True).pack())
        control = receiver.poll()
        if control.stop_requested:
          stopped = True
          break
        time.sleep(0.01)
      assert stopped
  finally:
    pub.close(linger=0)


def test_planner_ignores_live_hand_targets_from_pose_packets():
  pytest.importorskip("zmq")
  from supermimic.utils.pico_input import PicoReceiver
  from tests.test_sonic_pose import _pose_packet

  session = uuid4().bytes
  packet = _pose_packet(0, 10, hands=True)
  with closing(PicoReceiver(f"inproc://test-idle-hands-{uuid4().hex}")) as receiver:
    receiver._update(PicoMessage(session, 0, PicoMode.OFF), 1.0)
    pose = receiver._update(PicoMessage(session, 1, PicoMode.POSE, packet), 1.02)
    assert pose.mode == PicoMode.POSE and pose.hands is not None

    idle = receiver._update(PicoMessage(session, 2, PicoMode.PLANNER, packet), 1.04)
    assert idle.mode == PicoMode.PLANNER
    assert idle.window is None and idle.hands is None


@pytest.mark.parametrize("simulation", [False, True])
def test_planner_balance_and_smpl_use_separate_observations(
  monkeypatch, tmp_path, simulation
):
  pytest.importorskip("zmq")
  ort = pytest.importorskip("onnxruntime")
  from supermimic.utils import g1_teleop_policy
  from supermimic.utils.pico_input import PicoControl

  robot = tmp_path / "decoupled_wbc/sim2mujoco/resources/robots/g1"
  (robot / "policy").mkdir(parents=True)
  (robot / "policy/GR00T-WholeBodyControl-Balance.onnx").touch()
  (robot / "g1_gear_wbc.yaml").write_text(
    json.dumps(
      {
        "default_angles": [0.0] * 15,
        "kps": [50.0] * 15,
        "kds": [2.0] * 15,
        "action_scale": 0.25,
        "ang_vel_scale": 0.5,
        "dof_pos_scale": 1.0,
        "dof_vel_scale": 0.05,
        "obs_history_len": 6,
        "height_cmd": 0.74,
      }
    )
  )

  class BalanceSession:
    def get_inputs(self):
      return [SimpleNamespace(name="observations", shape=[1, 516])]

    def get_outputs(self):
      return [SimpleNamespace(shape=[1, 15])]

    def run(self, _, inputs):
      history = inputs["observations"].reshape(6, 86)
      np.testing.assert_array_equal(history[:, :3], 0.0)
      action = np.zeros((1, 15), dtype=np.float32)
      action[0, 3] = history[-1, 7]
      return [action]

  class SmplActor:
    history_length = 10

    def __init__(self):
      self.histories = []

    def __call__(self, obs):
      self.histories.append(obs["history"].clone())
      return torch.full((1, 29), 2.0)

  actor = SmplActor()
  monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: BalanceSession())
  monkeypatch.setattr(
    g1_teleop_policy,
    "_load_smpl_actor",
    lambda _, offsets, device: (actor, torch.ones_like(offsets)),
  )
  policy = g1_teleop_policy.G1TeleopPolicy(
    tmp_path, tmp_path, "cpu", simulation=simulation
  )
  idle = PicoControl(PicoMode.PLANNER)
  q = np.zeros(29, dtype=np.float32)
  q[[18, 25]] = 0.8
  state = g1_teleop_policy.G1State(
    1.0, np.array([2**-0.5, 0, 0, 2**-0.5]), np.zeros(3), q, np.zeros(29)
  )
  np.testing.assert_array_equal(policy.step(state, idle, 1.0).q, q)
  first = policy.step(state, idle, 2.0)
  state.gyro[0] = 0.4
  disturbed = policy.step(state, idle, 2.02)
  assert disturbed.q[3] != first.q[3]
  np.testing.assert_array_equal(first.q[15:], disturbed.q[15:])
  np.testing.assert_allclose(disturbed.q[[18, 25]], 0.05)

  window = np.zeros((10, 76), dtype=np.float32)
  window[:, 72] = 1.0
  pose = PicoControl(PicoMode.POSE, window)
  first_pose = policy.step(state, pose, 2.04)
  np.testing.assert_allclose(first_pose.q, disturbed.q)
  np.testing.assert_allclose(policy.smpl_reference[-4:], state.quat, atol=2e-4)
  if simulation:
    np.testing.assert_array_equal(first_pose.kp, disturbed.kp)
    np.testing.assert_array_equal(first_pose.kd, disturbed.kd)
  policy.step(state, pose, 2.06)
  policy.step(state, idle, 2.08)
  policy.step(state, pose, 2.10)
  torch.testing.assert_close(actor.histories[0][0, :, 3], torch.full((10,), 0.4))
  bias = policy._encoder_bias
  assert bool(bias.any()) == simulation
  assert bias.abs().max() <= 0.01
  biased_joint_pos = torch.from_numpy(q[policy._from_dds]) + bias - policy._default
  torch.testing.assert_close(actor.histories[0][0, -1, 6:35], biased_joint_pos)
  assert torch.count_nonzero(actor.histories[0][..., -29:]) == 0
  torch.testing.assert_close(actor.histories[1][0, -1, -29:], torch.full((29,), 2.0))
  assert torch.count_nonzero(actor.histories[2][..., -29:]) == 0

  # A new input segment can arrive without the controller sampling Planner.
  pose = PicoControl(PicoMode.POSE, window, pose_revision=2)
  policy.step(state, pose, 2.12)
  assert torch.count_nonzero(actor.histories[3][..., -29:]) == 0

  settled = policy.step(state, pose, 2.5)
  expected = policy._default + 2.0 - bias
  if not simulation:
    expected = expected.clamp(policy._lower, policy._upper)
  np.testing.assert_array_equal(settled.q, expected[policy._to_dds].numpy())
  np.testing.assert_array_equal(settled.kp, policy._pose_gains[0, policy._to_dds])
  np.testing.assert_array_equal(settled.kd, policy._pose_gains[1, policy._to_dds])
  from supermimic.utils.sonic_idle_policy import SONIC_KD, SONIC_KP

  # Both real and simulated Pose deployment align thigh (hip_pitch) PD gains with SONIC.
  np.testing.assert_allclose(settled.kp, SONIC_KP, rtol=0.0, atol=1e-4)
  np.testing.assert_allclose(settled.kd, SONIC_KD, rtol=0.0, atol=1e-4)
  if not simulation:
    assert policy.last_step_info is not None
    assert policy.last_step_info.effort_scale_min == 1.0


def test_dataset_replay_keeps_planner_stepping_until_the_second_enter(monkeypatch):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import CONTROL_DT, NUM_MOTORS

  count = 0
  motion = np.zeros(13 + 2 * NUM_MOTORS)
  motion[3] = 1.0
  sim = Mock()
  sim.read_replay_sample.return_value = (0.0, motion)
  sim.can_run_pose.side_effect = lambda *, already_active: count >= 40
  policy = Mock()

  def step_replay(_):
    nonlocal count
    count += 1
    return count * CONTROL_DT, motion

  prompts = []

  def confirm(*, timeout):
    assert timeout == 0
    prompts.append(count)
    return len(prompts) == 4

  sim.step_replay.side_effect = step_replay
  monkeypatch.setattr(deploy_pico, "_read_enter", confirm)

  deploy_pico._wait_in_replay_planner(sim, policy)

  assert prompts == [290, 291, 292, 293]
  assert policy.step.call_count == 293
  assert all(
    call.args[1].mode == PicoMode.PLANNER for call in policy.step.call_args_list
  )
  sim.begin_replay_pose.assert_not_called()


def test_real_dataset_replay_waits_for_lowstate_runs_planner_pose_and_damps(monkeypatch):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_STOP, G1_TARGET, NUM_MOTORS
  from supermimic.utils.smpl_replay import SmplReplayClip

  clock = SimpleNamespace(now=10.0)

  def advance_sleep(dt):
    clock.now += max(dt, CONTROL_DT)

  monkeypatch.setattr(deploy_pico.time, "monotonic", lambda: clock.now)
  monkeypatch.setattr(deploy_pico.time, "sleep", advance_sleep)

  q = np.zeros(NUM_MOTORS, dtype=np.float32)
  state = SimpleNamespace(q=q, upright=1.0)
  states = iter([None, None, state])
  g1 = SimpleNamespace(
    state=Mock(side_effect=lambda _: next(states, state)),
    acquire=Mock(),
    send=Mock(),
  )
  policy = SimpleNamespace(
    seed_command=Mock(),
    step=Mock(return_value=SimpleNamespace(q=q, kp=q, kd=q)),
    reset=Mock(),
  )
  frames = np.zeros((3, 76), dtype=np.float32)
  frames[:, 72] = 1.0
  clip = SmplReplayClip("test_clip", frames)

  # Enter #1 (release + 3s InitControl), one hold tick at Init Done, Enter #2 (start Planner),
  # two wait ticks at Prompt #3, Enter #3 (start SMPL), one hold tick after completion,
  # Enter #4 (damp and exit).
  enter_replies = iter([False, True, False, True, False, False, True, False, True])
  monkeypatch.setattr(deploy_pico, "_read_enter", lambda *, timeout: next(enter_replies))

  deploy_pico._run_real_replay(g1, policy, clip)

  g1.acquire.assert_called_once()
  policy.seed_command.assert_called_once_with(
    deploy_pico._SONIC_INIT_Q,
    deploy_pico._SONIC_INIT_KP,
    deploy_pico._SONIC_INIT_KD,
  )
  modes = [call.args[1].mode for call in policy.step.call_args_list]
  pose_indices = [i for i, mode in enumerate(modes) if mode == PicoMode.POSE]
  assert len(pose_indices) == 3
  # At least 5s (250 ticks) of Planner Idle before Pose, plus 1 hold tick after Pose.
  assert pose_indices[0] >= 252
  assert modes[: pose_indices[0]] == [PicoMode.PLANNER] * pose_indices[0]
  assert modes[pose_indices[-1] + 1 :] == [PicoMode.PLANNER]
  sent = [call.args[0] for call in g1.send.call_args_list]
  assert all(len(packet) == G1_TARGET.size for packet in sent[:-1])
  # 150 ticks (3.0 s) InitControl ramp + 1 WAIT_FOR_CONTROL hold tick before Planner Idle.
  init_sent = sent[:151]
  assert G1_TARGET.unpack(init_sent[0])[3] == pytest.approx(0.669 * 0.02 / 3.0)
  assert G1_TARGET.unpack(init_sent[149])[3] == pytest.approx(0.669)
  assert init_sent[149] == init_sent[150]
  assert sent[-1] == G1_STOP
  policy.reset.assert_called_once()


@pytest.mark.parametrize("failure_state", [None, SimpleNamespace(q=np.zeros(29), upright=0.1)])
def test_real_dataset_replay_damps_immediately_on_safety_fault(monkeypatch, failure_state):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_STOP, NUM_MOTORS
  from supermimic.utils.smpl_replay import SmplReplayClip

  clock = SimpleNamespace(now=1.0)
  monkeypatch.setattr(deploy_pico.time, "monotonic", lambda: clock.now)
  monkeypatch.setattr(
    deploy_pico.time, "sleep", lambda dt: setattr(clock, "now", clock.now + max(dt, CONTROL_DT))
  )

  q = np.zeros(NUM_MOTORS, dtype=np.float32)
  ok = SimpleNamespace(q=q, upright=1.0)
  # LowState ready -> Enter #1 check -> 1st InitControl tick OK -> 2nd InitControl tick fault.
  states = iter([ok, ok, ok, failure_state])
  g1 = SimpleNamespace(
    state=Mock(side_effect=lambda _: next(states)),
    acquire=Mock(),
    send=Mock(),
  )
  policy = SimpleNamespace(
    seed_command=Mock(),
    step=Mock(return_value=SimpleNamespace(q=q, kp=q, kd=q)),
    reset=Mock(),
  )
  frames = np.zeros((2, 76), dtype=np.float32)
  frames[:, 72] = 1.0
  clip = SmplReplayClip("fault_clip", frames)
  monkeypatch.setattr(deploy_pico, "_read_enter", lambda *, timeout: True)

  with pytest.raises(RuntimeError, match="LowState timed out|Excessive tilt"):
    deploy_pico._run_real_replay(g1, policy, clip)

  g1.acquire.assert_called_once()
  assert g1.send.call_args_list[-1].args == (G1_STOP,)
  policy.reset.assert_called_once()


def test_real_standing_policy_zero_pads_history_and_seeds_init_handoff(
  monkeypatch, tmp_path
):
  pytest.importorskip("zmq")
  ort = pytest.importorskip("onnxruntime")
  from supermimic.scripts import deploy_pico
  from supermimic.utils import g1_teleop_policy
  from supermimic.utils.pico_input import PicoControl

  robot = tmp_path / "decoupled_wbc/sim2mujoco/resources/robots/g1"
  (robot / "policy").mkdir(parents=True)
  (robot / "policy/GR00T-WholeBodyControl-Balance.onnx").touch()
  (robot / "g1_gear_wbc.yaml").write_text(
    json.dumps(
      {
        "default_angles": [0.0] * 15,
        "kps": [150.0] * 15,
        "kds": [2.0] * 15,
        "action_scale": 0.25,
        "ang_vel_scale": 0.5,
        "dof_pos_scale": 1.0,
        "dof_vel_scale": 0.05,
        "obs_history_len": 6,
        "height_cmd": 0.74,
      }
    )
  )

  seen_histories = []

  class BalanceSession:
    def get_inputs(self):
      return [SimpleNamespace(name="observations", shape=[1, 516])]

    def get_outputs(self):
      return [SimpleNamespace(shape=[1, 15])]

    def run(self, _, inputs):
      seen_histories.append(inputs["observations"].reshape(6, 86).copy())
      return [np.zeros((1, 15), dtype=np.float32)]

  class DummyActor:
    history_length = 10

    def __call__(self, obs):
      return torch.zeros((1, 29))

  monkeypatch.setattr(ort, "InferenceSession", lambda *args, **kwargs: BalanceSession())
  monkeypatch.setattr(
    g1_teleop_policy,
    "_load_smpl_actor",
    lambda _, offsets, device: (DummyActor(), torch.ones_like(offsets)),
  )
  policy = g1_teleop_policy.G1TeleopPolicy(tmp_path, tmp_path, "cpu", simulation=False)
  policy.seed_command(
    deploy_pico._SONIC_INIT_Q,
    deploy_pico._SONIC_INIT_KP,
    deploy_pico._SONIC_INIT_KD,
  )
  q = np.asarray(deploy_pico._SONIC_INIT_Q, dtype=np.float32)
  state = g1_teleop_policy.G1State(1.0, np.array([1.0, 0.0, 0.0, 0.0]), np.zeros(3), q, np.zeros(29))
  idle = PicoControl(PicoMode.PLANNER)

  t0 = policy.step(state, idle, 1.0)
  # First 5 history frames are zero-padded (matching decoupled_wbc G1GearWbcPolicy).
  np.testing.assert_array_equal(seen_histories[0][:5], 0.0)
  assert seen_histories[0][5, 3] == pytest.approx(0.74)
  # At t=0, seeded InitControl command & gains are preserved cleanly.
  np.testing.assert_allclose(t0.q, q, atol=1e-5)
  np.testing.assert_allclose(t0.kp, deploy_pico._SONIC_INIT_KP, atol=1e-4)

  # After 0.25s handoff, gains reach standing gains and shoulder roll stays at +/-0.20.
  t_done = policy.step(state, idle, 1.25)
  assert t_done.q[16] == pytest.approx(0.20)
  assert t_done.q[23] == pytest.approx(-0.20)
  assert t_done.kp[0] == pytest.approx(150.0)


def test_real_dds_bridge_throttles_lowstate_crc_and_retries_release(monkeypatch):
  from supermimic.utils import g1_dds_bridge
  from supermimic.utils.g1_dds_bridge import G1_STATE, G1Dds, NUM_MOTORS, REAL_STATE_INTERVAL

  clock = SimpleNamespace(now=100.0)
  monkeypatch.setattr(g1_dds_bridge.time, "monotonic", lambda: clock.now)
  monkeypatch.setattr(
    g1_dds_bridge.time, "sleep", lambda dt: setattr(clock, "now", clock.now + dt)
  )

  channel, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
  with channel, peer:
    channel.setblocking(False)
    peer.setblocking(False)
    robot = G1Dds.__new__(G1Dds)
    robot._channel = channel
    robot._real = True
    robot._crc = SimpleNamespace(Crc=Mock(return_value=42))
    robot._state = None
    robot._switcher = SimpleNamespace(
      CheckMode=Mock(
        side_effect=[
          (0, {"form": "0", "name": "ai"}),
          (0, {"form": "0", "name": "ai"}),
          (0, {"form": "0", "name": ""}),
        ]
      ),
      ReleaseMode=Mock(return_value=(0, None)),
    )

    def make_msg(crc: int):
      return SimpleNamespace(
        crc=crc,
        mode_machine=5,
        imu_state=SimpleNamespace(quaternion=(1.0, 0.0, 0.0, 0.0), gyroscope=(0.0, 0.0, 0.0)),
        motor_state=[SimpleNamespace(q=0.0, dq=0.0) for _ in range(NUM_MOTORS)],
      )

    # First valid message runs CRC and forwards immediately; burst within REAL_STATE_INTERVAL is skipped.
    robot._on_state(make_msg(42))
    clock.now += 0.001
    robot._on_state(make_msg(42))
    clock.now += 0.002
    robot._on_state(make_msg(42))
    assert robot._crc.Crc.call_count == 1
    assert len(peer.recv(4096)) == G1_STATE.size
    with pytest.raises(BlockingIOError):
      peer.recv(4096)

    # After REAL_STATE_INTERVAL, bad CRC is rejected without blocking the very next good frame.
    clock.now += REAL_STATE_INTERVAL
    robot._on_state(make_msg(99))
    clock.now += 0.001
    robot._on_state(make_msg(42))
    assert robot._crc.Crc.call_count == 3
    assert len(peer.recv(4096)) == G1_STATE.size

    # acquire() retries ReleaseMode until CheckMode reports empty name.
    robot.acquire()
    assert robot._switcher.ReleaseMode.call_count == 2
    assert robot._switcher.CheckMode.call_count == 3

    # Non-zero CheckMode error (e.g. 3104) raises immediately.
    robot._switcher.CheckMode = Mock(return_value=(3104, None))
    with pytest.raises(RuntimeError, match="3104"):
      robot.acquire()


def test_g1_connection_acquire_handles_interleaved_lowstate_and_bridge_exit():
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import G1_ACQUIRE, G1_STATE, NUM_MOTORS

  channel, worker_sock = socket.socketpair(type=socket.SOCK_SEQPACKET)
  with channel, worker_sock:
    channel.setblocking(False)
    conn = deploy_pico._G1Connection.__new__(deploy_pico._G1Connection)
    conn._channel = channel
    conn._worker = SimpleNamespace(poll=Mock(return_value=None), wait=Mock(return_value=1))
    conn._state = None

    sample = G1_STATE.pack(1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, *([0.0] * (2 * NUM_MOTORS)))
    worker_sock.send(sample)
    worker_sock.send(G1_ACQUIRE)
    conn.acquire(timeout=1.0)
    assert worker_sock.recv(4096) == G1_ACQUIRE
    assert conn._state is not None and conn._state.stamp == pytest.approx(1.0)

  # Closing the worker socket raises RuntimeError cleanly rather than raw ConnectionResetError.
  channel2, worker_sock2 = socket.socketpair(type=socket.SOCK_SEQPACKET)
  with channel2:
    channel2.setblocking(False)
    conn2 = deploy_pico._G1Connection.__new__(deploy_pico._G1Connection)
    conn2._channel = channel2
    conn2._worker = SimpleNamespace(poll=Mock(return_value=1), wait=Mock(return_value=1))
    conn2._state = None
    worker_sock2.close()
    with pytest.raises(RuntimeError, match="Unitree DDS process exited \\(1\\)"):
      conn2.state(1.0)


def test_simulation_holds_sonics_start_pose_until_the_first_pico_start(monkeypatch):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import (
    G1_INIT_CLOSE,
    G1_INIT_OPEN,
    G1_STOP,
    G1_TARGET,
    NUM_MOTORS,
  )
  from supermimic.utils.pico_input import PicoControl

  off = PicoControl(PicoMode.OFF)
  planner = PicoControl(PicoMode.PLANNER)
  controls = [off] * 153 + [planner, off, off]
  sim = Mock()
  sim.poll.side_effect = [True] * len(controls) + [False]
  receiver = Mock()
  receiver.poll.side_effect = controls
  g1 = Mock()
  q = np.full(NUM_MOTORS, 0.5)
  state = SimpleNamespace(q=q, upright=1.0)
  g1.state.side_effect = [None] + [state] * (len(controls) - 1)
  policy = Mock()
  policy.step.return_value = SimpleNamespace(q=q, kp=q, kd=q)
  monkeypatch.setattr(deploy_pico.time, "sleep", lambda _: None)

  deploy_pico._run_loop(receiver, g1, policy, sim)

  packets = [call.args[0] for call in g1.send.call_args_list]
  assert packets[0] == G1_INIT_OPEN
  assert all(packet[:1] == G1_INIT_CLOSE for packet in packets[1:150])
  assert G1_TARGET.unpack(packets[1][1:])[0] == pytest.approx(
    0.5 * (1 - 0.02 / 3) - 0.312 * 0.02 / 3
  )
  assert all(packet[:1] == G1_INIT_OPEN for packet in packets[150:153])
  assert packets[150] == packets[151] == packets[152]
  assert G1_TARGET.unpack(packets[150][1:])[3] == pytest.approx(0.669)
  assert len(packets[153]) == G1_TARGET.size
  assert packets[154:] == [G1_STOP, G1_STOP]
  policy.step.assert_called_once()


def test_second_chord_cancels_a_start_queued_during_sim_initialization(monkeypatch):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import G1_INIT_CLOSE, G1_STOP, NUM_MOTORS
  from supermimic.utils.pico_input import PicoControl

  off = PicoControl(PicoMode.OFF)
  stop = PicoControl(PicoMode.OFF, stop_requested=True)
  receiver = SimpleNamespace(
    poll=Mock(side_effect=[off, PicoControl(PicoMode.PLANNER), stop])
  )
  sim = Mock()
  sim.poll.return_value = True
  state = SimpleNamespace(q=np.zeros(NUM_MOTORS), upright=1.0)
  g1 = SimpleNamespace(state=Mock(return_value=state), send=Mock())
  policy = Mock()
  monkeypatch.setattr(deploy_pico.time, "sleep", lambda _: None)

  deploy_pico._run_loop(receiver, g1, policy, sim)

  packets = [call.args[0] for call in g1.send.call_args_list]
  assert [packet[:1] for packet in packets] == [
    G1_INIT_CLOSE,
    G1_INIT_CLOSE,
    G1_STOP,
  ]
  policy.step.assert_not_called()


def test_simulation_waits_for_ground_before_pose_but_allows_a_step(monkeypatch):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import G1_STOP, NUM_MOTORS
  from supermimic.utils.pico_input import PicoControl
  from supermimic.utils.sonic_pose_sim import PoseSupport

  off = PicoControl(PicoMode.OFF)
  idle = PicoControl(PicoMode.PLANNER)
  pose = PicoControl(PicoMode.POSE, np.zeros((10, 76)))
  stop = PicoControl(PicoMode.OFF, stop_requested=True)
  controls = [(off, PoseSupport.SUSPENDED)] * 151 + [
    (idle, PoseSupport.SUSPENDED),
    (pose, PoseSupport.SUSPENDED),
    (pose, PoseSupport.SETTLING),
    (pose, PoseSupport.GROUNDED),
    (pose, PoseSupport.SETTLING),
    (stop, PoseSupport.SETTLING),
  ]
  snapshots = iter(controls)
  channel, worker = socket.socketpair(type=socket.SOCK_SEQPACKET)
  with channel, worker:
    channel.setblocking(False)
    sim = deploy_pico._SonicSimConnection.__new__(deploy_pico._SonicSimConnection)
    sim._channel = channel
    sim._support = PoseSupport.SUSPENDED
    sim.set_pose = Mock()

    g1 = Mock()
    q = np.zeros(NUM_MOTORS)
    g1.state.return_value = SimpleNamespace(q=q, upright=1.0)
    policy = Mock()
    policy.step.return_value = SimpleNamespace(q=q, kp=q, kd=q)

    control = off
    poll_connection = sim.poll

    def poll_sim():
      nonlocal control
      snapshot = next(snapshots, None)
      if snapshot is None:
        return False
      control, support = snapshot
      worker.send(bytes((support,)))
      return poll_connection()

    sim.poll = poll_sim
    monkeypatch.setattr(deploy_pico.time, "sleep", lambda _: None)
    deploy_pico._run_loop(SimpleNamespace(poll=lambda **_: control), g1, policy, sim)

    assert [call.args[1].mode for call in policy.step.call_args_list] == [
      PicoMode.PLANNER,
      PicoMode.PLANNER,
      PicoMode.PLANNER,
      PicoMode.POSE,
      PicoMode.POSE,
    ]
    assert [call.args for call in sim.set_pose.call_args_list] == [(True,), (False,)]
    assert g1.send.call_args.args == (G1_STOP,)


def _write_mock_sonic_release(sonic_root):
  release = sonic_root / "gear_sonic_deploy/policy/release"
  release.mkdir(parents=True)
  (release / "model_encoder.onnx").touch()
  (release / "model_decoder.onnx").touch()
  (release / "observation_config.yaml").write_text(
    json.dumps(
      {
        "observations": [
          {"name": "token_state", "enabled": True},
          {"name": "his_base_angular_velocity_10frame_step1", "enabled": True},
          {"name": "his_body_joint_positions_10frame_step1", "enabled": True},
          {"name": "his_body_joint_velocities_10frame_step1", "enabled": True},
          {"name": "his_last_actions_10frame_step1", "enabled": True},
          {"name": "his_gravity_dir_10frame_step1", "enabled": True},
        ],
        "encoder": {
          "dimension": 64,
          "use_fp16": False,
          "encoder_observations": [
            {"name": "encoder_mode_4", "enabled": True},
            {"name": "motion_joint_positions_10frame_step5", "enabled": True},
            {"name": "motion_joint_velocities_10frame_step5", "enabled": True},
            {"name": "motion_root_z_position_10frame_step5", "enabled": True},
            {"name": "motion_root_z_position", "enabled": True},
            {"name": "motion_anchor_orientation", "enabled": True},
            {"name": "motion_anchor_orientation_10frame_step5", "enabled": True},
            {"name": "motion_joint_positions_lowerbody_10frame_step5", "enabled": True},
            {"name": "motion_joint_velocities_lowerbody_10frame_step5", "enabled": True},
            {"name": "vr_3point_local_target", "enabled": True},
            {"name": "vr_3point_local_orn_target", "enabled": True},
            {"name": "smpl_joints_10frame_step1", "enabled": True},
            {"name": "smpl_anchor_orientation_10frame_step1", "enabled": True},
            {"name": "motion_joint_positions_wrists_10frame_step1", "enabled": True},
          ],
          "encoder_modes": [
            {"name": "g1", "mode_id": 0, "required_observations": []}
          ],
        },
      }
    )
  )


def test_sonic_idle_policy_observations_action_mapping_and_direct_init_handoff(
  monkeypatch, tmp_path
):
  pytest.importorskip("zmq")
  ort = pytest.importorskip("onnxruntime")
  from supermimic.scripts import deploy_pico
  from supermimic.utils import g1_teleop_policy, sonic_idle_policy
  from supermimic.utils.pico_input import PicoControl

  # Verify IsaacLab <-> MuJoCo index maps are exact inverses and match InitControl.
  np.testing.assert_array_equal(
    sonic_idle_policy.ISAACLAB_TO_MUJOCO[sonic_idle_policy.MUJOCO_TO_ISAACLAB],
    np.arange(29),
  )
  np.testing.assert_array_equal(
    sonic_idle_policy.MUJOCO_TO_ISAACLAB[sonic_idle_policy.ISAACLAB_TO_MUJOCO],
    np.arange(29),
  )
  assert deploy_pico._SONIC_INIT_Q == sonic_idle_policy.SONIC_DEFAULT_Q
  assert deploy_pico._SONIC_INIT_KP == sonic_idle_policy.SONIC_KP
  assert deploy_pico._SONIC_INIT_KD == sonic_idle_policy.SONIC_KD

  # Provide BOTH Balance.onnx and SONIC release models to verify real uses SONIC release
  # while simulation stays on Balance.onnx.
  robot = tmp_path / "decoupled_wbc/sim2mujoco/resources/robots/g1"
  (robot / "policy").mkdir(parents=True)
  (robot / "policy/GR00T-WholeBodyControl-Balance.onnx").touch()
  (robot / "g1_gear_wbc.yaml").write_text(
    json.dumps(
      {
        "default_angles": [0.0] * 15,
        "kps": [150.0] * 15,
        "kds": [2.0] * 15,
        "action_scale": 0.25,
        "ang_vel_scale": 0.5,
        "dof_pos_scale": 1.0,
        "dof_vel_scale": 0.05,
        "obs_history_len": 6,
        "height_cmd": 0.74,
      }
    )
  )
  _write_mock_sonic_release(tmp_path)

  enc_inputs = []
  dec_inputs = []

  class FakeEncoder:
    def get_inputs(self):
      return [SimpleNamespace(name="obs_dict", shape=[1, 1762])]

    def get_outputs(self):
      return [SimpleNamespace(shape=[1, 64])]

    def run(self, _, inputs):
      enc_inputs.append(inputs["obs_dict"].copy())
      return [np.full((1, 64), 0.25, dtype=np.float32)]

  class FakeDecoder:
    def get_inputs(self):
      return [SimpleNamespace(name="obs_dict", shape=[1, 994])]

    def get_outputs(self):
      return [SimpleNamespace(shape=[1, 29])]

    def run(self, _, inputs):
      dec_inputs.append(inputs["obs_dict"].copy())
      # Put +0.1 on IsaacLab index 3 (= hardware index 1, left_hip_roll_joint).
      action = np.zeros((1, 29), dtype=np.float32)
      action[0, 3] = 0.1
      return [action]

  class FakeBalance:
    def get_inputs(self):
      return [SimpleNamespace(name="observations", shape=[1, 516])]

    def get_outputs(self):
      return [SimpleNamespace(shape=[1, 15])]

    def run(self, _, inputs):
      return [np.zeros((1, 15), dtype=np.float32)]

  class DummyActor:
    history_length = 10

    def __call__(self, obs):
      return torch.zeros((1, 29))

  def fake_session(path, *args, **kwargs):
    if path.endswith("model_encoder.onnx"):
      return FakeEncoder()
    if path.endswith("model_decoder.onnx"):
      return FakeDecoder()
    return FakeBalance()

  monkeypatch.setattr(ort, "InferenceSession", fake_session)
  monkeypatch.setattr(
    g1_teleop_policy,
    "_load_smpl_actor",
    lambda _, offsets, device: (DummyActor(), torch.ones_like(offsets)),
  )

  # Simulation must stay on Balance.onnx unchanged.
  sim_policy = g1_teleop_policy.G1TeleopPolicy(tmp_path, tmp_path, "cpu", simulation=True)
  assert isinstance(sim_policy._standing, g1_teleop_policy._G1StandingPolicy)

  # Real robot must select SonicIdlePolicy.
  enc_inputs.clear()
  dec_inputs.clear()
  real_policy = g1_teleop_policy.G1TeleopPolicy(
    tmp_path, tmp_path, "cpu", simulation=False
  )
  assert isinstance(real_policy._standing, sonic_idle_policy.SonicIdlePolicy)
  # Warmup ran once during __init__.
  assert len(enc_inputs) == 1 and len(dec_inputs) == 1
  enc_inputs.clear()
  dec_inputs.clear()

  real_policy.seed_command(
    deploy_pico._SONIC_INIT_Q,
    deploy_pico._SONIC_INIT_KP,
    deploy_pico._SONIC_INIT_KD,
  )
  q = np.asarray(deploy_pico._SONIC_INIT_Q, dtype=np.float32).copy()
  q[6] += 0.05  # right_hip_pitch_joint (hardware idx 6 -> IsaacLab idx 1)
  dq = np.zeros(29, dtype=np.float32)
  dq[6] = -0.2
  # 90 deg yaw quaternion: heading alignment must still yield identity 6D rotation!
  yaw90 = np.array([2**-0.5, 0.0, 0.0, 2**-0.5], dtype=np.float32)
  state = g1_teleop_policy.G1State(
    1.0, yaw90, np.array([0.01, -0.02, 0.03], dtype=np.float32), q, dq
  )
  idle = PicoControl(PicoMode.PLANNER)

  # Tick 0: direct handoff (blend=1.0) with ZERO gain/damping jump from InitControl.
  t0 = real_policy.step(state, idle, 1.0)
  np.testing.assert_allclose(t0.kp, deploy_pico._SONIC_INIT_KP, atol=1e-4)
  np.testing.assert_allclose(t0.kd, deploy_pico._SONIC_INIT_KD, atol=1e-4)
  expected_q1 = (
    sonic_idle_policy.SONIC_DEFAULT_Q[1] + 0.1 * sonic_idle_policy.SONIC_ACTION_SCALE[1]
  )
  assert t0.q[1] == pytest.approx(expected_q1, abs=1e-5)

  # Verify encoder input layout (1762 dims): mode=0, raw default angles in IsaacLab order,
  # zero velocities, identity 6D rotation at offset 601, unused slots zero.
  enc0 = enc_inputs[0][0]
  np.testing.assert_array_equal(enc0[:4], 0.0)
  default_isaac = np.asarray(sonic_idle_policy.SONIC_DEFAULT_Q, dtype=np.float32)[
    sonic_idle_policy.MUJOCO_TO_ISAACLAB
  ]
  np.testing.assert_allclose(enc0[4:294], np.tile(default_isaac, 10), atol=1e-6)
  np.testing.assert_array_equal(enc0[294:601], 0.0)
  np.testing.assert_allclose(
    enc0[601:661], np.tile([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], 10), atol=1e-5
  )
  np.testing.assert_array_equal(enc0[661:], 0.0)

  # Verify decoder input layout (994 dims): token(64), gyro(30), q_isaac(290),
  # dq_isaac(290), last_action(290, zeros on tick 0), gravity(30).
  # Prior unseen slots [0..8] are zero-padded to match SONIC C++ StateLogger::makeZeroEntry_().
  dec0 = dec_inputs[0][0]
  np.testing.assert_allclose(dec0[:64], 0.25)
  gyro_hist0 = dec0[64:94].reshape(10, 3)
  np.testing.assert_array_equal(gyro_hist0[:9], 0.0)
  np.testing.assert_allclose(gyro_hist0[9], [0.01, -0.02, 0.03], atol=1e-6)
  q_hist0 = dec0[94:384].reshape(10, 29)
  np.testing.assert_array_equal(q_hist0[:9], 0.0)
  assert q_hist0[9, 1] == pytest.approx(0.05, abs=1e-6)
  dq_hist0 = dec0[384:674].reshape(10, 29)
  np.testing.assert_array_equal(dq_hist0[:9], 0.0)
  assert dq_hist0[9, 1] == pytest.approx(-0.2, abs=1e-6)
  np.testing.assert_array_equal(dec0[674:964], 0.0)
  grav_hist0 = dec0[964:994].reshape(10, 3)
  np.testing.assert_array_equal(grav_hist0[:9], 0.0)
  np.testing.assert_allclose(grav_hist0[9], [0.0, 0.0, -1.0], atol=1e-5)

  # Tick 1: tick-0 observation shifts into slot 8, and previous action [3]=0.1 appears in slot 9.
  real_policy.step(state, idle, 1.02)
  q_hist1 = dec_inputs[1][0, 94:384].reshape(10, 29)
  np.testing.assert_array_equal(q_hist1[:8], 0.0)
  assert q_hist1[8, 1] == pytest.approx(0.05, abs=1e-6)
  assert q_hist1[9, 1] == pytest.approx(0.05, abs=1e-6)
  act_hist1 = dec_inputs[1][0, 674:964].reshape(10, 29)
  np.testing.assert_array_equal(act_hist1[:9], 0.0)
  assert act_hist1[9, 3] == pytest.approx(0.1)

  # Switching Planner -> Pose -> Planner uses 0.25s blend (smoothly transitioning hip_pitch gains).
  window = np.zeros((10, 76), dtype=np.float32)
  window[:, 72] = 1.0
  pose_t0 = real_policy.step(state, PicoControl(PicoMode.POSE, window), 1.04)
  assert pose_t0.kp[0] == pytest.approx(deploy_pico._SONIC_INIT_KP[0], abs=1e-3)
  pose_settled = real_policy.step(state, PicoControl(PicoMode.POSE, window), 1.30)
  assert pose_settled.kp[0] == pytest.approx(
    float(real_policy._pose_gains[0, real_policy._to_dds[0]]), abs=1e-3
  )
  back_t0 = real_policy.step(state, idle, 1.32)
  assert back_t0.kp[0] == pytest.approx(pose_settled.kp[0], abs=1e-3)
  back_settled = real_policy.step(state, idle, 1.60)
  assert back_settled.kp[0] == pytest.approx(deploy_pico._SONIC_INIT_KP[0], abs=1e-3)


def test_real_sonic_idle_onnx_outputs_are_finite_and_symmetric():
  from pathlib import Path
  from supermimic.utils.g1_teleop_policy import G1State
  from supermimic.utils.sonic_idle_policy import (
    SONIC_DEFAULT_Q,
    SonicIdlePolicy,
    has_sonic_release_policy,
  )

  sonic_root = Path.home() / "reprod/SONIC/GR00T-WholeBodyControl"
  if not has_sonic_release_policy(sonic_root):
    pytest.skip("Local SONIC release ONNX models not installed")

  policy = SonicIdlePolicy(sonic_root)
  q = np.asarray(SONIC_DEFAULT_Q, dtype=np.float32)
  zero = np.zeros(29, dtype=np.float32)
  # Test upright (0 deg) and +5 deg forward pitch (matching real G1 IMU resting pitch).
  for pitch_deg in (0.0, 5.0):
    policy.reset()
    rad = np.deg2rad(pitch_deg)
    quat = np.array([np.cos(rad / 2), 0.0, np.sin(rad / 2), 0.0], dtype=np.float32)
    grav = np.array([np.sin(rad), 0.0, -np.cos(rad)], dtype=np.float32)
    state = G1State(0.0, quat, np.zeros(3, dtype=np.float32), q, zero)
    target = policy.step(state, grav)
    assert np.isfinite(target).all()
    # Left/right leg hip_pitch, knee, ankle_pitch must stay nearly symmetric (no stepping lunge!).
    assert abs(float(target[0] - target[6])) < 0.10
    assert abs(float(target[3] - target[9])) < 0.10
    assert abs(float(target[4] - target[10])) < 0.15
    # Upper-body arms stay close to InitControl pose (no sudden arm drop).
    assert np.max(np.abs(target[15:] - q[15:])) < 0.35


def test_real_deploy_logger_records_phases_and_flushes_on_keyboard_interrupt(
  monkeypatch, tmp_path
):
  pytest.importorskip("zmq")
  import csv
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_STOP, NUM_MOTORS
  from supermimic.utils.g1_teleop_policy import G1State
  from supermimic.utils.real_deploy_logger import RealDeployLogger, StepDiagnostics
  from supermimic.utils.smpl_replay import SmplReplayClip

  clock = SimpleNamespace(now=50.0)
  monkeypatch.setattr(deploy_pico.time, "monotonic", lambda: clock.now)
  monkeypatch.setattr(
    deploy_pico.time,
    "sleep",
    lambda dt: setattr(clock, "now", clock.now + max(dt, CONTROL_DT)),
  )

  q = np.asarray(deploy_pico._SONIC_INIT_Q, dtype=np.float32)
  dq = np.zeros(NUM_MOTORS, dtype=np.float32)
  quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
  gyro = np.array([0.01, -0.02, 0.03], dtype=np.float32)

  def make_state(now):
    return G1State(now - 0.005, quat, gyro, q, dq)

  g1 = SimpleNamespace(
    state=Mock(side_effect=make_state),
    acquire=Mock(),
    send=Mock(),
  )
  step_calls = 0
  step_info = StepDiagnostics(
    raw_action=np.full(NUM_MOTORS, 0.125, dtype=np.float32),
    token_state=np.full(64, 0.0625, dtype=np.float32),
    ori6=np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32),
    init_heading=quat,
    gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
    blend=1.0,
    effort_scale_min=1.0,
  )

  def fake_step(state, control, now):
    nonlocal step_calls
    step_calls += 1
    if step_calls == 4:
      raise KeyboardInterrupt
    return SimpleNamespace(
      q=q + 0.01,
      kp=np.asarray(deploy_pico._SONIC_INIT_KP, dtype=np.float32),
      kd=np.asarray(deploy_pico._SONIC_INIT_KD, dtype=np.float32),
    )

  policy = SimpleNamespace(
    standing_policy_name="SONIC release (model_encoder + model_decoder)",
    last_step_info=step_info,
    seed_command=Mock(),
    step=Mock(side_effect=fake_step),
    reset=Mock(),
  )
  frames = np.zeros((2, 76), dtype=np.float32)
  frames[:, 72] = 1.0
  clip = SmplReplayClip("interrupt_clip", frames)

  # Enter #1 (start InitControl), 1 hold tick at Init Done, Enter #2 (start Planner Idle).
  enter_replies = iter([True, False, True])
  monkeypatch.setattr(deploy_pico, "_read_enter", lambda *, timeout: next(enter_replies, False))

  log_dir = tmp_path / "real_run"
  logger = RealDeployLogger(log_dir, metadata={"clip": clip.name})
  with pytest.raises(KeyboardInterrupt):
    deploy_pico._run_real_replay(g1, policy, clip, diag_logger=logger)

  # Robot must be damped immediately before closing logs.
  assert g1.send.call_args_list[-1].args == (G1_STOP,)
  policy.reset.assert_called_once()

  # Verify SONIC-compatible CSVs, command CSVs, metadata, and trajectory.npz exist and match.
  for filename in (
    "metadata.json",
    "base_quat.csv",
    "base_ang_vel.csv",
    "q.csv",
    "dq.csv",
    "action.csv",
    "token_state.csv",
    "motion_name.csv",
    "cmd_q.csv",
    "cmd_kp.csv",
    "cmd_kd.csv",
    "diagnostics.csv",
    "trajectory.npz",
  ):
    assert (log_dir / filename).is_file(), f"missing {filename}"

  meta = json.loads((log_dir / "metadata.json").read_text())
  assert meta["exit_reason"] == "keyboard_interrupt"
  assert meta["phase_counts"]["init_ramp"] == 150
  assert meta["phase_counts"]["init_hold"] == 1
  assert meta["phase_counts"]["planner_idle"] == 3
  assert meta["frame_count"] == 154

  with (log_dir / "token_state.csv").open() as handle:
    rows = list(csv.reader(handle))
  assert len(rows) == 155  # header + 154 frames
  # Last frame (planner_idle) has non-zero token_state; init_ramp frame 0 has zeros.
  assert float(rows[1][5]) == pytest.approx(0.0)
  assert float(rows[-1][5]) == pytest.approx(0.0625)

  npz = np.load(log_dir / "trajectory.npz")
  assert npz["q"].shape == (154, NUM_MOTORS)
  assert npz["cmd_q"].shape == (154, NUM_MOTORS)
  assert npz["action"].shape == (154, NUM_MOTORS)
  assert npz["token_state"].shape == (154, 64)
  assert npz["robot_tick_ms"].shape == (154,)
  np.testing.assert_allclose(npz["action"][-1], 0.125)
  np.testing.assert_allclose(npz["cmd_q"][-1], q + 0.01)


def test_real_dds_bridge_poll_state_and_keepalive_cadence(monkeypatch):
  from supermimic.scripts import deploy_pico
  from supermimic.utils import g1_dds_bridge
  from supermimic.utils.g1_dds_bridge import (
    G1_ACQUIRE,
    G1_STATE_REAL,
    G1_STOP,
    G1_TARGET,
    G1Dds,
    NUM_MOTORS,
    REAL_CMD_INTERVAL,
  )

  class FakeInvalidSample:
    pass

  def make_msg(crc: int, tick: int, q0: float):
    motors = [SimpleNamespace(q=0.0, dq=0.0) for _ in range(NUM_MOTORS)]
    motors[0].q = q0
    return SimpleNamespace(
      crc=crc,
      tick=tick,
      mode_machine=5,
      imu_state=SimpleNamespace(quaternion=(1.0, 0.0, 0.0, 0.0), gyroscope=(0.0, 0.0, 0.0)),
      motor_state=motors,
    )

  # 1) poll_state() keeps only the newest valid sample, skips InvalidSample, checks CRC,
  #    and packs hardware tick into G1_STATE_REAL (unpacked cleanly by deploy_pico).
  channel, peer = socket.socketpair(type=socket.SOCK_SEQPACKET)
  with channel, peer:
    channel.setblocking(False)
    peer.setblocking(False)
    robot = G1Dds.__new__(G1Dds)
    robot._channel = channel
    robot._real = True
    robot._crc = SimpleNamespace(Crc=Mock(return_value=42))
    robot._state = None
    robot._invalid_sample_type = FakeInvalidSample
    robot._state_reader = SimpleNamespace(
      take=Mock(
        side_effect=[
          [make_msg(42, 1000, 0.1), make_msg(42, 1005, 0.25), FakeInvalidSample()],
          [make_msg(99, 1010, 0.9)],  # bad CRC must be dropped
          [],
        ]
      )
    )

    assert robot.poll_state(10.0) is True
    raw = peer.recv(4096)
    assert len(raw) == G1_STATE_REAL.size
    parsed = deploy_pico._unpack_g1_state(raw)
    assert parsed is not None
    assert parsed.robot_tick_ms == 1005
    assert parsed.q[0] == pytest.approx(0.25)

    assert robot.poll_state(10.01) is False
    assert robot.poll_state(10.02) is False
    with pytest.raises(BlockingIOError):
      peer.recv(4096)

  # 2) run(..., real=True) writes immediately on new 50 Hz target and limits keepalive
  #    rewrites to REAL_CMD_INTERVAL (100 Hz) instead of busy-spinning at 500 Hz.
  clock = SimpleNamespace(now=200.0)
  writes: list[tuple[float, bool]] = []
  damps = 0
  polls = 0

  class FakeRobot:
    has_state = True

    def __init__(self, sock, iface, real, dex3):
      self._sock = sock
      self._fresh_until = 0.0

    def poll_state(self, now):
      nonlocal polls
      polls += 1
      self._fresh_until = now + 0.1
      return True

    def fresh(self, now, timeout):
      return now <= self._fresh_until

    def acquire(self):
      pass

    def write(self, packet, send_hands):
      writes.append((clock.now, send_hands))

    def damp(self):
      nonlocal damps
      damps += 1

    def close(self):
      pass

  srv, cli = socket.socketpair(type=socket.SOCK_SEQPACKET)
  with srv, cli:
    srv.setblocking(False)
    cli.setblocking(False)
    target_pkt = G1_TARGET.pack(*([0.0] * (3 * NUM_MOTORS)))
    cli.send(G1_ACQUIRE)
    steps = 0

    def fake_select(rlist, wlist, xlist, timeout):
      nonlocal steps
      clock.now += timeout
      steps += 1
      if steps == 1:
        assert cli.recv(4096) == G1_ACQUIRE
        cli.send(target_pkt)
        return (rlist, [], [])
      if steps == 4:
        # Send second 50 Hz target packet after one 10 ms keepalive.
        cli.send(target_pkt)
        return (rlist, [], [])
      if steps == 6:
        cli.send(G1_STOP)
        return (rlist, [], [])
      if steps >= 7:
        cli.close()
        return (rlist, [], [])
      return ([], [], [])

    monkeypatch.setattr(g1_dds_bridge, "G1Dds", FakeRobot)
    monkeypatch.setattr(g1_dds_bridge.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(g1_dds_bridge.select, "select", fake_select)

    g1_dds_bridge.run(srv, "eth0", real=True, dex3=False)

  assert polls >= 2
  # Initial command sent immediately, keepalive only after REAL_CMD_INTERVAL,
  # second command sent immediately with send_hands=True, then damped on G1_STOP.
  assert len(writes) == 3
  assert writes[0][1] is True
  assert writes[1][0] - writes[0][0] == pytest.approx(REAL_CMD_INTERVAL, abs=1e-6)
  assert writes[1][1] is False
  assert writes[2][1] is True
  assert damps >= 1


def test_real_pico_teleop_requires_enter_runs_init_idle_pose_and_exits_on_second_chord(
  monkeypatch, tmp_path
):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_STOP, G1_TARGET, NUM_MOTORS
  from supermimic.utils.g1_teleop_policy import G1State
  from supermimic.utils.pico_input import PicoControl
  from supermimic.utils.real_deploy_logger import RealDeployLogger

  clock = SimpleNamespace(now=10.0)
  monkeypatch.setattr(deploy_pico.time, "monotonic", lambda: clock.now)
  monkeypatch.setattr(
    deploy_pico.time,
    "sleep",
    lambda dt: setattr(clock, "now", clock.now + max(dt, CONTROL_DT)),
  )
  # Even when stdin is NOT a tty, real PICO teleop must still require Enter confirmation.
  monkeypatch.setattr(deploy_pico.sys.stdin, "isatty", lambda: False)

  q = np.asarray(deploy_pico._SONIC_INIT_Q, dtype=np.float32)
  dq = np.zeros(NUM_MOTORS, dtype=np.float32)
  quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
  gyro = np.zeros(3, dtype=np.float32)

  def make_state(now, timeout=0.1):
    return G1State(now - 0.002, quat, gyro, q, dq, robot_tick_ms=int(now * 1000))

  g1 = SimpleNamespace(
    state=Mock(side_effect=make_state),
    acquire=Mock(),
    send=Mock(),
  )
  policy = SimpleNamespace(
    seed_command=Mock(),
    step=Mock(
      return_value=SimpleNamespace(
        q=q,
        kp=np.asarray(deploy_pico._SONIC_INIT_KP, dtype=np.float32),
        kd=np.asarray(deploy_pico._SONIC_INIT_KD, dtype=np.float32),
      )
    ),
    last_step_info=None,
    reset=Mock(),
  )

  off = PicoControl(PicoMode.OFF)
  stale_stop = PicoControl(PicoMode.OFF, stop_requested=True)
  idle = PicoControl(PicoMode.PLANNER)
  pose_win = np.zeros((10, 76), dtype=np.float32)
  pose_win[:, 72] = 1.0
  pose = PicoControl(PicoMode.POSE, pose_win, pose_revision=1)
  stop = PicoControl(PicoMode.OFF, stop_requested=True)

  # 2 wait-for-Enter ticks (including a stop_requested before Enter that must be ignored),
  # 1 Enter tick -> acquire(),
  # 150 ticks 3s InitControl ramp + 2 hold ticks at Init Done,
  # 1st A+B+X+Y -> 2 ticks Planner Idle -> A+X -> 2 ticks SMPL Pose -> 2nd A+B+X+Y -> EXIT!
  controls = (
    [off, stale_stop, off]
    + [off] * 150
    + [off, off]
    + [idle, idle, pose, pose, stop]
  )
  ctrl_iter = iter(controls)
  receiver = SimpleNamespace(poll=Mock(side_effect=lambda **_: next(ctrl_iter)))
  enter_replies = iter([False, False, True])
  monkeypatch.setattr(deploy_pico, "_read_enter", lambda *, timeout: next(enter_replies, False))

  log_dir = tmp_path / "real_teleop"
  logger = RealDeployLogger(log_dir, metadata={"target": "real"})

  deploy_pico._run_loop(receiver, g1, policy, sim=None, diag_logger=logger)

  # Must acquire once after Enter, seed SonicIdlePolicy handoff, step Planner -> Pose,
  # send G1_STOP, flush logs with exit_reason="pico_stop", and RETURN (exit process).
  g1.acquire.assert_called_once()
  policy.seed_command.assert_called_once_with(
    deploy_pico._SONIC_INIT_Q,
    deploy_pico._SONIC_INIT_KP,
    deploy_pico._SONIC_INIT_KD,
  )
  assert [call.args[1].mode for call in policy.step.call_args_list] == [
    PicoMode.PLANNER,
    PicoMode.PLANNER,
    PicoMode.POSE,
    PicoMode.POSE,
  ]
  sent = [call.args[0] for call in g1.send.call_args_list]
  # 150 init_ramp + 2 init_hold + 2 planner_idle + 2 smpl_pose + 1 G1_STOP
  assert len(sent) == 157
  assert all(len(pkt) == G1_TARGET.size for pkt in sent[:-1])
  assert sent[-1] == G1_STOP

  meta = json.loads((log_dir / "metadata.json").read_text())
  assert meta["exit_reason"] == "pico_stop"
  assert meta["phase_counts"]["init_ramp"] == 150
  assert meta["phase_counts"]["init_hold"] == 2
  assert meta["phase_counts"]["planner_idle"] == 2
  assert meta["phase_counts"]["smpl_pose"] == 2


def test_real_pico_teleop_blocks_premature_planner_before_init_done(monkeypatch):
  pytest.importorskip("zmq")
  from supermimic.scripts import deploy_pico
  from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_STOP, NUM_MOTORS
  from supermimic.utils.g1_teleop_policy import G1State
  from supermimic.utils.pico_input import PicoControl

  clock = SimpleNamespace(now=10.0)
  monkeypatch.setattr(deploy_pico.time, "monotonic", lambda: clock.now)
  monkeypatch.setattr(
    deploy_pico.time,
    "sleep",
    lambda dt: setattr(clock, "now", clock.now + max(dt, CONTROL_DT)),
  )
  monkeypatch.setattr(deploy_pico.sys.stdin, "isatty", lambda: False)

  q = np.asarray(deploy_pico._SONIC_INIT_Q, dtype=np.float32)
  state = G1State(10.0, np.array([1.0, 0.0, 0.0, 0.0], np.float32), np.zeros(3, np.float32), q, np.zeros(NUM_MOTORS, np.float32))
  g1 = SimpleNamespace(state=Mock(return_value=state), acquire=Mock(), send=Mock())
  policy = SimpleNamespace(seed_command=Mock(), step=Mock(), last_step_info=None)

  # PICO accidentally enters PLANNER during the 3s InitControl ramp, stays PLANNER
  # past Init Done, then user presses 2nd A+B+X+Y to stop and exit.
  idle = PicoControl(PicoMode.PLANNER)
  stop = PicoControl(PicoMode.OFF, stop_requested=True)
  controls = [PicoControl(PicoMode.OFF)] + [idle] * 152 + [stop]
  ctrl_iter = iter(controls)
  receiver = SimpleNamespace(poll=Mock(side_effect=lambda **_: next(ctrl_iter)))
  monkeypatch.setattr(deploy_pico, "_read_enter", lambda *, timeout: True)

  deploy_pico._run_loop(receiver, g1, policy, sim=None)

  # Must NOT jump into Planner Idle in midair on the hoist; must exit cleanly on stop chord.
  policy.seed_command.assert_not_called()
  policy.step.assert_not_called()
  assert g1.send.call_args_list[-1].args == (G1_STOP,)


def test_motion_replay_clip_strided_window_and_joint_reordering(tmp_path):
  from supermimic.utils.g1_dds_bridge import G1_JOINTS, NUM_MOTORS
  from supermimic.utils.smpl_replay import MOTION_FRAME_DIM, MotionReplayClip

  n_frames = 20
  # Reverse joint order in the saved dataset to test automatic remapping to G1_JOINTS.
  reversed_names = list(reversed(G1_JOINTS))
  (tmp_path / "joint_names.json").write_text(json.dumps(reversed_names))
  (tmp_path / "motion_names.json").write_text(json.dumps(["clip_a", "clip_b"]))
  np.save(tmp_path / "motion_ends.npy", np.array([8, n_frames], dtype=np.int64))

  q_all = np.zeros((n_frames, NUM_MOTORS), dtype=np.float32)
  dq_all = np.zeros((n_frames, NUM_MOTORS), dtype=np.float32)
  for t in range(n_frames):
    # Put frame index into left_hip_pitch_joint (last index in reversed_names -> index 0 after remap)
    q_all[t, -1] = float(t)
    dq_all[t, -1] = -float(t)
  quat_all = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_frames, 1))
  np.save(tmp_path / "joint_pos.npy", q_all)
  np.save(tmp_path / "joint_vel.npy", dq_all)
  np.save(tmp_path / "root_quat_w.npy", quat_all)

  clip = MotionReplayClip.load(tmp_path, "clip_b")
  assert clip.frames.shape == (12, MOTION_FRAME_DIM)
  # Stride 5 lookahead [0, 5, 10, 11, 11, ...] on clip_b (global frames 8..19)
  win = clip.window(0)
  assert win.shape == (10, MOTION_FRAME_DIM)
  expected_t = np.array([8, 13, 18, 19, 19, 19, 19, 19, 19, 19], dtype=np.float32)
  np.testing.assert_allclose(win[:, 0], expected_t)
  np.testing.assert_allclose(win[:, NUM_MOTORS], -expected_t)


def test_g1_motion_encoder_goal_parity_and_real_replay_handoff():
  from pathlib import Path
  from supermimic.representations import assemble_anchor_window
  from supermimic.utils.g1_dds_bridge import NUM_MOTORS
  from supermimic.utils.g1_teleop_policy import G1State, G1TeleopPolicy, build_motion_goal
  from supermimic.utils.pico_input import PicoControl
  from supermimic.utils.smpl_replay import MotionReplayClip
  from supermimic.utils.sonic_idle_policy import SONIC_DEFAULT_Q, SONIC_KD, SONIC_KP

  # 1) Exact parity between build_motion_goal and representations.assemble_anchor_window.
  torch.manual_seed(7)
  root_q = torch.randn(1, 4)
  root_q = root_q / root_q.norm(dim=-1, keepdim=True)
  target_q = torch.randn(1, 10, 4)
  target_q = target_q / target_q.norm(dim=-1, keepdim=True)
  content = torch.randn(1, 10, 2 * NUM_MOTORS)
  win = torch.cat((content, target_q), dim=-1)
  ident = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
  goal = build_motion_goal(win, root_q, ident)
  _, rel_ori_ref = assemble_anchor_window(torch.zeros(1, 3), root_q, torch.zeros(1, 10, 3), target_q)
  expected = torch.cat((content.reshape(1, -1), rel_ori_ref), dim=-1)
  torch.testing.assert_close(goal, expected, atol=1e-6, rtol=0.0)

  # 2) If local acp-official-g1 checkpoint & dataset are present, verify real G1TeleopPolicy
  #    loads the G1 motion encoder, blends smoothly from SonicIdlePolicy, and rejects SMPL mismatch.
  repo = Path(__file__).resolve().parents[1]
  g1_ckpt = repo / "checkpoints/acp-official-g1/logs/SuperMimic-GenCoord-G1/2026-11-20_14-47-20"
  smpl_ckpt = repo / "checkpoints/acp-smpl-only/logs/SuperMimic-GenCoord-G1/2026-11-20_14-48-20"
  dataset = repo / "datasets/bones-seed-cci-smoke"
  sonic_root = Path.home() / "reprod/SONIC/GR00T-WholeBodyControl"
  if not (g1_ckpt.is_dir() and dataset.is_dir() and sonic_root.is_dir()):
    pytest.skip("Local G1 checkpoint, dataset, or SONIC checkout not present")

  if smpl_ckpt.is_dir():
    with pytest.raises(ValueError, match="has no 'g1'"):
      G1TeleopPolicy(sonic_root, smpl_ckpt, "cpu", simulation=False, pose_encoder="g1")

  clip = MotionReplayClip.load(dataset, "dancing_routine_1_003__A082_M")
  policy = G1TeleopPolicy(sonic_root, g1_ckpt, "cpu", simulation=False, pose_encoder="g1")
  policy.seed_command(SONIC_DEFAULT_Q, SONIC_KP, SONIC_KD)
  q = np.asarray(SONIC_DEFAULT_Q, dtype=np.float32)
  dq = np.zeros(NUM_MOTORS, dtype=np.float32)
  state = G1State(0.0, np.array([1.0, 0.0, 0.0, 0.0], np.float32), np.zeros(3, np.float32), q, dq)

  idle_tgt = policy.step(state, PicoControl(PicoMode.PLANNER), 0.0)
  pose_t0 = policy.step(state, PicoControl(PicoMode.POSE, clip.window(0), pose_revision=0), 0.02)
  pose_settled = policy.step(state, PicoControl(PicoMode.POSE, clip.window(15), pose_revision=0), 0.32)
  assert np.isfinite(pose_t0.q).all() and np.isfinite(pose_settled.q).all()
  # At t=0 of Planner -> G1 motion handoff, gains match Planner Idle smoothly (0.25 s blend).
  np.testing.assert_allclose(pose_t0.kp, idle_tgt.kp, atol=1e-4)
  assert policy.smpl_reference is None


def test_trt_export_pose_actor_onnx_matches_pytorch(tmp_path):
  import onnxruntime as ort
  from supermimic.models import MultiEncoderAE
  from supermimic.tasks.task_spec import TaskSpec, build_actor_obs_td
  from supermimic.utils.trt_runtime import export_pose_actor_onnx

  torch.manual_seed(0)
  specs = [
    TaskSpec(name="motion", goal_dim=64, extract_training_goal=lambda *_: torch.zeros(1, 64)),
    TaskSpec(name="smpl", goal_dim=78, extract_training_goal=lambda *_: torch.zeros(1, 78)),
  ]
  actor = MultiEncoderAE(
    obs_dim=16,
    action_dim=29,
    task_specs=specs,
    slot_mix={"smpl": 1.0},
    latent_dim=8,
    hidden_dims=(32, 16),
    latent_bc_weight=0.0,
    history_length=4,
  ).eval()
  # Populate non-trivial normalizer stats.
  actor.obs_normalizer._mean.copy_(torch.linspace(-0.5, 0.5, 16))
  actor.obs_normalizer._std.copy_(torch.linspace(0.5, 1.5, 16))
  actor.goal_normalizers["smpl"]._mean.copy_(torch.linspace(-1.0, 1.0, 78))
  actor.goal_normalizers["smpl"]._std.copy_(torch.linspace(0.5, 2.0, 78))

  ckpt_dir = tmp_path / "ckpt"
  ckpt_dir.mkdir()
  torch.save(actor.state_dict(), ckpt_dir / "actor.pt")
  cache_dir = tmp_path / "cache"

  onnx_path = export_pose_actor_onnx(actor, "smpl", ckpt_dir, cache_dir=cache_dir)
  assert onnx_path.is_file()
  # Second export hits cache without rewriting.
  mtime = onnx_path.stat().st_mtime_ns
  assert export_pose_actor_onnx(actor, "smpl", ckpt_dir, cache_dir=cache_dir) == onnx_path
  assert onnx_path.stat().st_mtime_ns == mtime

  goal = torch.randn(1, 78, dtype=torch.float32)
  history = torch.randn(1, 4, 16, dtype=torch.float32)
  with torch.inference_mode():
    expected = actor(build_actor_obs_td({"smpl": goal}, history)).numpy()

  sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
  (actual,) = sess.run(None, {"goal": goal.numpy(), "history": history.numpy()})
  np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)


def test_real_policy_uses_trt_backend_for_idle_and_pose_and_falls_back(tmp_path, monkeypatch):
  from pathlib import Path
  import yaml
  from supermimic.models import MultiEncoderAE
  from supermimic.tasks.task_spec import TaskSpec
  from supermimic.utils import g1_teleop_policy, trt_runtime
  from supermimic.utils.g1_dds_bridge import NUM_MOTORS
  from supermimic.utils.pico_input import PicoControl
  from supermimic.utils.sonic_idle_policy import SONIC_DEFAULT_Q, SONIC_KD, SONIC_KP

  # Build minimal SONIC release directory + dummy MultiEncoderAE checkpoint.
  release = tmp_path / "gear_sonic_deploy/policy/release"
  release.mkdir(parents=True)
  (release / "model_encoder.onnx").write_bytes(b"enc")
  (release / "model_decoder.onnx").write_bytes(b"dec")
  (release / "observation_config.yaml").write_text(
    yaml.safe_dump(
      {
        "observations": [
          {"name": "token_state", "enabled": True},
          {"name": "his_base_angular_velocity_10frame_step1", "enabled": True},
          {"name": "his_body_joint_positions_10frame_step1", "enabled": True},
          {"name": "his_body_joint_velocities_10frame_step1", "enabled": True},
          {"name": "his_last_actions_10frame_step1", "enabled": True},
          {"name": "his_gravity_dir_10frame_step1", "enabled": True},
        ],
        "encoder": {
          "dimension": 64,
          "encoder_observations": [
            {"name": "encoder_mode_4", "enabled": True},
            {"name": "motion_joint_positions_10frame_step5", "enabled": True},
            {"name": "motion_anchor_orientation_10frame_step5", "enabled": True},
          ],
          "encoder_modes": [{"name": "g1", "mode_id": 0}],
        },
      }
    )
  )
  specs = [TaskSpec(name="smpl", goal_dim=780, extract_training_goal=lambda *_: torch.zeros(1, 780))]
  actor = MultiEncoderAE(
    obs_dim=6 + 3 * NUM_MOTORS,
    action_dim=NUM_MOTORS,
    task_specs=specs,
    slot_mix={"smpl": 1.0},
    latent_dim=32,
    hidden_dims=(16,),
    latent_bc_weight=0.0,
    history_length=10,
  ).eval()
  ckpt_dir = tmp_path / "ckpt"
  ckpt_dir.mkdir()
  torch.save(actor.state_dict(), ckpt_dir / "actor.pt")
  monkeypatch.setattr(
    g1_teleop_policy,
    "_load_smpl_actor",
    lambda _, offsets, device: (actor, torch.ones_like(offsets)),
  )

  # 1) Reject trt in simulation or when TRT library is absent.
  with pytest.raises(ValueError, match="only supported for real"):
    g1_teleop_policy.G1TeleopPolicy(tmp_path, ckpt_dir, "cpu", simulation=True, backend="trt")

  monkeypatch.setattr(trt_runtime, "is_trt_available", lambda: False)
  with pytest.raises(RuntimeError, match="TensorRT GPU backend requested"):
    g1_teleop_policy.G1TeleopPolicy(tmp_path, ckpt_dir, "cpu", simulation=False, backend="trt")

  # Auto falls back cleanly to CPU when TRT is unavailable.
  import onnxruntime as ort

  class DummyOrt:
    def __init__(self, path, *args, **kwargs):
      self._name = Path(path).name

    def get_inputs(self):
      dim = (4 + 290 + 60) if self._name == "model_encoder.onnx" else (64 + 930)
      return [SimpleNamespace(name="obs_dict", shape=[1, dim])]

    def get_outputs(self):
      dim = 64 if self._name == "model_encoder.onnx" else NUM_MOTORS
      return [SimpleNamespace(name="out", shape=[1, dim])]

    def run(self, *_):
      dim = 64 if self._name == "model_encoder.onnx" else NUM_MOTORS
      return [np.zeros((1, dim), dtype=np.float32)]

  monkeypatch.setattr(ort, "InferenceSession", DummyOrt)
  fallback = g1_teleop_policy.G1TeleopPolicy(tmp_path, ckpt_dir, "cpu", simulation=False, backend="auto")
  assert fallback.inference_backend == "cpu"
  fallback.close()

  # 2) Mock TensorRT engines and verify Idle + SMPL Pose both route through TRT and close cleanly.
  created: list[object] = []

  class FakeTrtEngine:
    def __init__(self, onnx_path, *, use_fp16=False, cache_dir=None):
      self.onnx_path = Path(onnx_path)
      self.use_fp16 = use_fp16
      self.calls = 0
      self.closed = False
      if self.onnx_path.name == "model_encoder.onnx":
        self.input_names = ("obs_dict",)
        self.input_numels = (4 + 290 + 60,)
        self.output_numel = 64
      elif self.onnx_path.name == "model_decoder.onnx":
        self.input_names = ("obs_dict",)
        self.input_numels = (64 + 930,)
        self.output_numel = NUM_MOTORS
      else:
        self.input_names = ("goal", "history")
        self.input_numels = (780, 10 * (6 + 3 * NUM_MOTORS))
        self.output_numel = NUM_MOTORS
      created.append(self)

    def run(self, *inputs):
      assert len(inputs) == len(self.input_numels)
      for arr, expected in zip(inputs, self.input_numels, strict=True):
        assert np.asarray(arr).size == expected
      self.calls += 1
      val = 0.2 if self.onnx_path.name == "model_decoder.onnx" else 0.1
      return np.full(self.output_numel, val, dtype=np.float32)

    def close(self):
      self.closed = True

  monkeypatch.setattr(trt_runtime, "is_trt_available", lambda: True)
  monkeypatch.setattr(trt_runtime, "TrtEngine", FakeTrtEngine)
  monkeypatch.setattr(
    trt_runtime,
    "export_pose_actor_onnx",
    lambda a, task, ckpt, **kw: ckpt / f"{task}.onnx",
  )

  policy = g1_teleop_policy.G1TeleopPolicy(
    tmp_path, ckpt_dir, "cpu", simulation=False, backend="trt", use_fp16=False
  )
  assert policy.inference_backend == "tensorrt_fp32"
  assert "TensorRT FP32" in policy.standing_policy_name
  assert len(created) == 3  # SONIC encoder, SONIC decoder, SuperMimic SMPL actor

  policy.seed_command(SONIC_DEFAULT_Q, SONIC_KP, SONIC_KD)
  q = np.asarray(SONIC_DEFAULT_Q, dtype=np.float32)
  dq = np.zeros(NUM_MOTORS, dtype=np.float32)
  state = g1_teleop_policy.G1State(0.0, np.array([1.0, 0.0, 0.0, 0.0], np.float32), np.zeros(3, np.float32), q, dq)

  idle_tgt = policy.step(state, PicoControl(PicoMode.PLANNER), 0.0)
  window = np.zeros((10, 76), dtype=np.float32)
  window[:, 72] = 1.0
  pose_tgt = policy.step(state, PicoControl(PicoMode.POSE, window, pose_revision=0), 0.30)
  assert np.isfinite(idle_tgt.q).all() and np.isfinite(pose_tgt.q).all()
  assert all(e.calls >= 2 for e in created)  # warmup + live step

  policy.close()
  assert all(e.closed for e in created)
