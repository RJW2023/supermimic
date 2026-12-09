"""Unit tests for the BrainCo Revo2 trigger bridge and deploy_pico integration."""

from __future__ import annotations

import asyncio
import json
import socket
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from supermimic.scripts import deploy_pico
from supermimic.utils.g1_dds_bridge import G1_STOP, NUM_MOTORS
from supermimic.utils.g1_teleop_policy import G1State
from supermimic.utils.pico_input import PicoControl
from supermimic.utils.pico_protocol import (
  HAND_TRIGGER_HEADER_SIZE,
  HAND_TRIGGER_TOPIC,
  PicoMode,
  build_hand_trigger_message,
)
from supermimic.utils.revo2_trigger_bridge import (
  Revo2HandController,
  decode_trigger_message,
  parse_args,
  run_bridge,
  trigger_requests_close,
)


def _pack_sonic_v3_pose_with_triggers(left: float, right: float) -> bytes:
  fields = [
    {"name": "left_trigger", "dtype": "f32", "shape": [1]},
    {"name": "right_trigger", "dtype": "f32", "shape": [1]},
  ]
  header = (
    json.dumps({"v": 3, "endian": "le", "count": 1, "fields": fields})
    .encode("utf-8")
    .ljust(HAND_TRIGGER_HEADER_SIZE, b"\0")
  )
  return b"pose" + header + struct.pack("<ff", left, right)


def test_hand_trigger_message_matches_sonic_wire_layout():
  message = build_hand_trigger_message(left_trigger=0.8, right_trigger=0.2)
  assert message.startswith(HAND_TRIGGER_TOPIC)
  header_raw = message[
    len(HAND_TRIGGER_TOPIC) : len(HAND_TRIGGER_TOPIC) + HAND_TRIGGER_HEADER_SIZE
  ]
  header = json.loads(header_raw.split(b"\0", 1)[0].decode("utf-8"))
  assert header["v"] == 1
  assert header["endian"] == "le"
  assert [f["name"] for f in header["fields"]] == ["left_trigger", "right_trigger"]

  sample = decode_trigger_message(message)
  assert sample is not None
  assert sample.left == pytest.approx(0.8)
  assert sample.right == pytest.approx(0.2)


def test_decode_trigger_message_supports_pose_topic_and_clamps():
  pose_msg = _pack_sonic_v3_pose_with_triggers(-0.2, 1.4)
  sample = decode_trigger_message(pose_msg)
  assert sample is not None
  assert sample.left == pytest.approx(0.0)
  assert sample.right == pytest.approx(1.0)

  assert decode_trigger_message(b"other_topic" + b"\0" * 2000) is None
  assert decode_trigger_message(build_hand_trigger_message(float("nan"), 0.5)) is None


def test_trigger_hysteresis_matches_sonic():
  assert trigger_requests_close(0.60, False, 0.55, 0.45)
  assert trigger_requests_close(0.50, True, 0.55, 0.45)
  assert not trigger_requests_close(0.40, True, 0.55, 0.45)
  assert not trigger_requests_close(0.50, False, 0.55, 0.45)


class FakeClient:
  def __init__(self, name: str) -> None:
    self.name = name
    self.commands: list[tuple[int, list[int], list[int]]] = []
    self.unit_mode: tuple[int, object] | None = None

  async def get_device_info(self, device_id: int):
    return SimpleNamespace(description=f"{self.name}:0x{device_id:02x}")

  async def set_finger_unit_mode(self, device_id: int, mode) -> None:
    self.unit_mode = (device_id, mode)

  async def set_finger_positions_and_speeds(
    self, device_id: int, positions: list[int], speeds: list[int]
  ) -> None:
    self.commands.append((device_id, list(positions), list(speeds)))


class FakeBaudrate:
  @staticmethod
  def from_int(value: int) -> int:
    return value


class FakeSdk:
  Baudrate = FakeBaudrate
  FingerUnitMode = SimpleNamespace(Normalized="normalized")
  StarkProtocolType = SimpleNamespace(Modbus="modbus")

  def __init__(self) -> None:
    self.clients = [FakeClient("left"), FakeClient("right")]
    self.closed_clients: list[FakeClient] = []

  async def modbus_open(self, port: str, baudrate: int):
    del baudrate
    return self.clients[0] if "left" in port else self.clients[1]

  async def auto_detect_modbus_revo2(self, port: str, quick: bool):
    del quick
    device_id = 0x7E if "left" in port else 0x7F
    return "modbus", port, 460800, device_id

  def modbus_close(self, client: FakeClient) -> None:
    self.closed_clients.append(client)


def test_controller_moves_all_six_motors_only_on_change_and_opens_on_shutdown():
  async def scenario():
    sdk = FakeSdk()
    controller = Revo2HandController(
      sdk=sdk,
      left_port="left-port",
      right_port="right-port",
      left_id=0x7E,
      right_id=0x7F,
      baudrate=460800,
      speed=900,
      close_position=1000,
    )
    await controller.connect()
    await controller.set_closed(True, False)
    await controller.set_closed(True, False)  # unchanged -> no extra Modbus write
    await controller.set_closed(True, True)
    await controller.shutdown()
    return sdk

  sdk = asyncio.run(scenario())
  left, right = sdk.clients

  assert left.unit_mode == (0x7E, "normalized")
  assert right.unit_mode == (0x7F, "normalized")
  assert [pos for _, pos, _ in left.commands] == [[0] * 6, [1000] * 6, [0] * 6]
  assert [pos for _, pos, _ in right.commands] == [[0] * 6, [1000] * 6, [0] * 6]
  assert left.commands[1][2] == [900] * 6
  assert sdk.closed_clients == [left, right]


def test_controller_auto_detects_each_serial_port_independently():
  async def scenario():
    sdk = FakeSdk()
    controller = Revo2HandController(
      sdk=sdk,
      left_port="left-port",
      right_port="right-port",
      left_id=None,
      right_id=None,
      baudrate=460800,
      speed=1000,
      close_position=1000,
    )
    await controller.connect()
    ids = (controller.left_id, controller.right_id)
    await controller.shutdown()
    return ids

  assert asyncio.run(scenario()) == (0x7E, 0x7F)


def test_run_bridge_live_zmq_triggers_timeout_open_and_shutdown(tmp_path):
  zmq = pytest.importorskip("zmq")

  # Pick a free localhost TCP port for the PUB socket.
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]

  endpoint = f"tcp://127.0.0.1:{port}"
  ready_file = tmp_path / "ready"
  sdk = FakeSdk()

  async def scenario():
    pub_ctx = zmq.Context()
    pub = pub_ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(endpoint)
    stop_event = asyncio.Event()
    args = parse_args(
      [
        "--zmq-endpoint",
        endpoint,
        "--left-port",
        "left-port",
        "--right-port",
        "right-port",
        "--timeout",
        "0.12",
        "--ready-file",
        str(ready_file),
      ]
    )
    task = asyncio.create_task(run_bridge(args, sdk=sdk, stop_event=stop_event))
    try:
      for _ in range(50):
        if ready_file.exists():
          break
        await asyncio.sleep(0.02)
      assert ready_file.exists()

      # Wait briefly for SUB subscription join, then send left-closed trigger.
      for _ in range(5):
        pub.send(build_hand_trigger_message(0.9, 0.0))
        await asyncio.sleep(0.02)
      assert sdk.clients[0].commands[-1][1] == [1000] * 6
      assert sdk.clients[1].commands[-1][1] == [0] * 6

      # Stop sending -> timeout must re-open left hand automatically.
      await asyncio.sleep(0.25)
      assert sdk.clients[0].commands[-1][1] == [0] * 6
    finally:
      stop_event.set()
      await task
      pub.close(linger=0)
      pub_ctx.term()

  asyncio.run(scenario())


def test_run_bridge_connects_to_comma_separated_endpoints(tmp_path):
  zmq = pytest.importorskip("zmq")

  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]

  live_ep = f"tcp://127.0.0.1:{port}"
  unused_ep = f"tcp://127.0.0.1:{port + 1 if port < 65534 else port - 1}"
  ready_file = tmp_path / "ready"
  sdk = FakeSdk()

  async def scenario():
    pub_ctx = zmq.Context()
    pub = pub_ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.LINGER, 0)
    pub.bind(live_ep)
    stop_event = asyncio.Event()
    args = parse_args(
      [
        "--zmq-endpoint",
        f"{unused_ep},{live_ep}",
        "--left-port",
        "left-port",
        "--right-port",
        "right-port",
        "--timeout",
        "0.2",
        "--ready-file",
        str(ready_file),
      ]
    )
    task = asyncio.create_task(run_bridge(args, sdk=sdk, stop_event=stop_event))
    try:
      for _ in range(50):
        if ready_file.exists():
          break
        await asyncio.sleep(0.02)
      assert ready_file.exists()

      for _ in range(10):
        pub.send(build_hand_trigger_message(0.0, 0.9))
        await asyncio.sleep(0.02)
      assert sdk.clients[0].commands[-1][1] == [0] * 6
      assert sdk.clients[1].commands[-1][1] == [1000] * 6
    finally:
      stop_event.set()
      await task
      pub.close(linger=0)
      pub_ctx.term()

  asyncio.run(scenario())
  assert not ready_file.exists()
  assert sdk.closed_clients == sdk.clients


def test_deploy_pico_hand_type_revo2_validation():
  parser = deploy_pico._build_parser()
  base = [
    "--sonic-root",
    "/tmp/sonic",
    "--smpl-checkpoint",
    "/tmp/ckpt",
  ]

  # Valid real teleop with Revo2 disables Dex3 explicitly.
  cfg = parser.parse_args([*base, "--target", "real", "--interface", "eth0", "--hand-type", "revo2"])
  hand_type, dex3_flag = deploy_pico._resolve_hand_config(parser, cfg)
  assert hand_type == "revo2"
  assert dex3_flag is False

  # Rejects sim, --dex3, --motion-file, identical ports, and bad thresholds.
  for bad_args in (
    [*base, "--target", "sim", "--hand-type", "revo2"],
    [*base, "--target", "real", "--interface", "eth0", "--hand-type", "revo2", "--dex3"],
    [
      *base,
      "--target",
      "real",
      "--interface",
      "eth0",
      "--hand-type",
      "revo2",
      "--motion-file",
      "/tmp/ds",
      "--clip",
      "c0",
    ],
    [
      *base,
      "--target",
      "real",
      "--interface",
      "eth0",
      "--hand-type",
      "revo2",
      "--revo2-left-port",
      "/dev/ttyUSB0",
      "--revo2-right-port",
      "/dev/ttyUSB0",
    ],
    [
      *base,
      "--target",
      "real",
      "--interface",
      "eth0",
      "--hand-type",
      "revo2",
      "--revo2-open-threshold",
      "0.6",
      "--revo2-close-threshold",
      "0.5",
    ],
  ):
    cfg = parser.parse_args(bad_args)
    with pytest.raises(SystemExit):
      deploy_pico._resolve_hand_config(parser, cfg)


def test_run_loop_stops_g1_when_revo2_bridge_exits(monkeypatch):
  class _FakeReceiver:
    def poll(self, *, allow_buffered_pose: bool = False):
      del allow_buffered_pose
      return PicoControl(PicoMode.PLANNER)

  class _FakeG1:
    def __init__(self) -> None:
      self.sent: list[bytes] = []

    def state(self, now: float, timeout: float = 0.1):
      del timeout
      return G1State(
        now,
        quat=[1.0, 0.0, 0.0, 0.0],
        gyro=[0.0, 0.0, 0.0],
        q=[0.0] * NUM_MOTORS,
        dq=[0.0] * NUM_MOTORS,
      )

    def acquire(self) -> None:
      pass

    def send(self, packet: bytes) -> None:
      self.sent.append(packet)

  class _DeadRevo2:
    def __init__(self) -> None:
      self._calls = 0

    def poll(self) -> bool:
      self._calls += 1
      return self._calls < 2

    def exit_code(self) -> int:
      return 1

  monkeypatch.setattr(deploy_pico, "_read_enter", lambda timeout=0: False)
  monkeypatch.setattr(deploy_pico.time, "sleep", lambda _: None)

  g1 = _FakeG1()
  revo2 = _DeadRevo2()
  with pytest.raises(RuntimeError, match="Revo2 trigger bridge exited"):
    deploy_pico._run_loop(
      _FakeReceiver(),
      g1,
      Mock(),
      sim=None,
      revo2=revo2,
    )
  assert G1_STOP in g1.sent


def test_real_deploy_logger_records_smpl_input_revo2_triggers_and_decoder_action(
  tmp_path, monkeypatch
):
  zmq = pytest.importorskip("zmq")
  import csv
  from contextlib import closing
  from uuid import uuid4

  import numpy as np

  from supermimic.utils.g1_teleop_policy import G1Targets
  from supermimic.utils.pico_input import PicoReceiver
  from supermimic.utils.pico_protocol import PICO_TIMEOUT, PicoMessage
  from supermimic.utils.real_deploy_logger import (
    TOKEN_DIM,
    RealDeployLogger,
    StepDiagnostics,
  )
  from tests.test_sonic_pose import _pose_packet

  # 1) Verify PicoReceiver(subscribe_triggers=True) receives SMPL + hand_trigger over ZMQ.
  with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
  endpoint = f"tcp://127.0.0.1:{port}"
  session = uuid4().bytes
  pub_ctx = zmq.Context()
  pub = pub_ctx.socket(zmq.PUB)
  pub.setsockopt(zmq.LINGER, 0)
  pub.bind(endpoint)
  try:
    with closing(PicoReceiver(endpoint, subscribe_triggers=True)) as receiver:
      ctrl_pose = None
      for _ in range(50):
        pub.send(PicoMessage(session, 0, PicoMode.OFF).pack())
        receiver.poll()
        pub.send(
          PicoMessage(session, 1, PicoMode.POSE, _pose_packet(10, 10)).pack()
        )
        pub.send(build_hand_trigger_message(0.85, 0.10))
        ctrl = receiver.poll()
        if ctrl.mode == PicoMode.POSE and ctrl.triggers is not None:
          ctrl_pose = ctrl
          break
        asyncio.run(asyncio.sleep(0.01))
      assert ctrl_pose is not None
      assert ctrl_pose.pose_frame == 19
      assert ctrl_pose.pose_held is False
      assert ctrl_pose.pose_age_ms is not None and ctrl_pose.pose_age_ms >= 0.0
      assert ctrl_pose.triggers[0] == pytest.approx(0.85)
      assert ctrl_pose.triggers[1] == pytest.approx(0.10)
      assert ctrl_pose.trigger_age_ms is not None and ctrl_pose.trigger_age_ms >= 0.0

      # Verify held pose flag after PICO_TIMEOUT gap via _update.
      held = receiver._update(None, 1e9 + PICO_TIMEOUT * 2)
      assert held.mode == PicoMode.POSE and held.pose_held is True
  finally:
    pub.close(linger=0)
    pub_ctx.term()

  # 2) Verify _run_loop + RealDeployLogger writes smpl_input.csv, revo2_trigger.csv,
  #    action.csv, diagnostics.csv, and trajectory.npz cleanly.
  pose_win = np.zeros((10, 76), dtype=np.float32)
  pose_win[:, 3] = np.arange(10, 20, dtype=np.float32)
  pose_win[:, 72] = 1.0
  smpl_ref = pose_win[0].copy()
  smpl_ref[3] = 99.0
  decoder_action = np.linspace(-0.5, 0.5, NUM_MOTORS, dtype=np.float32)

  controls = iter(
    [
      PicoControl(PicoMode.OFF),  # Enter confirmation tick
      *(PicoControl(PicoMode.OFF) for _ in range(150)),  # 3s InitControl ramp
      PicoControl(PicoMode.PLANNER, triggers=(0.8, 0.1), trigger_age_ms=10.0),
      PicoControl(
        PicoMode.POSE,
        pose_win,
        pose_revision=2,
        pose_frame=19,
        pose_held=False,
        pose_age_ms=12.5,
        triggers=(0.50, 0.90),  # left stays closed (hysteresis > 0.45), right closes
        trigger_age_ms=15.0,
      ),
      PicoControl(
        PicoMode.POSE,
        pose_win,
        pose_revision=2,
        pose_frame=19,
        pose_held=True,
        pose_age_ms=320.0,
        triggers=(0.50, 0.90),
        trigger_age_ms=300.0,  # > 250ms timeout -> both auto-open
      ),
      PicoControl(PicoMode.OFF, stop_requested=True),
    ]
  )

  class _SeqReceiver:
    def poll(self, *, allow_buffered_pose: bool = False):
      del allow_buffered_pose
      return next(controls)

  class _FakeG1:
    def __init__(self) -> None:
      self.sent: list[bytes] = []

    def state(self, now: float, timeout: float = 0.1):
      del timeout
      return G1State(
        now,
        quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        gyro=np.zeros(3, dtype=np.float32),
        q=np.zeros(NUM_MOTORS, dtype=np.float32),
        dq=np.zeros(NUM_MOTORS, dtype=np.float32),
      )

    def acquire(self) -> None:
      pass

    def send(self, packet: bytes) -> None:
      self.sent.append(packet)

  class _FakePolicy:
    smpl_reference = None
    last_step_info = None

    def seed_command(self, q, kp, kd) -> None:
      del q, kp, kd

    def reset(self) -> None:
      pass

    def step(self, state, control, now):
      del state, now
      self.smpl_reference = smpl_ref if control.mode == PicoMode.POSE else None
      raw = decoder_action if control.mode == PicoMode.POSE else np.zeros(NUM_MOTORS, np.float32)
      self.last_step_info = StepDiagnostics(
        raw_action=raw,
        token_state=np.zeros(TOKEN_DIM, dtype=np.float32),
        ori6=np.zeros(6, dtype=np.float32),
        init_heading=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        blend=1.0,
        effort_scale_min=1.0,
      )
      return G1Targets(
        q=np.zeros(NUM_MOTORS, dtype=np.float32),
        kp=np.full(NUM_MOTORS, 50.0, dtype=np.float32),
        kd=np.full(NUM_MOTORS, 2.0, dtype=np.float32),
      )

  enter_calls = 0

  def fake_read_enter(timeout=0):
    del timeout
    nonlocal enter_calls
    enter_calls += 1
    return enter_calls == 1

  monkeypatch.setattr(deploy_pico, "_read_enter", fake_read_enter)
  monkeypatch.setattr(deploy_pico.time, "sleep", lambda _: None)

  log_dir = tmp_path / "real_log"
  logger = RealDeployLogger(log_dir, metadata={"hand_type": "revo2"})
  deploy_pico._run_loop(
    _SeqReceiver(),
    _FakeG1(),
    _FakePolicy(),
    sim=None,
    diag_logger=logger,
    revo2_trigger_cfg=(0.55, 0.45, 0.25),
  )

  # Check all new CSV files & NPZ keys exist and match expectations.
  assert (log_dir / "smpl_input.csv").is_file()
  assert (log_dir / "revo2_trigger.csv").is_file()
  assert (log_dir / "action.csv").is_file()

  data = np.load(log_dir / "trajectory.npz", allow_pickle=False)
  assert data["smpl_window"].shape == (len(data["time_ms"]), 10, 76)
  assert data["smpl_window"].dtype == np.float16
  # Last 3 frames are: PLANNER (L=0.8->closed), POSE fresh (L=0.5->held closed, R=0.9->closed), POSE held+timeout (both open)
  idx_planner, idx_pose_fresh, idx_pose_held = -3, -2, -1
  assert not data["smpl_valid"][idx_planner]
  assert data["smpl_valid"][idx_pose_fresh] and data["smpl_valid"][idx_pose_held]
  assert data["pose_frame"][idx_pose_fresh] == 19
  assert data["pose_held"][idx_pose_fresh] == False  # noqa: E712
  assert data["pose_held"][idx_pose_held] == True  # noqa: E712
  assert data["pose_age_ms"][idx_pose_fresh] == pytest.approx(12.5)
  assert data["smpl_input"][idx_pose_fresh, 3] == pytest.approx(19.0)
  assert data["smpl_reference"][idx_pose_fresh, 3] == pytest.approx(99.0)
  np.testing.assert_allclose(data["smpl_window"][idx_pose_fresh, :, 3], np.arange(10, 20), atol=1e-2)
  # Decoder raw output action is recorded accurately in POSE.
  np.testing.assert_allclose(data["action"][idx_pose_fresh], decoder_action, atol=1e-6)
  # Revo2 triggers + hysteresis + timeout auto-open.
  assert data["trigger_valid"][idx_planner] and data["left_closed"][idx_planner] and not data["right_closed"][idx_planner]
  assert data["trigger_valid"][idx_pose_fresh] and data["left_closed"][idx_pose_fresh] and data["right_closed"][idx_pose_fresh]
  assert not data["trigger_valid"][idx_pose_held] and not data["left_closed"][idx_pose_held] and not data["right_closed"][idx_pose_held]

  with (log_dir / "revo2_trigger.csv").open() as f:
    rows = list(csv.DictReader(f))
  assert rows[idx_pose_fresh]["left_closed"] == "1" and rows[idx_pose_fresh]["right_closed"] == "1"
  assert rows[idx_pose_held]["trigger_valid"] == "0" and rows[idx_pose_held]["left_closed"] == "0"
  with (log_dir / "smpl_input.csv").open() as f:
    srows = list(csv.DictReader(f))
  assert srows[idx_pose_fresh]["pose_frame"] == "19" and srows[idx_pose_fresh]["pose_held"] == "0"
  assert srows[idx_pose_held]["pose_held"] == "1"

