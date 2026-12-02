"""Record real-G1 deployment state, policy internals, and motor commands.

Stores samples in memory during the 50 Hz control loop (zero disk I/O on the
real-time path) and flushes on exit — including ``Ctrl+C`` or safety faults —
into both:

1. SONIC ``StateLogger``-compatible split CSV files (``base_quat.csv``,
   ``base_ang_vel.csv``, ``q.csv``, ``dq.csv``, ``action.csv``,
   ``token_state.csv``, ``motion_name.csv``, ``metadata.json``) for direct
   1-to-1 comparison against ``gear_sonic_deploy`` logs.
2. Command & diagnostic tables (``cmd_q.csv``, ``cmd_kp.csv``, ``cmd_kd.csv``,
   ``diagnostics.csv``) plus a single binary ``trajectory.npz`` bundle.
"""

from __future__ import annotations

import csv
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_JOINTS, NUM_MOTORS
from supermimic.utils.sonic_idle_policy import SONIC_DEFAULT_Q, SONIC_KD, SONIC_KP

TOKEN_DIM = 64


@dataclass(frozen=True)
class StepDiagnostics:
  raw_action: np.ndarray
  token_state: np.ndarray
  ori6: np.ndarray
  init_heading: np.ndarray
  gravity: np.ndarray
  blend: float
  effort_scale_min: float


def default_real_log_dir(prefix: str = "real_deploy") -> Path:
  repo_root = Path(__file__).resolve().parents[3]
  stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
  return repo_root / "logs" / prefix / stamp


def _vec(value: Any, size: int, default: float = 0.0) -> np.ndarray:
  if value is None:
    return np.full(size, default, dtype=np.float32)
  arr = np.asarray(value, dtype=np.float32).reshape(-1)
  if arr.size == size:
    return arr.copy()
  out = np.full(size, default, dtype=np.float32)
  n = min(size, arr.size)
  out[:n] = arr[:n]
  return out


def _write_sonic_csv(
  path: Path,
  value_headers: list[str],
  times_ms: np.ndarray,
  wall_ms: np.ndarray,
  mono_ms: np.ndarray,
  values: np.ndarray,
) -> None:
  with path.open("w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(
      [
        "index",
        "time_ms",
        "time_realtime_ms",
        "time_monotonic_ms",
        "ros_timestamp",
        *value_headers,
      ]
    )
    for idx in range(len(times_ms)):
      row_vals = [f"{float(v):.9f}" for v in values[idx]]
      writer.writerow(
        [
          idx,
          f"{float(times_ms[idx]):.3f}",
          f"{float(wall_ms[idx]):.3f}",
          f"{float(mono_ms[idx]):.3f}",
          "0.000000000",
          *row_vals,
        ]
      )


class RealDeployLogger:
  """In-memory 50 Hz trajectory buffer with crash-safe flush on ``close()``."""

  def __init__(
    self,
    log_dir: Path,
    *,
    metadata: dict[str, Any] | None = None,
  ) -> None:
    self.log_dir = log_dir.expanduser()
    self._metadata: dict[str, Any] = {
      "logging": {
        "dt": CONTROL_DT,
        "num_joints": NUM_MOTORS,
        "num_actions": NUM_MOTORS,
      },
      "joint_names": list(G1_JOINTS),
      "sonic_default_q": list(SONIC_DEFAULT_Q),
      "sonic_kp": list(SONIC_KP),
      "sonic_kd": list(SONIC_KD),
    }
    if metadata:
      self._metadata.update(metadata)
    self._events: list[dict[str, Any]] = []
    self._closed = False
    self._t0_mono: float | None = None

    self._mono_s: list[float] = []
    self._wall_ms: list[float] = []
    self._phases: list[str] = []
    self._modes: list[str] = []
    self._robot_tick_ms: list[int] = []
    self._state_age_ms: list[float] = []
    self._step_ms: list[float] = []
    self._upright: list[float] = []
    self._blend: list[float] = []
    self._effort_scale_min: list[float] = []
    self._base_quat: list[np.ndarray] = []
    self._base_ang_vel: list[np.ndarray] = []
    self._gravity: list[np.ndarray] = []
    self._q: list[np.ndarray] = []
    self._dq: list[np.ndarray] = []
    self._cmd_q: list[np.ndarray] = []
    self._cmd_kp: list[np.ndarray] = []
    self._cmd_kd: list[np.ndarray] = []
    self._action: list[np.ndarray] = []
    self._token_state: list[np.ndarray] = []
    self._ori6: list[np.ndarray] = []
    self._init_heading: list[np.ndarray] = []

  def record_event(self, name: str, detail: str = "") -> None:
    now_mono = time.monotonic()
    t_ms = 0.0 if self._t0_mono is None else (now_mono - self._t0_mono) * 1000.0
    self._events.append(
      {
        "index": len(self._mono_s),
        "time_ms": round(t_ms, 3),
        "wall_ms": round(time.time() * 1000.0, 3),
        "name": name,
        "detail": detail,
      }
    )

  def record(
    self,
    *,
    tick: float,
    state: Any,
    phase: str,
    mode: str,
    cmd_q: Any,
    cmd_kp: Any,
    cmd_kd: Any,
    step_ms: float = 0.0,
    info: StepDiagnostics | None = None,
  ) -> None:
    if self._t0_mono is None:
      self._t0_mono = tick
    stamp = getattr(state, "stamp", tick)
    state_age_ms = float(tick - stamp) * 1000.0 if stamp is not None else 0.0
    self._mono_s.append(float(tick))
    self._wall_ms.append(time.time() * 1000.0)
    self._phases.append(phase)
    self._modes.append(mode)
    self._robot_tick_ms.append(int(getattr(state, "robot_tick_ms", -1)))
    self._state_age_ms.append(state_age_ms)
    self._step_ms.append(float(step_ms))
    self._upright.append(float(getattr(state, "upright", 1.0)))

    self._base_quat.append(_vec(getattr(state, "quat", None), 4))
    self._base_ang_vel.append(_vec(getattr(state, "gyro", None), 3))
    self._q.append(_vec(getattr(state, "q", None), NUM_MOTORS))
    self._dq.append(_vec(getattr(state, "dq", None), NUM_MOTORS))
    self._cmd_q.append(_vec(cmd_q, NUM_MOTORS))
    self._cmd_kp.append(_vec(cmd_kp, NUM_MOTORS))
    self._cmd_kd.append(_vec(cmd_kd, NUM_MOTORS))

    if info is not None:
      self._action.append(_vec(info.raw_action, NUM_MOTORS))
      self._token_state.append(_vec(info.token_state, TOKEN_DIM))
      self._ori6.append(_vec(info.ori6, 6))
      self._init_heading.append(_vec(info.init_heading, 4))
      self._gravity.append(_vec(info.gravity, 3))
      self._blend.append(float(info.blend))
      self._effort_scale_min.append(float(info.effort_scale_min))
    else:
      self._action.append(np.zeros(NUM_MOTORS, dtype=np.float32))
      self._token_state.append(np.zeros(TOKEN_DIM, dtype=np.float32))
      self._ori6.append(np.zeros(6, dtype=np.float32))
      self._init_heading.append(np.zeros(4, dtype=np.float32))
      self._gravity.append(np.zeros(3, dtype=np.float32))
      self._blend.append(1.0)
      self._effort_scale_min.append(1.0)

  @property
  def frame_count(self) -> int:
    return len(self._mono_s)

  def close(self, *, exit_reason: str = "normal") -> Path | None:
    if self._closed:
      return self.log_dir if self._mono_s else None
    self._closed = True
    self.record_event("exit", exit_reason)
    if not self._mono_s:
      return None

    self.log_dir.mkdir(parents=True, exist_ok=True)
    n = len(self._mono_s)
    mono_s = np.asarray(self._mono_s, dtype=np.float64)
    times_ms = (mono_s - mono_s[0]) * 1000.0
    mono_ms = mono_s * 1000.0
    wall_ms = np.asarray(self._wall_ms, dtype=np.float64)
    robot_tick_ms = np.asarray(self._robot_tick_ms, dtype=np.int64)
    state_age_ms = np.asarray(self._state_age_ms, dtype=np.float32)
    step_ms = np.asarray(self._step_ms, dtype=np.float32)
    upright = np.asarray(self._upright, dtype=np.float32)
    blend = np.asarray(self._blend, dtype=np.float32)
    effort_scale_min = np.asarray(self._effort_scale_min, dtype=np.float32)

    base_quat = np.stack(self._base_quat)
    base_ang_vel = np.stack(self._base_ang_vel)
    gravity = np.stack(self._gravity)
    q = np.stack(self._q)
    dq = np.stack(self._dq)
    cmd_q = np.stack(self._cmd_q)
    cmd_kp = np.stack(self._cmd_kp)
    cmd_kd = np.stack(self._cmd_kd)
    action = np.stack(self._action)
    token_state = np.stack(self._token_state)
    ori6 = np.stack(self._ori6)
    init_heading = np.stack(self._init_heading)
    max_abs_q_err = np.max(np.abs(cmd_q - q), axis=1)

    phase_counts = dict(Counter(self._phases))
    meta = {
      **self._metadata,
      "frame_count": n,
      "duration_s": round(float(times_ms[-1]) / 1000.0, 3),
      "phase_counts": phase_counts,
      "exit_reason": exit_reason,
      "events": self._events,
    }
    (self.log_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # SONIC-compatible split CSVs.
    _write_sonic_csv(
      self.log_dir / "base_quat.csv",
      ["base_qw", "base_qx", "base_qy", "base_qz"],
      times_ms,
      wall_ms,
      mono_ms,
      base_quat,
    )
    _write_sonic_csv(
      self.log_dir / "base_ang_vel.csv",
      ["base_wx", "base_wy", "base_wz"],
      times_ms,
      wall_ms,
      mono_ms,
      base_ang_vel,
    )
    _write_sonic_csv(
      self.log_dir / "q.csv",
      [f"q_{i}" for i in range(NUM_MOTORS)],
      times_ms,
      wall_ms,
      mono_ms,
      q,
    )
    _write_sonic_csv(
      self.log_dir / "dq.csv",
      [f"dq_{i}" for i in range(NUM_MOTORS)],
      times_ms,
      wall_ms,
      mono_ms,
      dq,
    )
    _write_sonic_csv(
      self.log_dir / "action.csv",
      [f"act_{i}" for i in range(NUM_MOTORS)],
      times_ms,
      wall_ms,
      mono_ms,
      action,
    )
    _write_sonic_csv(
      self.log_dir / "token_state.csv",
      [f"token_{i}" for i in range(TOKEN_DIM)],
      times_ms,
      wall_ms,
      mono_ms,
      token_state,
    )
    with (self.log_dir / "motion_name.csv").open("w", newline="") as handle:
      writer = csv.writer(handle)
      writer.writerow(
        [
          "index",
          "time_ms",
          "time_realtime_ms",
          "time_monotonic_ms",
          "ros_timestamp",
          "motion_name",
        ]
      )
      for idx in range(n):
        writer.writerow(
          [
            idx,
            f"{float(times_ms[idx]):.3f}",
            f"{float(wall_ms[idx]):.3f}",
            f"{float(mono_ms[idx]):.3f}",
            "0.000000000",
            self._phases[idx],
          ]
        )

    # Motor command & internal diagnostics CSVs.
    _write_sonic_csv(
      self.log_dir / "cmd_q.csv",
      [f"cmd_q_{i}" for i in range(NUM_MOTORS)],
      times_ms,
      wall_ms,
      mono_ms,
      cmd_q,
    )
    _write_sonic_csv(
      self.log_dir / "cmd_kp.csv",
      [f"cmd_kp_{i}" for i in range(NUM_MOTORS)],
      times_ms,
      wall_ms,
      mono_ms,
      cmd_kp,
    )
    _write_sonic_csv(
      self.log_dir / "cmd_kd.csv",
      [f"cmd_kd_{i}" for i in range(NUM_MOTORS)],
      times_ms,
      wall_ms,
      mono_ms,
      cmd_kd,
    )
    with (self.log_dir / "diagnostics.csv").open("w", newline="") as handle:
      writer = csv.writer(handle)
      writer.writerow(
        [
          "index",
          "time_ms",
          "phase",
          "mode",
          "robot_tick_ms",
          "state_age_ms",
          "step_ms",
          "upright",
          "grav_x",
          "grav_y",
          "grav_z",
          *(f"ori6_{i}" for i in range(6)),
          "init_h_w",
          "init_h_x",
          "init_h_y",
          "init_h_z",
          "blend",
          "effort_scale_min",
          "max_abs_q_err",
        ]
      )
      for idx in range(n):
        writer.writerow(
          [
            idx,
            f"{float(times_ms[idx]):.3f}",
            self._phases[idx],
            self._modes[idx],
            int(robot_tick_ms[idx]),
            f"{float(state_age_ms[idx]):.3f}",
            f"{float(step_ms[idx]):.3f}",
            f"{float(upright[idx]):.6f}",
            *(f"{float(v):.6f}" for v in gravity[idx]),
            *(f"{float(v):.6f}" for v in ori6[idx]),
            *(f"{float(v):.6f}" for v in init_heading[idx]),
            f"{float(blend[idx]):.4f}",
            f"{float(effort_scale_min[idx]):.4f}",
            f"{float(max_abs_q_err[idx]):.6f}",
          ]
        )

    np.savez_compressed(
      self.log_dir / "trajectory.npz",
      time_ms=times_ms,
      wall_ms=wall_ms,
      mono_ms=mono_ms,
      phase=np.asarray(self._phases),
      mode=np.asarray(self._modes),
      robot_tick_ms=robot_tick_ms,
      state_age_ms=state_age_ms,
      step_ms=step_ms,
      upright=upright,
      base_quat=base_quat,
      base_ang_vel=base_ang_vel,
      gravity=gravity,
      q=q,
      dq=dq,
      cmd_q=cmd_q,
      cmd_kp=cmd_kp,
      cmd_kd=cmd_kd,
      action=action,
      token_state=token_state,
      ori6=ori6,
      init_heading=init_heading,
      blend=blend,
      effort_scale_min=effort_scale_min,
    )
    summary = ", ".join(f"{k}={v}" for k, v in phase_counts.items())
    print(
      f"[Real Log] Saved {n} frames ({summary}; exit={exit_reason}) to {self.log_dir}",
      flush=True,
    )
    return self.log_dir
