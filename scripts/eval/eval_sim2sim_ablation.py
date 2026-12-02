"""Run the team SONIC replay ablations on the vendor MuJoCo scene without DDS."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml

from supermimic.utils.g1_dds_bridge import CONTROL_DT, G1_JOINTS, G1_TARGET
from supermimic.utils.g1_teleop_policy import G1State, G1Targets, G1TeleopPolicy
from supermimic.utils.pico_input import PicoControl
from supermimic.utils.pico_protocol import PicoMode
from supermimic.utils.smpl_replay import (
  MotionReplayClip,
  SmplReplayClip,
  _resolve_clip_bounds,
)
from supermimic.utils.sonic_pose_sim import (
  GroundContact,
  PoseEffortLimits,
  PoseInertials,
  PoseSupport,
  _ReplayPhysics,
)

DANCE = "dancing_routine_1_003__A082_M"
CLIPS = {
  "smoke": (
    DANCE,
    "body_check_001__A361",
    "hurry_idle_hurry_turn_270_001__A169_M",
    "neutral_walk_180_R_001__A082_M",
    "reach_jump_R_003__A362",
  ),
  "lafan": (
    "walk4_subject1",
    "walk3_subject5",
    "dance1_subject1",
    "run1_subject5",
    "fallAndGetUp3_subject1",
  ),
}
SCENE_CONFIG = Path(
  "gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml"
)
BALANCE = Path(
  "decoupled_wbc/sim2mujoco/resources/robots/g1/policy/GR00T-WholeBodyControl-Balance.onnx"
)


@dataclass(frozen=True)
class Condition:
  inertia_and_ankle: bool = True
  handoff_s: float = 0.25
  noise: float = 0.0
  align_hip_pitch: bool = True


CONDITIONS = {
  "full-aligned": Condition(),
  "without-inertia-ankle": Condition(inertia_and_ankle=False),
  "without-handoff": Condition(handoff_s=0.0),
  "action-noise-005": Condition(noise=0.05),
  "without-hip-pitch-pd-alignment": Condition(align_hip_pitch=False),
}


class HeadlessSonic:
  """Same replay PD, effort limits, substeps and fall gate as sonic_pose_sim."""

  def __init__(self, sonic: Path, policy: G1TeleopPolicy):
    config = yaml.safe_load((sonic / SCENE_CONFIG).read_text(encoding="utf-8"))
    self.scene = sonic / config["ROBOT_SCENE"]
    model = self.model = mujoco.MjModel.from_xml_path(str(self.scene))
    self.data = mujoco.MjData(model)
    model.opt.timestep = config["SIMULATE_DT"]
    if config["FREE_BASE"] or model.joint(0).name != "floating_base_joint":
      raise ValueError("Expected the SONIC floating-base scene without root actuators")
    joints = self.joints = np.array([model.joint(name).id for name in G1_JOINTS])
    if model.nu != len(config["motor_effort_limit_list"]) or not np.array_equal(
      model.actuator_trnid[joints - 1, 0],
      joints,
    ):
      raise ValueError("SONIC joint/actuator order changed")
    self.qpos = model.jnt_qposadr[joints]
    self.qvel = model.jnt_dofadr[joints]
    self.torque_limit = np.asarray(config["motor_effort_limit_list"], dtype=np.float64)
    self.inertials = PoseInertials(model, policy.pose_sim_inertials)
    self.effort = PoseEffortLimits(
      model, joints, self.torque_limit, policy.pose_sim_effort_limits
    )
    ankle = policy.pose_sim_ankle_inertia
    self.ankle_indices = [G1_JOINTS.index(name) for name in ankle]
    self.ankle_ratio = model.dof_M0[self.qvel[self.ankle_indices]] / list(
      ankle.values()
    )
    self.pose_ankle = False
    self.last_substeps = 0

  def reset(self):
    self.inertials.update(self.data, False)
    self.effort.update(False)
    self.pose_ankle = False
    self.last_substeps = 0
    mujoco.mj_resetData(self.model, self.data)
    mujoco.mj_forward(self.model, self.data)
    self.physics = _ReplayPhysics(self.model, self.data, self.joints)
    self.contacts = GroundContact(self.model)
    self.support = self.contacts.update(self.data, suspended=False)

  def state(self):
    current = self.data
    values = (
      *current.qpos[3:7],
      *current.qvel[3:6],
      *current.qpos[self.qpos],
      *current.qvel[self.qvel],
    )
    state = G1State.from_values((current.time, *values))
    if state is None:
      raise RuntimeError("Invalid SONIC observations during headless replay")
    return state

  def step(self, targets: G1Targets):
    self.physics.accept_target(G1_TARGET.pack(*targets.q, *targets.kp, *targets.kd))
    self.last_substeps = 0
    while self.physics.steps_left:
      torques = self.physics.body_torques()
      if self.pose_ankle:
        torques[self.ankle_indices] *= self.ankle_ratio
      self.data.ctrl[self.joints - 1] = np.clip(
        torques,
        -self.torque_limit[self.joints - 1],
        self.torque_limit[self.joints - 1],
      )
      # Dataset replay disables the elastic band and leaves Dex3 commands unset.
      mujoco.mj_step(self.model, self.data)
      self.physics.steps_left -= 1
      self.last_substeps += 1
      if self.data.qpos[2] < 0.20:
        mujoco.mj_resetData(self.model, self.data)
        self.physics.steps_left = 0
        return False
      self.support = self.contacts.update(self.data, suspended=False)
    if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
      raise RuntimeError("Non-finite native SONIC state")
    return True

  def begin_pose(self, condition):
    if self.support != PoseSupport.GROUNDED:
      raise RuntimeError("Dataset replay requires a grounded start")
    self.effort.update(True)
    self.inertials.update(self.data, condition.inertia_and_ankle)
    self.pose_ankle = condition.inertia_and_ankle


def planner_stance(sim, policy):
  """Match deploy_pico dataset replay: release band and hold grounded for 5 s."""
  sim.reset()
  policy.reset()
  control = PicoControl(PicoMode.PLANNER)
  grounded_since = None
  start = sim.data.time
  while sim.data.time - start < 12.0:
    if sim.support == PoseSupport.GROUNDED:
      if grounded_since is None:
        grounded_since = sim.data.time
      if sim.data.time - grounded_since + CONTROL_DT / 2 >= 5.0:
        return hashlib.sha256(
          sim.data.qpos.tobytes() + sim.data.qvel.tobytes()
        ).hexdigest()
    else:
      grounded_since = None
    if not sim.step(policy.step(sim.state(), control, sim.data.time)):
      raise RuntimeError("SONIC Balance fell before replay handoff")
  raise RuntimeError("SONIC Balance did not hold a grounded stance for five seconds")


def yaw(q):
  w, x, y, z = q
  return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def tracked_trial(sim, policy, condition, dataset, directory, clip_id, limit):
  reference = SmplReplayClip.load(directory, clip_id)
  motion = MotionReplayClip.load(directory, clip_id)
  start, stop, _ = _resolve_clip_bounds(directory, clip_id)
  root = np.asarray(
    np.load(directory / "root_pos_w.npy", mmap_mode="r", allow_pickle=False)[start:stop]
  )
  total = len(reference.frames)
  if len(motion.frames) != total or root.shape != (total, 3):
    raise ValueError(f"Paired data lengths differ in {clip_id}")
  n = min(total, limit) if limit else total
  start_hash = planner_stance(sim, policy)
  stance_s = sim.data.time
  alignment = yaw(sim.data.qpos[3:7]) - yaw(motion.frames[0, -4:])
  c, s = math.cos(alignment), math.sin(alignment)
  xy_rotate = np.array(((c, -s), (s, c)))
  path = (root[:, :2] - root[0, :2]) @ xy_rotate.T + sim.data.qpos[:2]
  sim.begin_pose(condition)
  samples, joints = [], []
  survived = 0
  for i in range(n):
    state = sim.state()
    position = sim.data.qpos[:3].copy()
    q_ref = motion.frames[i, : len(G1_JOINTS)]
    dq_ref = motion.frames[i, len(G1_JOINTS) : 2 * len(G1_JOINTS)]
    joint_error = state.q - q_ref
    velocity_error = state.dq - dq_ref
    heading_error = yaw(state.quat) - yaw(motion.frames[i, -4:]) - alignment
    targets = policy.step(
      state,
      PicoControl(PicoMode.POSE, reference.window(i), pose_revision=0),
      sim.data.time,
    )
    continued = sim.step(targets)
    samples.append(
      {
        "frame": i,
        "time_s": i * CONTROL_DT,
        "post_step_survived": int(continued),
        "physics_substeps": sim.last_substeps,
        "pelvis_height_m": float(position[2]),
        "root_xy_err_m": float(np.linalg.norm(position[:2] - path[i])),
        "root_yaw_abs_err_rad": abs(
          math.atan2(math.sin(heading_error), math.cos(heading_error))
        ),
        "joint_pos_rmse_rad": float(np.sqrt(np.mean(joint_error**2))),
        "joint_vel_rmse_rads": float(np.sqrt(np.mean(velocity_error**2))),
      }
    )
    if clip_id == DANCE and condition == CONDITIONS["full-aligned"]:
      joints.append(
        {
          "frame": i,
          "time_s": i * CONTROL_DT,
          "post_step_survived": int(continued),
          **{f"q_ref_{k}": float(v) for k, v in zip(G1_JOINTS, q_ref, strict=True)},
          **{f"q_sim_{k}": float(v) for k, v in zip(G1_JOINTS, state.q, strict=True)},
        }
      )
    if not continued:
      break
    survived += 1
  status = (
    "native_fall" if survived < n else ("complete" if n == total else "step_limit")
  )
  summary = dict(
    dataset=dataset,
    clip=clip_id,
    completion=int(status == "complete"),
    status=status,
    reference_frames=total,
    attempted_frames=len(samples),
    survived_frames=survived,
    playback_ratio=survived / total,
    stance_time_s=stance_s,
    stance_sha256=start_hash,
  )
  for key in (
    "root_xy_err_m",
    "root_yaw_abs_err_rad",
    "joint_pos_rmse_rad",
    "joint_vel_rmse_rads",
  ):
    summary[key] = math.sqrt(sum(row[key] ** 2 for row in samples) / len(samples))
  summary["min_pelvis_height_m"] = min(row["pelvis_height_m"] for row in samples)
  summary["fall_time_s"] = (
    survived * CONTROL_DT + samples[-1]["physics_substeps"] * sim.model.opt.timestep
    if status == "native_fall"
    else None
  )
  return {
    "summary": summary,
    "samples": samples if clip_id == DANCE else [],
    "joints": joints,
  }


def write_csv(path, rows):
  if rows:
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
      writer.writeheader()
      writer.writerows(rows)
    temp.replace(path)


def digest(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--sonic-root", type=Path, required=True)
  parser.add_argument("--sonic-revision", required=True)
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--smoke", type=Path, required=True)
  parser.add_argument("--lafan", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--smpl-ori-mode", choices=("yaw", "3d"), required=True)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--condition", choices=tuple(CONDITIONS), action="append")
  parser.add_argument(
    "--clip", choices=tuple(c for v in CLIPS.values() for c in v), action="append"
  )
  parser.add_argument("--step-limit", type=int)
  args = parser.parse_args()
  if args.step_limit is not None and args.step_limit < 1:
    parser.error("--step-limit must be positive")
  args.out.mkdir(parents=True, exist_ok=True)
  checkpoint = {
    name: digest(args.checkpoint / name) for name in ("actor.pt", "world_model.pt")
  }
  config = yaml.safe_load((args.sonic_root / SCENE_CONFIG).read_text(encoding="utf-8"))
  paths = {"smoke": args.smoke, "lafan": args.lafan}
  run = dict(
    seed=args.seed,
    checkpoint=checkpoint,
    sonic_revision=args.sonic_revision,
    balance_sha256=digest(args.sonic_root / BALANCE),
    scene_sha256=digest(args.sonic_root / config["ROBOT_SCENE"]),
    scene_config_sha256=digest(args.sonic_root / SCENE_CONFIG),
    mujoco_version=mujoco.__version__,
    smpl_ori_mode=args.smpl_ori_mode,
    pose_dt=CONTROL_DT,
    physics_dt=config["SIMULATE_DT"],
    sample_protocol="Unassisted Planner Idle, 5 s continuous grounded hold, then Pose replay",
    conditions={k: asdict(v) for k, v in CONDITIONS.items()},
    clip_plan=CLIPS,
    step_limit=args.step_limit,
    dataset_manifests={
      tag: {
        name: digest(path / name)
        for name in (
          "motion_names.json",
          "motion_ends.npy",
          "smpl_frames.npy",
          "joint_pos.npy",
          "joint_vel.npy",
          "root_pos_w.npy",
          "root_quat_w.npy",
        )
      }
      for tag, path in paths.items()
    },
  )
  run = json.loads(json.dumps(run))
  plan_path = args.out / "run.json"
  if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != run:
    raise ValueError("Existing output uses different inputs or run settings")
  plan_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
  torch.set_num_threads(1)
  summary, times, full_dance = [], [], []
  for name in args.condition or CONDITIONS:
    condition = CONDITIONS[name]
    torch.manual_seed(args.seed)
    policy = G1TeleopPolicy(
      args.sonic_root,
      args.checkpoint,
      "cpu",
      simulation=True,
      action_noise=condition.noise,
      pose_handoff_s=condition.handoff_s,
      align_pose_hip_pitch=condition.align_hip_pitch,
      smpl_ori_mode=args.smpl_ori_mode,
    )
    try:
      sim = HeadlessSonic(args.sonic_root, policy)
      for tag, clips in CLIPS.items():
        for index, clip in enumerate(clips):
          if args.clip and clip not in args.clip:
            continue
          path = args.out / f"{tag}--{name}--{clip}.json"
          if path.exists():
            trial = json.loads(path.read_text(encoding="utf-8"))
          else:
            torch.manual_seed(args.seed + index + (100 if tag == "lafan" else 0))
            trial = tracked_trial(
              sim, policy, condition, tag, paths[tag], clip, args.step_limit
            )
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(trial, allow_nan=False) + "\n", encoding="utf-8")
            temp.replace(path)
          summary.append(dict(condition=name, **trial["summary"]))
          times.extend(dict(condition=name, **row) for row in trial["samples"])
          full_dance.extend(trial["joints"])
          print(
            f"EXP3_RESULT {tag} {name} {clip} {trial['summary']['status']} "
            f"{trial['summary']['survived_frames']}/{trial['summary']['reference_frames']}",
            flush=True,
          )
    finally:
      policy.close()
  write_csv(args.out / "exp3_sim2sim_ablation.csv", summary)
  write_csv(args.out / "exp3_timeseries_dancing.csv", times)
  write_csv(args.out / "sim_replay_dancing.csv", full_dance)
  print(
    f"EXP3_END rows={len(summary)} dance_rows={len(times)} joint_rows={len(full_dance)}",
    flush=True,
  )


if __name__ == "__main__":
  main()
