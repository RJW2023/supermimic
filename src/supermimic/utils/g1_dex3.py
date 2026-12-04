"""Unitree Dex3-1 fixed-hand G1 model overlay aligned with SONIC ``main.urdf``.

SONIC trains G1 policies (``G1_CYLINDER_MODEL_12_DEX_CFG``) with Unitree Dex3-1
three-finger hands rigidly attached to ``left_wrist_yaw_link`` and
``right_wrist_yaw_link`` via fixed joints (so IsaacLab merges each palm and its
7 finger links into the parent wrist yaw rigid body, preserving 29-DOF body
control while modeling the real Dex3-1 mass, forward-shifted COM, and inertia).

This module applies the exact parallel-axis-theorem rigid-body merger, capsule
collision envelope, and lightweight merged Dex3-1 visual STL meshes onto
``mjlab``'s G1 ``MjSpec`` without modifying ``mjlab_research``.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.entity import EntityCfg

HandModel = Literal["dex3", "rubber"]

_DEX3_ASSET_DIR = Path(__file__).resolve().parent.parent / "assets" / "dex3"

# Exact merged rigid-body properties for {left,right}_wrist_yaw_link + Dex3-1
# palm + 7 fixed finger links computed from SONIC's
# gear_sonic/data/assets/robot_description/urdf/g1/main.urdf (reconstruction
# error < 1e-18 kg*m^2).
DEX3_WRIST_YAW_MASS = 0.78112246
RUBBER_WRIST_YAW_MASS = 0.254576
# Midpoint separating rubber-hand vs Dex3-1 body_mass SimContext means across
# both SONIC's (0.8, 1.5) DR (rubber ~0.293 kg, dex3 ~0.898 kg) and legacy
# (0.8, 2.5) DR checkpoints (rubber ~0.420 kg, dex3 ~1.289 kg).
_DEX3_SIM_CONTEXT_MASS_THRESHOLD = 0.65

_DEX3_HAND_SPECS: dict[str, dict[str, Any]] = {
  "left": {
    "body": "left_wrist_yaw_link",
    "old_visual_mesh": "left_rubber_hand",
    "old_collision_geom": "left_hand_collision",
    "mesh_name": "left_dex3_hand",
    "mesh_file": "left_dex3_hand.stl",
    "mass": DEX3_WRIST_YAW_MASS,
    "ipos": (0.09883446, -0.00443130, -0.00008919),
    "iquat": (0.68013788, -0.72733067, -0.06553455, 0.06409200),
    "inertia": (7.637063940e-04, 2.225104365e-03, 2.247873951e-03),
    "collisions": (
      # Palm capsule covering x in [0.059, 0.111], z in [-0.048, 0.048].
      ("left_hand_collision", (0.085, 0.003, -0.022, 0.085, 0.003, 0.022), 0.026),
      # Index & middle finger capsules covering x in [0.112, 0.217], z = +/-0.0285.
      (
        "left_hand_index_collision",
        (0.125, 0.004, 0.0285, 0.204, 0.004, 0.0285),
        0.013,
      ),
      (
        "left_hand_middle_collision",
        (0.125, 0.004, -0.0285, 0.204, 0.004, -0.0285),
        0.013,
      ),
      # Thumb capsule covering y in [-0.114, -0.002].
      ("left_hand_thumb_collision", (0.065, -0.015, 0.0, 0.065, -0.101, 0.0), 0.013),
    ),
  },
  "right": {
    "body": "right_wrist_yaw_link",
    "old_visual_mesh": "right_rubber_hand",
    "old_collision_geom": "right_hand_collision",
    "mesh_name": "right_dex3_hand",
    "mesh_file": "right_dex3_hand.stl",
    "mass": DEX3_WRIST_YAW_MASS,
    "ipos": (0.09883446, 0.00443130, -0.00008919),
    "iquat": (0.72733067, -0.68013788, 0.06409200, -0.06553455),
    "inertia": (7.637063940e-04, 2.225104365e-03, 2.247873951e-03),
    "collisions": (
      ("right_hand_collision", (0.085, -0.003, -0.022, 0.085, -0.003, 0.022), 0.026),
      (
        "right_hand_index_collision",
        (0.125, -0.004, 0.0285, 0.204, -0.004, 0.0285),
        0.013,
      ),
      (
        "right_hand_middle_collision",
        (0.125, -0.004, -0.0285, 0.204, -0.004, -0.0285),
        0.013,
      ),
      ("right_hand_thumb_collision", (0.065, 0.015, 0.0, 0.065, 0.101, 0.0), 0.013),
    ),
  },
}


def attach_dex3_hands(spec: mujoco.MjSpec) -> mujoco.MjSpec:
  """Replace G1's rubber hands with SONIC-aligned fixed Unitree Dex3-1 hands."""
  visual_default = spec.find_default("visual")
  collision_default = spec.find_default("collision")
  for cfg in _DEX3_HAND_SPECS.values():
    mesh_path = _DEX3_ASSET_DIR / cfg["mesh_file"]
    if not mesh_path.is_file():
      raise FileNotFoundError(f"Dex3-1 visual mesh is missing: {mesh_path}")
    mesh = spec.add_mesh(name=cfg["mesh_name"], file=str(mesh_path))
    assert mesh is not None

    body = spec.body(cfg["body"])
    if body is None:
      raise ValueError(f"G1 spec is missing expected body {cfg['body']!r}")
    body.mass = cfg["mass"]
    body.ipos = np.asarray(cfg["ipos"], dtype=np.float64)
    body.iquat = np.asarray(cfg["iquat"], dtype=np.float64)
    body.inertia = np.asarray(cfg["inertia"], dtype=np.float64)

    for geom in list(body.geoms):
      if geom.meshname == cfg["old_visual_mesh"] or geom.name == cfg["old_collision_geom"]:
        spec.delete(geom)

    vis = body.add_geom(default=visual_default)
    vis.name = f"{cfg['mesh_name']}_visual"
    vis.type = mujoco.mjtGeom.mjGEOM_MESH
    vis.meshname = cfg["mesh_name"]
    vis.material = "black"
    vis.pos = np.zeros(3, dtype=np.float64)
    vis.quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    for col_name, fromto, radius in cfg["collisions"]:
      col = body.add_geom(default=collision_default)
      col.name = col_name
      col.type = mujoco.mjtGeom.mjGEOM_CAPSULE
      col.fromto = np.asarray(fromto, dtype=np.float64)
      col.size = np.array([radius, 0.0, 0.0], dtype=np.float64)

  return spec


def get_g1_dex3_robot_cfg(hand_model: HandModel = "dex3") -> EntityCfg:
  """Return a fresh G1 ``EntityCfg`` with fixed Dex3-1 or stock rubber hands."""
  robot = get_g1_robot_cfg()
  if hand_model == "rubber":
    return robot
  if hand_model != "dex3":
    raise ValueError(f"Unsupported G1 hand_model {hand_model!r}; expected 'dex3' or 'rubber'")
  base_spec_fn = robot.spec_fn
  assert base_spec_fn is not None
  return replace(robot, spec_fn=lambda: attach_dex3_hands(base_spec_fn()))


def infer_checkpoint_hand_model(bundle: dict[str, Any] | None) -> HandModel:
  """Infer whether a saved ``world_model.pt`` trained with Dex3-1 or rubber hands.

  Dex3-1 checkpoints have ``BodyMassSpec`` wrist mass means around
  ``0.781 * 1.15 ≈ 0.90 kg`` (or ``≈ 1.29 kg`` under legacy ``(0.8, 2.5)`` DR);
  rubber-hand checkpoints either omit ``BodyMassSpec`` (33-dim ``sim_context``)
  or have wrist means around ``0.29–0.42 kg``.
  """
  if not isinstance(bundle, dict):
    return "rubber"
  sim_ctx = bundle.get("sim_context")
  if not isinstance(sim_ctx, dict):
    return "rubber"
  mean = sim_ctx.get("mean")
  if not isinstance(mean, torch.Tensor) or mean.ndim != 1 or mean.numel() < 36:
    return "rubber"
  wrist_mean = float(mean[-2:].mean().item())
  return "dex3" if wrist_mean >= _DEX3_SIM_CONTEXT_MASS_THRESHOLD else "rubber"
