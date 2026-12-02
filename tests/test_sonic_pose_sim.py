import mujoco
import numpy as np
import pytest

from supermimic.utils.sonic_pose_sim import (
  GroundContact,
  PoseEffortLimits,
  PoseInertials,
  PoseSupport,
)


def test_pose_handoff_requires_both_feet_and_continuous_stable_contact():
  model = mujoco.MjModel.from_xml_string(
    '<mujoco><option timestep="0.125"/><worldbody>'
    '<geom name="floor" type="plane" size="0 0 0.1"/>'
    '<body pos="0 0 0.19"><freejoint/>'
    '<body name="left_ankle_roll_link" pos="0 0.3 0">'
    '<geom size="0.2"/></body>'
    '<body name="right_ankle_roll_link" pos="0 -0.3 0">'
    '<geom size="0.2"/></body>'
    "</body></worldbody></mujoco>"
  )
  data = mujoco.MjData(model)
  support = GroundContact(model)
  mujoco.mj_forward(model, data)

  for _ in range(5):
    assert support.update(data, suspended=True) == PoseSupport.SUSPENDED
  assert support.update(data, suspended=False) == PoseSupport.SETTLING
  data.qvel[1] = 0.2
  assert support.update(data, suspended=False) == PoseSupport.SETTLING
  data.qvel[1] = 0.0
  for _ in range(3):
    assert support.update(data, suspended=False) == PoseSupport.SETTLING
  assert support.update(data, suspended=False) == PoseSupport.GROUNDED

  data.qpos[3:7] = [np.cos(0.05), np.sin(0.05), 0, 0]
  mujoco.mj_forward(model, data)
  for _ in range(5):
    assert support.update(data, suspended=False) == PoseSupport.SETTLING


def test_pose_inertials_match_training_and_restore_the_sonic_model_in_place():
  model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body name="torso" pos="0 0 1"><freejoint/>'
    '<inertial pos="0.005 0 0" mass="2" diaginertia="0.032 0.032 0.032"/>'
    '<geom type="sphere" size="0.2"/></body></worldbody></mujoco>'
  )
  data = mujoco.MjData(model)
  body = model.body("torso")
  original = np.r_[body.mass, body.ipos, body.inertia, body.iquat]
  trained = original.copy()
  trained[0] = 1.5
  trained[1] = 0.015
  trained[4:7] *= 0.85
  profile = PoseInertials(model, {"torso": trained.tolist()})

  data.qpos[2] = 0.78
  data.qvel[1] = 0.05
  data.time = 2.5
  q, dq = data.qpos.copy(), data.qvel.copy()
  profile.update(data, True)
  np.testing.assert_allclose(
    np.r_[body.mass, body.ipos, body.inertia, body.iquat], trained
  )
  assert model.body_subtreemass[body.id] == pytest.approx(1.5)
  profile.update(data, False)
  np.testing.assert_array_equal(
    np.r_[body.mass, body.ipos, body.inertia, body.iquat], original
  )
  assert model.body_subtreemass[body.id] == pytest.approx(2.0)
  np.testing.assert_array_equal(data.qpos, q)
  np.testing.assert_array_equal(data.qvel, dq)
  assert data.time == 2.5


def test_pose_effort_limits_take_effect_in_mujoco_and_restore_sonics_limits():
  model = mujoco.MjModel.from_xml_string(
    '<mujoco><worldbody><body><freejoint/><geom size="0.2"/>'
    '<body><joint name="hip"/><geom size="0.1"/></body></body></worldbody>'
    '<actuator><motor joint="hip" ctrlrange="-2 2"/></actuator></mujoco>'
  )
  data = mujoco.MjData(model)
  torque_limit = np.asarray([2.0])
  limits = PoseEffortLimits(model, np.asarray([1]), torque_limit, {"hip": 3.0})
  data.ctrl[:] = 4.0

  limits.update(True)
  np.testing.assert_array_equal(torque_limit, [3.0])
  mujoco.mj_forward(model, data)
  np.testing.assert_array_equal(data.actuator_force, [3.0])

  limits.update(False)
  np.testing.assert_array_equal(torque_limit, [2.0])
  mujoco.mj_forward(model, data)
  np.testing.assert_array_equal(data.actuator_force, [2.0])
