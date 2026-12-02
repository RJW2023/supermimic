"""Display SONIC's pelvis-relative SMPL skeleton over a floor grid."""

from __future__ import annotations

import numpy as np


def create_sonic_preview(sonic, enabled: bool):
  preview = sonic.ThreePointPose(
    with_g1_robot=False, enable_smpl_vis=enabled, log_prefix="PICO"
  )
  if not enabled:
    return preview
  if sonic.VR3PtPoseVisualizer is None:
    raise ImportError("SMPL preview requires SONIC's PyVista and VTK dependencies")

  import pyvista as pv

  class SmplVisualizer(sonic.VR3PtPoseVisualizer):
    def create_realtime_plotter(self):
      self.plotter = pv.Plotter(title="SMPL", window_size=(1000, 800))
      self.plotter.set_background("black")
      self._add_ground_and_grid(self.plotter)
      self._create_smpl_joint_actors()
      self.plotter.camera_position = [(2.6, -2.4, 1.8), (0, 0, 0.8), (0, 0, 1)]
      self._initialized = True
      self.plotter.show(interactive_update=True)

    def update_from_vr_pose(self, vr_3pt_pose, waist_scale=1.0):
      pass

    def update_smpl_joints(self, joints_np: np.ndarray):
      first_frame = self._smpl_initial_root is None
      if first_frame:
        foot_z = joints_np[[7, 8, 10, 11], 2].min()
        self.smpl_root_position[2] = self.SMPL_JOINT_RADIUS + joints_np[0, 2] - foot_z
      super().update_smpl_joints(joints_np)
      if first_frame:
        self.plotter.reset_camera()

  preview.vr3pt_visualizer = SmplVisualizer(
    with_g1_robot=False, enable_smpl_vis=True, smpl_root_position=(0, 0, 0)
  )
  try:
    preview.vr3pt_visualizer.create_realtime_plotter()
  except BaseException:
    preview.close()
    raise
  return preview
