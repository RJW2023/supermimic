"""Render synchronized robot-only panels from the evaluator's measured poses."""

from __future__ import annotations

import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from PIL import Image, ImageDraw, ImageFont

from supermimic.utils.smpl_replay import _resolve_clip_bounds

WIDTH, HEIGHT = 384, 304
FPS, SOURCE_FPS = 25, 50
LABELS = ("g1-only", "smpl-only-yaw", "joint-smpl")
TITLES = {
  "g1-only": "G1-only",
  "smpl-only-yaw": "SMPL-only (yaw)",
  "joint-smpl": "Joint-SMPL",
}
COLORS = ((107, 172, 245), (88, 217, 174), (220, 176, 111))


def file_sha(path):
  with path.open("rb") as stream:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(path, clip, label, dataset, frames, joints):
  with np.load(path, allow_pickle=False) as packed:
    poses = packed["poses"]
    expected = (clip, label, dataset, SOURCE_FPS, frames - 1)
    actual = tuple(
      packed[k].item()
      for k in ("clip", "label", "dataset", "source_fps", "total_steps")
    )
    if actual != expected or packed["joint_names"].tolist() != list(joints):
      raise ValueError(f"Mismatched reference or robot layout: {path}")
    survived = int(packed["survived_steps"])
    status = packed["status"].item()
  if (
    not 1 <= len(poses) <= frames
    or not np.isfinite(poses).all()
    or poses.shape[1] != 7 + len(joints)
    or not survived + 1 <= len(poses) <= survived + 2
    or (status == "complete") != (survived == frames - 1)
  ):
    raise ValueError(f"Invalid native rollout in {path}")
  return poses, dict(
    label=label,
    status=status,
    observed_frames=len(poses),
    survived_steps=survived,
    capture_sha256=file_sha(path),
  )


def build_scene():
  robot = get_g1_robot_cfg().build()
  spec = robot.spec
  material = spec.add_material(name="replay_floor", rgba=(0.21, 0.27, 0.28, 1.0))
  spec.worldbody.add_geom(
    name="replay_floor",
    type=mujoco.mjtGeom.mjGEOM_PLANE,
    size=(0, 0, 0.1),
    material=material.name,
    contype=0,
    conaffinity=0,
  )
  spec.worldbody.add_light(
    name="replay_main", pos=(0.8, -1.1, 3.6), dir=(-0.2, 0.2, -0.9), castshadow=True
  )
  model = spec.compile()
  model.vis.headlight.active = 1
  model.vis.headlight.ambient[:] = (0.35, 0.35, 0.35)
  model.vis.headlight.diffuse[:] = (0.75, 0.75, 0.75)
  root = model.joint(0)
  if root.type.item() != mujoco.mjtJoint.mjJNT_FREE or root.qposadr.item() != 0:
    raise ValueError("Expected the G1 floating-base qpos layout")
  qpos = np.array([model.joint(name).qposadr.item() for name in robot.joint_names])
  return model, tuple(robot.joint_names), qpos


def draw_frame(
  model, data, renderer, camera, qpos, panel_data, frame, reference_xy, clip, font
):
  out = Image.new("RGB", (WIDTH * len(panel_data), HEIGHT + 58), (14, 24, 30))
  distance_xy = []
  for index, (poses, _) in enumerate(panel_data):
    row = poses[min(frame, len(poses) - 1)]
    camera.lookat[:] = (row[0], row[1], 0.77)
    distance_xy.append(float(np.linalg.norm(row[:2] - reference_xy)))
    data.qpos[:7] = row[:7]
    data.qpos[qpos] = row[7:]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=camera)
    out.paste(Image.fromarray(renderer.render()), (index * WIDTH, 32))
  draw = ImageDraw.Draw(out)
  for index, (_, meta) in enumerate(panel_data):
    x = index * WIDTH
    draw.rectangle((x, 0, x + WIDTH, 3), fill=COLORS[index])
    draw.text((x + 11, 9), TITLES[meta["label"]], fill=(221, 233, 238), font=font)
    draw.text(
      (x + WIDTH - 11, 9),
      f"XY error {distance_xy[index]:.2f} m",
      anchor="ra",
      fill=(173, 195, 209),
      font=font,
    )
    if meta["status"] != "complete" and frame > meta["survived_steps"]:
      draw.rounded_rectangle((x + 7, 40, x + 367, 67), radius=5, fill=(103, 32, 44))
      draw.text(
        (x + 14, 45),
        f"TERMINATED · {meta['survived_steps'] / SOURCE_FPS:.2f} s · last pose held",
        fill=(255, 233, 229),
        font=font,
      )
    if index:
      draw.line((x, 0, x, HEIGHT + 33), width=2, fill=(12, 24, 30))
  draw.text((11, HEIGHT + 38), clip, fill=(173, 195, 209), font=font)
  draw.text(
    (out.width - 99, HEIGHT + 38),
    f"{frame / SOURCE_FPS:7.2f} s",
    fill=(221, 233, 238),
    font=font,
  )
  return np.asarray(out)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--captures", type=Path, required=True)
  parser.add_argument("--motion-file", type=Path, required=True)
  parser.add_argument("--dataset", choices=("smoke", "lafan"), required=True)
  parser.add_argument("--clip", required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--start-s", type=float, default=0.0)
  parser.add_argument("--duration-s", type=float)
  parser.add_argument(
    "--baseline-preview", action="store_true", help="Render only the two v1 policies"
  )
  args = parser.parse_args()
  if args.start_s < 0 or (args.duration_s is not None and args.duration_s <= 0):
    parser.error("Video window must use nonnegative start and positive duration")
  if args.output.suffix != ".mp4" or args.output.exists():
    parser.error("Output must be a new MP4 file")
  start, stop, _ = _resolve_clip_bounds(args.motion_file, args.clip)
  reference_xy = np.load(
    args.motion_file / "root_pos_w.npy", mmap_mode="r", allow_pickle=False
  )[start:stop, :2]
  first = round(args.start_s * SOURCE_FPS)
  last = stop - start
  if args.duration_s is not None:
    last = min(last, first + round(args.duration_s * SOURCE_FPS))
  indices = range(first, last, SOURCE_FPS // FPS)
  if not indices:
    parser.error("Video window falls outside the clip")
  model, joints, layout = build_scene()
  panels = []
  for label in LABELS[:2] if args.baseline_preview else LABELS:
    source = args.captures / label / f"{args.clip}.npz"
    panels.append(capture(source, args.clip, label, args.dataset, stop - start, joints))
  if any(
    not np.allclose(values[0], panels[0][0][0], atol=1e-5, rtol=1e-5)
    for values, _ in panels
  ):
    raise ValueError("Rollouts do not start from the same physical pose")
  reference_xy = reference_xy - reference_xy[0] + panels[0][0][0, :2]
  data = mujoco.MjData(model)
  camera = mujoco.MjvCamera()
  camera.type = mujoco.mjtCamera.mjCAMERA_FREE
  camera.distance, camera.azimuth, camera.elevation = 2.85, 135.0, -12.0
  font = ImageFont.load_default(size=14)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  temp = args.output.with_suffix(".partial.mp4")
  try:
    with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
      settings = (WIDTH * len(panels), HEIGHT + 58)
      with closing(
        imageio_ffmpeg.write_frames(
          str(temp),
          settings,
          fps=FPS,
          codec="libx264",
          macro_block_size=2,
          ffmpeg_log_level="error",
          output_params=["-movflags", "+faststart"],
        )
      ) as writer:
        writer.send(None)
        for frame in indices:
          writer.send(
            draw_frame(
              model,
              data,
              renderer,
              camera,
              layout,
              panels,
              frame,
              reference_xy[frame],
              args.clip,
              font,
            )
          )
    frame_count, duration = imageio_ffmpeg.count_frames_and_secs(str(temp))
    if frame_count != len(indices) or abs(duration - len(indices) / FPS) > 0.04:
      raise RuntimeError(f"Video verification failed: {frame_count=} {duration=}")
    temp.replace(args.output)
  finally:
    temp.unlink(missing_ok=True)
  data = dict(
    dataset=args.dataset,
    clip=args.clip,
    baseline_preview=args.baseline_preview,
    fps=FPS,
    start_reference_frame=first,
    last_reference_frame=indices[-1],
    reference_fps=SOURCE_FPS,
    rendered_frames=frame_count,
    duration_s=duration,
    camera="pelvis-centered, identical orientation and scale; XY tracking error to the common reference",
    panels=[meta for _, meta in panels],
    mp4_sha256=file_sha(args.output),
  )
  args.output.with_suffix(".json").write_text(
    json.dumps(data, indent=2) + "\n", encoding="utf-8"
  )
  print(
    f"EXP4_VIDEO_VERIFIED {args.output.name} frames={frame_count} duration_s={duration:.3f}",
    flush=True,
  )


if __name__ == "__main__":
  main()
