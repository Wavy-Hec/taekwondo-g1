# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pillow"]
# ///
"""Draw motions on the G1 as GIFs. It needs neither Isaac Lab nor a graphics card.

    uv run render.py kick.csv                         # what the robot has to do
    uv run render.py results/spinkick/model_5000.npz  # what a checkpoint does
    uv run render.py results/spinkick/model_*.npz --together all.gif

The see-through blue robot is the motion that a checkpoint tries to follow.
Every GIF is saved next to its file.
"""

import argparse
import math
import os
import sys
from pathlib import Path

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw without opening a window

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from g1 import MODEL, MODEL_FILE, load_motion

FPS = 25  # GIFs count in 1/100 s, so 25 plays at the right speed and 30 can't
LAST_PICTURE = 1500  # milliseconds, before it starts over
COLORS = 64
PER_ROW, GAP = 4, 4  # clips side by side, and the pixels between them
BLACK, RED, ORANGE, GREEN = (40, 40, 40), (200, 30, 30), (200, 110, 0), (20, 130, 60)
SEE_THROUGH = 0.15
SCENE = f"""
<mujoco>
  <option integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.5 0.5 0.5" diffuse="0.4 0.4 0.4"/>
    <map shadowclip="10"/> <!-- shadows up to 15 m from the middle -->
  </visual>
  <asset>
    <model name="g1" file="{MODEL_FILE}"/>
    <texture type="skybox" builtin="flat" rgb1="1 1 1" rgb2="1 1 1" width="64" height="64"/>
    <texture name="tiles" type="2d" builtin="checker" rgb1="1 1 1" rgb2="0.94 0.94 0.94" width="512" height="512"/>
    <material name="tiles" texture="tiles" texuniform="true"/>
  </asset>
  <worldbody>
    <light type="directional" pos="0 0 4" dir="0 0 -1" diffuse="0.4 0.4 0.4"/>
    <geom type="plane" size="0 0 0.05" material="tiles"/>
    <attach model="g1" body="pelvis" prefix="robot_"/>
    <attach model="g1" body="pelvis" prefix="blue_"/>
  </worldbody>
</mujoco>
"""


class Clip:
    """A motion to draw. If it's a checkpoint's try, the blue robot shows the motion that it followed."""

    def __init__(self, path):
        self.title, self.run = path.stem, path.parent.name
        self.robot = self.blue = load_motion(path)
        data = np.load(path) if path.suffix == ".npz" else {}
        self.is_try = "iteration" in data
        if self.is_try:
            self.title = f"{data['iteration']:,} iterations"
            self.blue = load_motion(path, "motion_")
            self.lost_at = data["lost_at"]
            self.off_at = data.get("off_at", -1)  # older files don't have it

    def result(self, second):
        """How a try went, as soon as that is clear, and its color."""
        if not self.is_try:
            return "", BLACK
        if 0 <= self.lost_at <= second:
            return f"failed at {self.lost_at:.1f} s", RED
        if 0 <= self.off_at <= second:
            return f"hand or foot off at {self.off_at:.1f} s", ORANGE
        return "finished" if second >= self.robot.seconds else "", GREEN


class Scene:
    """A grey and a blue robot on a tiled floor, and a camera."""

    def __init__(self, size):
        self.model = mujoco.MjModel.from_xml_string(SCENE)
        pixels = 2 * size  # drawn at twice the size and then made smaller, for smooth edges
        self.model.vis.global_.offwidth = self.model.vis.global_.offheight = pixels
        self.renderer = mujoco.Renderer(self.model, pixels, pixels)
        self.data = mujoco.MjData(self.model)
        self.camera = mujoco.MjvCamera()

        self.blue = slice(1 + MODEL.ngeom, None)  # its shapes come after the floor and the robot's
        self.model.geom_matid[self.blue] = -1  # or it keeps the robot's own colors
        self.model.geom_rgba[self.blue] = (0.1, 0.45, 1, SEE_THROUGH)
        self.model.geom_castshadow[self.blue] = 0
        self.model.geom_castshadow[0] = 0  # the floor's own shadow leaves dark lines on it

    def aim(self, motion, angle):
        """See the whole motion. At angle 0, the robot starts out facing the camera."""
        low, high = motion.qpos[:, :2].min(axis=0), motion.qpos[:, :2].max(axis=0)
        front = np.zeros(3)
        mujoco.mju_rotVecQuat(front, np.array([1.0, 0, 0]), motion.qpos[0, 3:7])
        self.camera.lookat[:] = [*(low + high) / 2, 0.8]
        self.camera.distance = 2.6 + np.linalg.norm(high - low)
        self.camera.azimuth = np.degrees(np.arctan2(front[1], front[0])) + 180 + angle
        self.camera.elevation = -10

    def picture(self, robot, blue, show_blue):
        self.data.qpos[:] = [*robot, *blue]
        self.model.geom_rgba[self.blue, 3] = SEE_THROUGH if show_blue else 0
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, self.camera)
        return Image.fromarray(self.renderer.render()).reduce(2)


def draw(clips, size, angle):
    """All pictures of the GIF, with the clips side by side."""
    scene, step, edge = Scene(size), size + GAP, size / 24
    big, small = ImageFont.load_default(size / 16), ImageFont.load_default(size / 18)
    columns = min(len(clips), PER_ROW)
    rows = math.ceil(len(clips) / columns)
    longest = max(clip.robot.seconds for clip in clips)
    pictures = []
    for tick in range(math.ceil(longest * FPS) + 1):
        picture = Image.new("RGB", (columns * step - GAP, rows * step - GAP), "white")
        for i, clip in enumerate(clips):
            fps, robot = clip.robot
            now = min(round(tick / FPS * fps), len(robot) - 1)
            scene.aim(clip.blue, angle)
            part = scene.picture(robot[now], clip.blue.qpos[now], clip.is_try)
            pen = ImageDraw.Draw(part)
            pen.text((edge, edge), clip.title, BLACK, big)
            pen.text((size - edge, edge), f"{now / fps:.2f} s", BLACK, big, anchor="ra")
            pen.text((edge, 3 * edge), *clip.result(now / fps), small)
            row, column = divmod(i, columns)
            picture.paste(part, (column * step, row * step))
        pictures.append(picture)
    return pictures


def save(pictures, path):
    """One set of colors for the whole GIF keeps it small and stops it from flickering."""
    sample = [pictures[i * (len(pictures) - 1) // 3] for i in range(4)]
    # the words are too small to get a color of their own, so a stripe of each one goes in too
    sample += [Image.new("RGB", (pictures[0].width, 20), color) for color in (RED, ORANGE, GREEN)]
    palette = Image.fromarray(np.vstack(sample)).quantize(COLORS)
    first, *rest = (picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures)
    durations = [1000 // FPS] * len(rest) + [LAST_PICTURE]
    path.parent.mkdir(parents=True, exist_ok=True)
    first.save(path, save_all=True, append_images=rest, duration=durations, loop=0)
    print(f"{path}: {len(pictures) / FPS:.1f} s, {path.stat().st_size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motions", nargs="+", type=Path, help=".npz files from replay.py, or any motion")
    parser.add_argument("--together", type=Path, metavar="GIF", help="put them side by side in this one GIF")
    parser.add_argument("--size", type=int, help="pixels per picture (480, or 256 with --together)")
    parser.add_argument("--angle", type=float, default=40, help="0 is the front, 90 its left side (%(default)s)")
    args = parser.parse_args()

    clips = [Clip(path) for path in args.motions]
    if args.together:
        tries = [clip for clip in clips if clip.is_try]
        if len({clip.run for clip in tries}) > 1:  # then the run's name says more than its iterations
            for clip in tries:
                clip.title = clip.run
        save(draw(clips, args.size or 256, args.angle), args.together)
    else:
        for path, clip in zip(args.motions, clips, strict=True):
            save(draw([clip], args.size or 480, args.angle), path.with_suffix(".gif"))


if __name__ == "__main__":
    main()
