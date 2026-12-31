# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pillow"]
# ///
"""Make the GIFs at the top of the README: the trained robot alone, with its jumps in slow motion.

    uv run film.py results/spinkick/model_14999.npz docs/spinkick.gif
    uv run film.py attacker.csv defender.csv drill.gif --angle -80 --distance 3.8

With two robots, the kicks are in slow motion, and they wear the blue and the red chest protector of a match. The
line is the path of the foot that goes highest. For everything that helps to judge a
policy, like the motion it follows and where it fails, use render.py.
"""

import argparse
import os
import sys
from pathlib import Path

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "egl")  # draw without opening a window

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from g1 import FEET, MODEL, MODEL_FILE, foot_height, load_motion, play
from render import FPS

SLOW = 3  # times slower in a jump or kick
LEAVES = 0.04  # m, how high both feet are when a jump counts as one
KICK = 0.4  # m, how high an ankle is in a kick
TRAIL = 0.5  # s, how much of the foot's path stays visible
COLORS = 200
LAST_PICTURE = 1200  # milliseconds, before it starts over
FADED, ORANGE = (140, 145, 155), (255, 130, 40)
BLUE, RED = (40, 110, 240), (230, 45, 45)
SCENE = f"""
<mujoco>
  <option integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.28 0.28 0.3" diffuse="0.25 0.25 0.25" specular="0 0 0"/>
    <quality shadowsize="8192" offsamples="8"/>
    <map shadowclip="6"/>
    <rgba haze="0.10 0.11 0.13 1"/>
  </visual>
  <asset>
    <model name="g1" file="{MODEL_FILE}"/>
    <texture type="skybox" builtin="gradient" rgb1="0.10 0.11 0.13" rgb2="0.10 0.11 0.13" width="64" height="64"/>
    <texture name="mat" type="2d" builtin="checker" rgb1=".20 .22 .26" rgb2=".17 .19 .22" width="512" height="512"/>
    <material name="mat" texture="mat" texuniform="true" reflectance="0.12"/>
  </asset>
  <worldbody>
    <light type="spot" pos="1.5 -2 4.5" dir="-0.3 0.4 -0.9" cutoff="38" exponent="6" diffuse="1.1 1.1 1.1"/>
    <light type="directional" pos="-3 3 3" dir="0.6 -0.6 -0.5" diffuse="0.35 0.4 0.5" castshadow="false"/>
    <geom type="plane" size="0 0 0.05" material="mat"/>
    ROBOTS
  </worldbody>
</mujoco>
"""


def ankles(motion):
    """Where both ankles are in every frame."""
    return np.array([[posed.body(foot).xpos.copy() for foot in FEET] for posed in play(motion)])


def moments(*motions):
    """The times to show, and whether they're in slow motion: 25 a second, and more in a jump. With two, in a kick."""
    if len(motions) == 1:
        high = foot_height(motions[0]) > LEAVES
    else:
        high = np.any([ankles(motion)[..., 2].max(axis=1) > KICK for motion in motions], axis=0)
    second, times = 0.0, []
    while second < motions[0].seconds:
        slow = bool(high[round(second * motions[0].fps)])
        times.append((second, slow))
        second += 1 / FPS / (SLOW if slow else 1)
    return [*times, (motions[0].seconds, False)]


def pose_at(model, motion, second):
    """The robot between two frames of the motion."""
    frame = min(int(second * motion.fps), len(motion.qpos) - 2)
    pose, after = motion.qpos[frame : frame + 2].astype(float)  # MuJoCo takes nothing else
    change = np.zeros(model.nv)
    mujoco.mj_differentiatePos(model, change, 1, pose, after)
    mujoco.mj_integratePos(model, pose, change, second * motion.fps - frame)
    return pose


def dress(model, robot, color):
    """Paint its trunk like a chest protector."""
    for geom in range(model.ngeom):
        if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.mesh(model.geom_dataid[geom]).name
            if model.body(model.geom_bodyid[geom]).name == f"{robot}torso_link" and "torso" in mesh:
                model.geom_matid[geom] = -1
                model.geom_rgba[geom] = [*(part / 255 for part in color), 1]


def draw_path(scene, path, color):
    """Add the foot's path to the picture. Its older parts fade out."""
    for i, (start, end) in enumerate(zip(path, path[1:], strict=False)):
        if scene.ngeom == scene.maxgeom:
            return
        new = scene.geoms[scene.ngeom]
        faded = np.array([*(part / 255 for part in color), (i + 1) / len(path)], np.float32)
        mujoco.mjv_initGeom(new, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), faded)
        new.emission, new.specular = 0.4, 0  # it glows a little, also in the shadow
        mujoco.mjv_connector(new, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.012, start, end)
        scene.ngeom += 1


def film(motions, size, angle, distance):
    robots = [f"robot{number}_" for number in range(len(motions))]
    attached = [f'<attach model="g1" body="pelvis" prefix="{robot}"/>' for robot in robots]
    model = mujoco.MjModel.from_xml_string(SCENE.replace("ROBOTS", "".join(attached)))
    model.vis.global_.offwidth = model.vis.global_.offheight = 2 * size
    data, camera = mujoco.MjData(model), mujoco.MjvCamera()
    colors = [BLUE, RED] if len(motions) == 2 else [ORANGE]
    highest = [FEET[ankles(motion)[..., 2].max(axis=0).argmax()] for motion in motions]
    feet = [robot + foot for robot, foot in zip(robots, highest, strict=True)]
    if len(motions) == 2:
        for robot, color in zip(robots, colors, strict=True):
            dress(model, robot, color)
    begin, front = [pose_at(MODEL, motion, 0) for motion in motions], np.zeros(3)
    mujoco.mju_rotVecQuat(front, np.array([1.0, 0, 0]), begin[0][3:7])
    camera.azimuth = np.degrees(np.arctan2(front[1], front[0])) + 180 + angle
    camera.elevation, camera.distance = -8, distance
    font, pictures, paths = ImageFont.load_default(size / 22), [], [[] for _ in motions]
    where = np.mean(begin, axis=0)[:2]
    with mujoco.Renderer(model, 2 * size, 2 * size) as renderer:
        for second, slow in moments(*motions):
            poses = [pose_at(MODEL, motion, second) for motion in motions]
            data.qpos[:] = np.concatenate(poses)
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            where += 0.08 * (np.mean(poses, axis=0)[:2] - where)  # the camera follows, but not every wobble
            camera.lookat[:] = [*where, 0.85]
            renderer.update_scene(data, camera)
            for path, foot, color in zip(paths, feet, colors, strict=True):
                path.append((second, data.body(foot).xpos.copy()))
                draw_path(renderer.scene, [spot for when, spot in path if when > second - TRAIL], color)
            picture = Image.fromarray(renderer.render()).reduce(2)
            pen = ImageDraw.Draw(picture)
            speed, color = (f"1/{SLOW} speed", ORANGE) if slow else ("real speed", FADED)
            pen.text((size * 23 / 24, size / 24), speed, color, font, anchor="ra")
            pictures.append(picture)
    return pictures


def save(pictures, path):
    """One set of colors for the whole GIF keeps it small and stops it from flickering."""
    sample = pictures[:: max(1, len(pictures) // 12)]
    # the paths are too thin to get colors of their own, so stripes go in too, and white ones for the bright spots
    stripes = [tuple(round(part / 6 * color) for color in line) for line in (ORANGE, BLUE, RED) for part in range(2, 7)]
    stripes.append((255, 255, 255))
    sample += [Image.new("RGB", (pictures[0].width, 24), color) for color in stripes]
    palette = Image.fromarray(np.vstack(sample)).quantize(COLORS)
    first, *rest = (picture.quantize(palette=palette, dither=Image.Dither.NONE) for picture in pictures)
    first.save(path, save_all=True, append_images=rest, duration=[1000 // FPS] * len(rest) + [LAST_PICTURE], loop=0)
    print(f"{path}: {len(pictures)} pictures, {path.stat().st_size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motions", type=Path, nargs="+", help="a .npz file from replay.py, or any motion. Or two")
    parser.add_argument("gif", type=Path)
    parser.add_argument("--end", type=float, help="leave out everything after this second")
    parser.add_argument("--size", type=int, default=480, help="pixels (%(default)s)")
    parser.add_argument("--angle", type=float, default=40, help="0 is the front, 90 its left side (%(default)s)")
    parser.add_argument("--distance", type=float, default=2.8, help="of the camera, in meters (%(default)s)")
    args = parser.parse_args()
    motions = [load_motion(motion) for motion in args.motions]
    if len(motions) > 2 or len({(motion.fps, len(motion.qpos)) for motion in motions}) > 1:
        parser.error("it takes one motion, or two that are equally long")
    if args.end:
        motions = [motion._replace(qpos=motion.qpos[: round(args.end * motion.fps) + 1]) for motion in motions]
    save(film(motions, args.size, args.angle, args.distance), args.gif)


if __name__ == "__main__":
    main()
