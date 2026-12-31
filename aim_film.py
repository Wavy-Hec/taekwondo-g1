# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pillow"]
# ///
"""Make a GIF of a robot that aims at its opponent, from a try that aim_score.py has saved with --film.

    uv run aim_film.py results/aim/try.npz docs/aim.gif

The opponent has no body, so it's drawn as a dummy: a trunk and a head on a pole. It lights up when a kick lands.
"""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from film import FADED, ORANGE, SCENE, pose_at, save
from g1 import MODEL, load_motion
from render import FPS

DUMMY = (120, 140, 175)
TRUNK, HEAD = (0.16, 0.65, 1.1), (0.10, 1.2)  # the same as in ghost.py, in m
GLOWS = 0.6  # s after a kick has landed
LAMP = (0.8, 1.2)  # m from the middle of the picture. It goes along with them


def add(scene, kind, size, place, color):
    shape = scene.geoms[scene.ngeom]
    paint = np.array([*(part / 255 for part in color), 1], np.float32)
    mujoco.mjv_initGeom(shape, kind, np.array(size), np.array(place), np.eye(3).ravel(), paint)
    scene.ngeom += 1


def draw_dummy(scene, place, color):
    (radius, low, high), (head, top) = TRUNK, HEAD
    add(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.02, low / 2, 0], [*place, low / 2], DUMMY)
    add(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, [radius, (high - low) / 2, 0], [*place, (high + low) / 2], color)
    add(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [head, 0, 0], [*place, top], color)


def film(path, size, angle, distance):
    motion, data = load_motion(path), np.load(path)
    opponent, landed = data["opponent"], data["landed"]
    hits = np.flatnonzero(landed & ~np.roll(landed, 1)) / motion.fps  # the seconds in which a kick lands
    robot = '<attach model="g1" body="pelvis" prefix="robot_"/>'
    model = mujoco.MjModel.from_xml_string(SCENE.replace("ROBOTS", robot))
    model.vis.global_.offwidth = model.vis.global_.offheight = 2 * size
    state, camera, pictures = mujoco.MjData(model), mujoco.MjvCamera(), []
    camera.azimuth, camera.elevation, camera.distance = angle, -12, distance
    model.light_dir[0] = (-0.15, -0.25, -0.95)
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = 0.4, 0.4
    where, font = motion.qpos[0, :2].astype(float), ImageFont.load_default(size / 22)
    with mujoco.Renderer(model, 2 * size, 2 * size) as renderer:
        for tick in range(int(motion.seconds * FPS)):
            second = tick / FPS
            there = opponent[round(second * motion.fps)]
            state.qpos[:] = pose_at(MODEL, motion, second)
            where += 0.05 * ((state.qpos[:2] + there) / 2 - where)  # the camera and the lamp follow both
            camera.lookat[:] = [*where, 0.75]
            model.light_pos[0, :2] = where + LAMP
            mujoco.mj_kinematics(model, state)
            mujoco.mj_camlight(model, state)
            renderer.update_scene(state, camera)
            glows = any(0 <= second - hit < GLOWS for hit in hits)
            draw_dummy(renderer.scene, there, ORANGE if glows else DUMMY)
            picture = Image.fromarray(renderer.render()).reduce(2)
            count, pen = int((hits <= second).sum()), ImageDraw.Draw(picture)
            pen.text((size / 24, size / 24), f"{count} landed", ORANGE if glows else FADED, font)
            pen.text((size * 23 / 24, size / 24), f"{second:.0f} s", FADED, font, anchor="ra")
            pictures.append(picture)
    return pictures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tried", type=Path, help="the .npz file")
    parser.add_argument("gif", type=Path)
    parser.add_argument("--size", type=int, default=480, help="pixels (%(default)s)")
    parser.add_argument("--angle", type=float, default=-60, help="where the camera looks (%(default)s)")
    parser.add_argument("--distance", type=float, default=3.6, help="of the camera, in meters (%(default)s)")
    args = parser.parse_args()
    save(film(args.tried, args.size, args.angle, args.distance), args.gif)


if __name__ == "__main__":
    main()
