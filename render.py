# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pillow"]
# ///
"""Draw motions on the G1 as GIFs. It needs neither Isaac Lab nor a graphics card.

    uv run render.py kick.csv                                 # what the robot is asked to do
    uv run render.py results/spinkick/model_5000.npz          # what a checkpoint does (from replay.py)
    uv run render.py results/spinkick/model_*.npz --together results/spinkick/progress.gif

In a checkpoint's GIF the see-through blue robot is the recording it tries to follow. Each GIF is saved next to its
file, or with --together all of them play side by side in one GIF. They play at real speed, and the last picture stays
for 1.5 seconds.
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

from g1 import MODEL, Motion, load_model, load_motion, poses

FPS = 25  # GIFs count time in 1/100 s, so 25 plays at exactly the right speed and 30 can't
LAST_FRAME_MS = 1500  # how long the end stays on screen before it starts over
COLORS = 64  # fewer colors, smaller file
ACROSS, GAP = 4, 4  # with --together: pictures per row, and the pixels between them

BLACK, RED, ORANGE, GREEN = (40, 40, 40), (200, 30, 30), (200, 110, 0), (20, 130, 60)
WALL, FLOOR, GHOST = (0.98, 0.98, 0.98), (0.93, 0.93, 0.93, 1), (0.1, 0.45, 1.0, 0.25)


class Take:
    """One thing to draw: a motion, and for a checkpoint also the recording it followed and how it went."""

    def __init__(self, path, model):
        motion = load_motion(path, model)
        self.fps, self.seconds = motion.fps, motion.seconds
        self.robot, self.recording = poses(motion, model), None
        self.title, self.lost_at = Path(path).stem, None
        data = np.load(path) if Path(path).suffix == ".npz" else {}
        if "motion_joint_pos" in data:
            quat = data["motion_body_quat_w"][:, 0][:, [1, 2, 3, 0]]  # stored as w x y z
            recording = Motion(
                motion.fps,
                data["motion_body_pos_w"][:, 0],
                quat,
                data["motion_joint_pos"],
                motion.joint_names,
            )
            self.recording = poses(recording, model)
            self.title = f"{int(data['iteration']):,} iterations"
            self.lost_at = float(data["lost_at"])
            self.off_at = float(data.get("off_at", -1))  # older replays don't say

    def status(self, seconds):
        """The line under the title: a clock for a plain motion, and for a try how it went once that is clear."""
        if self.lost_at is None:
            return f"{seconds:.2f} s", BLACK
        if 0 <= self.lost_at <= seconds:
            return f"lost it at {self.lost_at:.1f} s", RED
        if 0 <= self.off_at <= seconds:
            return f"hand or foot off at {self.off_at:.1f} s", ORANGE
        return ("finished", GREEN) if seconds >= self.seconds else None


def load(paths, model):
    """A take for every file. Between different runs, the run's name says more than the number of iterations."""
    takes = [Take(path, model) for path in paths]
    tries = {path: take for path, take in zip(paths, takes, strict=True) if take.recording is not None}
    if len({path.parent for path in tries}) > 1:
        for path, take in tries.items():
            take.title = path.parent.name
    return takes


class Stage:
    """The G1 and its ghost on an empty floor, with a camera that stands still."""

    def __init__(self, size):
        spec = mujoco.MjSpec()
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST  # the G1's own, or MuJoCo warns
        spec.visual.global_.offwidth = spec.visual.global_.offheight = size
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.4] * 3, [0.4] * 3
        spec.add_texture(
            type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=WALL,
            rgb2=WALL,
            width=64,
            height=64,
        )
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=FLOOR)
        for prefix in ("robot_", "ghost_"):
            robot = mujoco.MjSpec.from_file(str(MODEL))
            spec.attach(robot, prefix=prefix, frame=spec.worldbody.add_frame())
        spec.body("robot_pelvis").add_light(  # it moves along, because it only makes shadows up to 1.5 m away
            mode=mujoco.mjtCamLight.mjCAMLIGHT_TRACK,
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=[0, 0, 4],
            dir=[0, 0, -1],
            diffuse=[0.4] * 3,
        )
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, size, size)
        self.camera = mujoco.MjvCamera()

        bodies = [self.model.body(body).name for body in self.model.geom_bodyid]
        self.ghost = [geom for geom, body in enumerate(bodies) if body.startswith("ghost_")]
        self.model.geom_matid[self.ghost] = -1  # its own color instead of the robot's
        self.model.geom_rgba[self.ghost] = GHOST
        # only the robot casts a shadow. The floor's own would leave dark lines and dots on it
        self.model.geom_castshadow[:] = [body.startswith("robot_") for body in bodies]

    def aim(self, path, angle):
        """Stand far enough away to see the whole path. At angle 0 the robot starts out facing the camera."""
        low, high = path[:, :2].min(axis=0), path[:, :2].max(axis=0)
        w, x, y, z = path[0, 3:7]
        facing = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        self.camera.lookat[:] = [*(low + high) / 2, 0.8]
        self.camera.distance = 2.6 + np.linalg.norm(high - low)
        self.camera.azimuth = facing + 180 + angle
        self.camera.elevation = -10

    def picture(self, robot, recording):
        self.data.qpos[:] = [*robot, *(robot if recording is None else recording)]
        self.model.geom_rgba[self.ghost, 3] = 0 if recording is None else GHOST[3]
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)
        self.renderer.update_scene(self.data, self.camera)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_HAZE] = 0
        return Image.fromarray(self.renderer.render())


def moments(takes):
    """The seconds at which to take the pictures, from the start of the motion to the end of the longest one."""
    return [tick / FPS for tick in range(math.ceil(max(take.seconds for take in takes) * FPS) + 1)]


def draw(takes, size, angle):
    """Every frame of the GIF, with the takes side by side."""
    stage = Stage(size)
    title_font, status_font = ImageFont.load_default(size / 16), ImageFont.load_default(size / 18)
    columns, step = min(len(takes), ACROSS), size + GAP
    rows = -(-len(takes) // columns)
    frames = []
    for moment in moments(takes):
        frame = Image.new("RGB", (columns * step - GAP, rows * step - GAP), "white")
        for i, take in enumerate(takes):
            now = min(round(moment * take.fps), len(take.robot) - 1)
            stage.aim(take.robot if take.recording is None else take.recording, angle)
            picture = stage.picture(take.robot[now], None if take.recording is None else take.recording[now])
            pen = ImageDraw.Draw(picture)
            pen.text((size / 24, size / 30), take.title, BLACK, title_font)
            if status := take.status(now / take.fps):
                pen.text((size / 24, size / 9), *status, status_font)
            frame.paste(picture, (i % columns * step, i // columns * step))
        frames.append(frame)
    return frames


def save(frames, path):
    """Write the GIF with one set of colors for all of it, which keeps it small and stops it from flickering."""
    width, height = frames[0].size
    sample = Image.new("RGB", (width, 4 * height + 60))
    for i in range(4):
        sample.paste(frames[i * (len(frames) - 1) // 3], (0, i * height))
    for i, color in enumerate(
        (RED, ORANGE, GREEN)
    ):  # the words are too small to get a color of their own otherwise
        sample.paste(color, (0, 4 * height + 20 * i, width, 4 * height + 20 * (i + 1)))
    palette = sample.quantize(COLORS)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    durations = [1000 // FPS] * (len(frames) - 1) + [LAST_FRAME_MS]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print(f"{path}: {len(frames) / FPS:.1f} s, {path.stat().st_size / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("motions", nargs="+", type=Path, help=".npz files from replay.py, or any motion")
    parser.add_argument("--together", type=Path, metavar="GIF", help="put them side by side in this one GIF")
    parser.add_argument("--size", type=int, help="pixels per picture (480, or 256 with --together)")
    parser.add_argument(
        "--angle", type=float, default=40, help="where to look from: 0 is the front, 90 a side"
    )
    args = parser.parse_args()

    model = load_model()
    takes = load(args.motions, model)
    if args.together:
        save(draw(takes, args.size or 256, args.angle), args.together)
    else:
        for path, take in zip(args.motions, takes, strict=True):
            save(draw([take], args.size or 480, args.angle), path.with_suffix(".gif"))


if __name__ == "__main__":
    main()
