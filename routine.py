# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Put several moves together into one routine.

    uv run routine.py bow kick.csv spinkick.csv bow backflip.csv --save routine.csv

"bow" is a bow that this script makes. Every other word is a motion. Each move
starts where the one before it ended and faces the same way, and in between the
robot gets a moment to change from one pose to the other.
"""

import argparse

import mujoco
import numpy as np

from convert import FPS, save
from g1 import FEET, JOINTS, MODEL, Motion, foot_height, load_motion

STAND = MODEL.key("stand").qpos
HIPS, ANKLES = (
    [7 + JOINTS.index(f"{side}_{joint}_pitch_joint") for side in ("left", "right")] for joint in ("hip", "ankle")
)
LEAN = 40  # degrees, how far the robot bows
DOWN, HELD = 1.0, 0.6  # seconds on the way down, the same again on the way up, and in between
FASTEST = 2.5  # rad/s, how fast a joint may turn between two moves, on average
SHORTEST = 0.4  # seconds between two moves, if their poses are nearly the same


def ease(part):
    """From 0 to 1, slow at both ends."""
    return 3 * part**2 - 2 * part**3


def feet_and_center(pose):
    """The middle between the feet, and the robot's center of mass."""
    data = mujoco.MjData(MODEL)
    data.qpos[:] = pose
    mujoco.mj_forward(MODEL, data)
    return np.mean([data.body(foot).xpos for foot in FEET], axis=0), data.subtree_com[0].copy()


def leaning(lean):
    """Standing on straight legs with the upper body this far forward, in radians.

    The hips go back at the same time, because the center of mass has to stay above the feet.
    """
    back = 0.0
    for _ in range(20):
        pose = STAND.copy()
        pose[3:7] = np.cos(lean / 2), 0, np.sin(lean / 2), 0
        pose[HIPS] -= lean + back
        pose[ANKLES] += back
        feet, center = feet_and_center(pose)
        back += center[0] - feet[0] - START_AHEAD  # a leg is about 0.7 m long, so this gets there in a few rounds
    pose[:3] += START_FEET - feet
    return pose


START_FEET, START_CENTER = feet_and_center(STAND)
START_AHEAD = START_CENTER[0] - START_FEET[0]  # how far ahead of its feet the center is when it stands


def bow():
    seconds = np.arange(0, 2 * DOWN + HELD + 1e-9, 1 / FPS)
    down = np.clip(np.minimum(seconds, seconds[-1] - seconds) / DOWN, 0, 1)
    return Motion(FPS, np.array([leaning(np.radians(LEAN) * part) for part in ease(down)]))


def heading(pose):
    """The direction the robot faces, as an angle around the vertical."""
    front = np.zeros(3)
    mujoco.mju_rotVecQuat(front, np.array([1.0, 0, 0]), pose[3:7])
    return np.arctan2(front[1], front[0])


def go_on_from(last, move):
    """Turn and shift a move, so that it starts where the robot stands and faces the same way."""
    turn = heading(last) - heading(move.qpos[0])
    qpos, around = move.qpos.copy(), np.array([np.cos(turn / 2), 0, 0, np.sin(turn / 2)])
    x, y = (qpos[:, :2] - qpos[0, :2]).T
    qpos[:, 0] = last[0] + np.cos(turn) * x - np.sin(turn) * y
    qpos[:, 1] = last[1] + np.sin(turn) * x + np.cos(turn) * y
    for pose in qpos:
        mujoco.mju_mulQuat(pose[3:7], around, pose[3:7].copy())
    return Motion(move.fps, qpos)


def change(last, first):
    """The frames between two poses, without the poses themselves. The lower foot stays on the floor."""
    way = np.zeros(MODEL.nv)
    mujoco.mj_differentiatePos(MODEL, way, 1, last, first)
    frames = int(np.ceil(max(SHORTEST, np.abs(way[6:]).max() / FASTEST) * FPS))
    poses = np.tile(last, (frames - 1, 1))
    for pose, part in zip(poses, ease(np.arange(1, frames) / frames), strict=True):
        mujoco.mj_integratePos(MODEL, pose, way, part)
    poses[:, 2] -= foot_height(Motion(FPS, poses))
    return poses


def join(moves):
    parts = [moves[0].qpos]
    for move in moves[1:]:
        move = go_on_from(parts[-1][-1], move)
        parts += [change(parts[-1][-1], move.qpos[0]), move.qpos]
    return Motion(FPS, np.vstack(parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("moves", nargs="+", help='"bow", or a .csv file from convert.py')
    parser.add_argument("--save", required=True, metavar="CSV", help="the file to write")
    args = parser.parse_args()
    routine = join([bow() if move == "bow" else load_motion(move) for move in args.moves])
    save(routine, args.save)
    print(f"{args.save}: {routine.seconds:.1f} s. Look at it next: uv run check.py {args.save}")


if __name__ == "__main__":
    main()
