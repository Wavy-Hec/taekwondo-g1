# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Look for problems in a motion before spending a night training on it.

    uv run check.py kick.csv
    uv run check.py kick.csv --show     # watch it on the robot
    uv run check.py g1_spinkick.npz     # Isaac Lab's own clips work too

LOOK marks what is over its limit. This plays the motion back without physics,
so passing doesn't mean the robot can do it. It means the recording isn't
broken.
"""

import argparse
import itertools
import time

import numpy as np

from g1 import FEET, JOINTS, MODEL, foot_height, load_motion, play

HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
LATE = 0.04  # seconds. The feet of the jump that comes already trained are 0.02 to 0.04 s late


def top_speed(joint):
    """Of the joint's motor in rad/s, from Isaac Lab's G1 (motion_tracking/config/g1/env_cfg.py)."""
    if "hip_roll" in joint or "knee" in joint:
        return 20
    if "hip" in joint or "waist_yaw" in joint:
        return 32
    if "wrist_pitch" in joint or "wrist_yaw" in joint:
        return 22
    return 37


def body_heights(motion, bodies):
    return np.array([[data.body(body).xpos[2] for body in bodies] for data in play(motion)])


def worst(table, fps, parts=("",)):
    """The highest value in a table of frames x parts of the robot, its second, and its part."""
    table = table.reshape(len(table), -1)
    frame, part = np.unravel_index(table.argmax(), table.shape)
    return table[frame, part], frame / fps, parts[part]


def deepest_overlap(motion):
    """How far two parts of the robot get into each other, in cm, the second, and the parts."""
    deepest = (0, 0, "")
    for frame, data in enumerate(play(motion)):
        for contact in data.contact:
            if -100 * contact.dist > deepest[0]:
                parts = [MODEL.body(MODEL.geom_bodyid[geom]).name for geom in contact.geom]
                deepest = (-100 * contact.dist, frame / motion.fps, " and ".join(parts))
    return deepest


def run_checks(motion):
    """What is checked, its limit and unit, and the worst value in the motion with its second and part."""
    fps, joints = motion.fps, motion.qpos[:, 7:]
    low, high = MODEL.jnt_range[1:].T
    past_range = np.degrees(np.maximum(low - joints, joints - high)).clip(0)
    motors = 100 * np.abs(np.diff(joints, axis=0)) * fps / [top_speed(joint) for joint in JOINTS]
    body = np.linalg.norm(np.diff(motion.qpos[:, :3], axis=0), axis=1) * fps
    limbs = 100 * np.abs(np.diff(body_heights(motion, FEET + HANDS), axis=0)) * fps * LATE
    return [
        ("foot in the floor", 5, "cm", *worst(100 * np.abs(foot_height(motion).clip(max=0)), fps)),
        ("joint past its range", 30, "°", *worst(past_range, fps, JOINTS)),
        ("motor speed", 100, "%", *worst(motors, fps, JOINTS)),
        ("body speed", 4, "m/s", *worst(body, fps)),
        (f"{LATE} s late", 25, "cm", *worst(limbs, fps, FEET + HANDS)),
        ("parts overlap", 3, "cm", *deepest_overlap(motion)),
    ]


def show(motion):
    import mujoco.viewer  # only here, because it needs a screen

    data = mujoco.MjData(MODEL)
    with mujoco.viewer.launch_passive(MODEL, data) as viewer:
        for qpos in itertools.cycle(motion.qpos):
            if not viewer.is_running():
                return
            data.qpos[:] = qpos
            mujoco.mj_forward(MODEL, data)
            viewer.sync()
            time.sleep(1 / motion.fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion", help="a .csv from convert.py, a .pkl from GMR or a .npz from Isaac Lab")
    parser.add_argument("--show", action="store_true", help="play it on the robot in a window")
    args = parser.parse_args()

    motion = load_motion(args.motion)
    height, second, side = worst(body_heights(motion, FEET), motion.fps, ("left", "right"))
    print(f"{args.motion}: {motion.seconds:.1f} s, highest foot {height:.2f} m, {side}, at {second:.1f} s\n")
    print("                               worst  limit         at")
    checks = run_checks(motion)
    for name, limit, unit, value, second, part in checks:
        mark = "ok" if value <= limit else "LOOK"
        print(f"  {mark:<6}{name:<22}{value:>6.1f} {limit:>6} {unit:<4}{second:>5.1f} s  {part}")
    if args.show:
        show(motion)
    if not all(value <= limit for _, limit, _, value, *_ in checks):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
