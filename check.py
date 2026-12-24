# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Look for problems in a motion before spending a night training on it.

    uv run check.py kick.csv
    uv run check.py kick.csv --show     # watch it on the robot
    uv run check.py g1_spinkick.npz     # Isaac Lab's own clips work too

This plays the motion back without physics, so passing doesn't mean the robot can do it. It means the
recording isn't broken. Every number comes with its limit. All six of Isaac Lab's own G1 clips pass.

The times are seconds of this file, not of the video it was made from. render.py draws a GIF with the same clock.
"""

import argparse
import re
import time

import mujoco
import numpy as np

from g1 import FEET, load_model, load_motion, poses, sole_heights

HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
LONGEST_S = 60.0  # score.py and replay.py stop a second later
PRACTICE_S = 10.0  # training ends one here (episode_length_s), and practices longer motions in parts
DEEPEST_FOOT_M = -0.05
MOST_PAST_RANGE_DEG = 30
FASTEST_BODY_M_S = 4.0
DEEPEST_CONTACT_M = 0.03
WORST_OFF_M = 0.25  # training ends a try when a hand or foot is this much too high or too low (ee_body_pos)
LATE_S = 0.04  # the jump that comes already trained has its feet 0.02 to 0.04 s behind the motion

# the motors' top speeds in rad/s, from Isaac Lab's G1 (motion_tracking/config/g1/env_cfg.py)
TOP_SPEED = {
    r".*_(hip_roll|knee)_joint": 20.0,
    r"(.*_hip_(pitch|yaw)|waist_yaw)_joint": 32.0,
    r".*_wrist_(pitch|yaw)_joint": 22.0,
    r".*": 37.0,
}


def top_speed(joint):
    return next(speed for pattern, speed in TOP_SPEED.items() if re.fullmatch(pattern, joint))


def check_length(motion):
    text = f"{motion.seconds:.1f} s"
    if motion.seconds > PRACTICE_S:
        text += f", which training practices in parts of up to {PRACTICE_S:.0f} s"
    return motion.seconds <= LONGEST_S, f"{text} (limit {LONGEST_S:.0f} s)"


def check_floor(motion, qpos, model):
    heights = sole_heights(qpos, model)
    lowest = heights.min()
    frame = heights.min(axis=1).argmin()
    text = f"lowest point of a foot is {100 * lowest:+.1f} cm, at {frame / motion.fps:.1f} s"
    return lowest >= DEEPEST_FOOT_M, f"{text} (limit {100 * DEEPEST_FOOT_M:.0f} cm)"


def check_range(motion, model):
    past = np.zeros_like(motion.joints)
    for column, name in enumerate(motion.joint_names):
        low, high = model.joint(name).range
        past[:, column] = np.maximum(motion.joints[:, column] - high, low - motion.joints[:, column])
    frame, column = np.unravel_index(past.argmax(), past.shape)
    worst = np.degrees(past.max())
    if worst <= 0:
        return True, "every joint stays inside its range"
    name = motion.joint_names[column].removesuffix("_joint")
    text = f"{name} goes {worst:.0f}° past its range, at {frame / motion.fps:.1f} s"
    return worst <= MOST_PAST_RANGE_DEG, f"{text} (limit {MOST_PAST_RANGE_DEG}°)"


def check_speed(motion):
    speeds = np.abs(np.diff(motion.joints, axis=0)) * motion.fps
    share = speeds / [top_speed(name) for name in motion.joint_names]
    frame, column = np.unravel_index(share.argmax(), share.shape)
    name = motion.joint_names[column].removesuffix("_joint")
    text = f"{name} reaches {100 * share.max():.0f}% of its motor's top speed, at {frame / motion.fps:.1f} s"
    return share.max() <= 1, f"{text} (limit 100%)"


def check_body(motion):
    speeds = np.linalg.norm(np.diff(motion.root_pos, axis=0), axis=1) * motion.fps
    text = f"moves at up to {speeds.max():.1f} m/s, at {speeds.argmax() / motion.fps:.1f} s"
    return speeds.max() <= FASTEST_BODY_M_S, f"{text} (limit {FASTEST_BODY_M_S:.0f} m/s)"


def check_contact(motion, qpos, model):
    data = mujoco.MjData(model)
    deepest, where, pair = 0.0, 0, ""
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        for contact in data.contact[: data.ncon]:
            bodies = [model.body(model.geom_bodyid[geom]).name for geom in contact.geom]
            if "world" not in bodies and -contact.dist > deepest:
                deepest, where, pair = -contact.dist, frame, " and ".join(bodies)
    if not deepest:
        return True, "no part of the robot goes through another"
    text = f"{pair.replace('_link', '')} overlap by {100 * deepest:.1f} cm, at {where / motion.fps:.1f} s"
    return deepest <= DEEPEST_CONTACT_M, f"{text} (limit {100 * DEEPEST_CONTACT_M:.0f} cm)"


def body_heights(bodies, qpos, model):
    data = mujoco.MjData(model)
    heights = np.zeros((len(qpos), len(bodies)))
    for frame, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_kinematics(model, data)
        heights[frame] = [data.body(body).xpos[2] for body in bodies]
    return heights


def check_late(motion, qpos, model):
    """How far off a hand or foot is when the robot does everything right, but a moment too late."""
    off = np.abs(np.diff(body_heights(FEET + HANDS, qpos, model), axis=0)) * motion.fps * LATE_S
    frame, body = np.unravel_index(off.argmax(), off.shape)
    name = (FEET + HANDS)[body].replace("_ankle_roll_link", " foot").replace("_wrist_yaw_link", " hand")
    text = f"{LATE_S} s late, the {name} is {100 * off.max():.0f} cm off, at {frame / motion.fps:.1f} s"
    return off.max() <= WORST_OFF_M, f"{text} (training ends a try at {100 * WORST_OFF_M:.0f} cm)"


def highest_foot(motion, qpos, model):
    """How high the ankle of the higher foot gets, the way score.py measures a kick."""
    heights = body_heights(FEET, qpos, model)
    frame, side = np.unravel_index(heights.argmax(), heights.shape)
    return f"{heights.max():.2f} m, {('left', 'right')[side]}, at {frame / motion.fps:.1f} s"


def show(motion, qpos, model):
    import mujoco.viewer

    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for pose in qpos:
                data.qpos[:] = pose
                mujoco.mj_kinematics(model, data)
                viewer.sync()
                time.sleep(1 / motion.fps)
                if not viewer.is_running():
                    return


def run_checks(motion, model):
    qpos = poses(motion, model)
    return {
        "length": check_length(motion),
        "floor": check_floor(motion, qpos, model),
        "joint range": check_range(motion, model),
        "joint speed": check_speed(motion),
        "body speed": check_body(motion),
        "hands and feet": check_late(motion, qpos, model),
        "self-contact": check_contact(motion, qpos, model),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("motion", help="a .csv from convert.py, a .pkl from GMR or a .npz from Isaac Lab")
    parser.add_argument("--show", action="store_true", help="play it on the robot in a window")
    args = parser.parse_args()

    model = load_model()
    motion = load_motion(args.motion, model)
    results = run_checks(motion, model)
    print(f"{args.motion}: highest foot {highest_foot(motion, poses(motion, model), model)}")
    for name, (passed, text) in results.items():
        print(f"  {'ok  ' if passed else 'LOOK'}  {name:<14} {text}")
    if args.show:
        show(motion, poses(motion, model), model)
    if not all(passed for passed, _ in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
