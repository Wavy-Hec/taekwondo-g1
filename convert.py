# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Turn a motion saved by GMR into a file Isaac Lab can train on.

    uv run convert.py kick.pkl kick.csv
    uv run convert.py kick.pkl kick.csv --start 1.5 --end 6

It keeps the seconds you ask for, starts the clip at the origin, and lowers or raises it so that the feet
stand on the floor.

Every column carries its joint's name. Without names, Isaac Lab goes by order, and joints in the wrong
order load without an error.
"""

import argparse

import numpy as np

from g1 import ROOT_COLUMNS, Motion, load_model, load_motion, poses, sole_heights


def cut(motion, start, end):
    first = round(start * motion.fps)
    last = len(motion) if end is None else min(round(end * motion.fps) + 1, len(motion))
    if not 0 <= first < last - 1:
        raise SystemExit(f"--start and --end leave nothing: the clip is {motion.seconds:.1f} s long")
    keep = slice(first, last)
    return Motion(
        motion.fps, motion.root_pos[keep], motion.root_quat[keep], motion.joints[keep], motion.joint_names
    )


def on_the_floor(motion, model):
    """Start at the origin, with the lower foot on the floor for most of the clip."""
    lower_foot = sole_heights(poses(motion, model), model).min(axis=1)
    # the median, because the lower foot is in the air during jumps and a bad frame can sink it
    shift = np.array([*motion.root_pos[0, :2], np.median(lower_foot)])
    return Motion(motion.fps, motion.root_pos - shift, motion.root_quat, motion.joints, motion.joint_names)


def save(motion, path):
    if abs(motion.fps - 30) > 0.5:
        raise SystemExit(
            f"This clip runs at {motion.fps:g} fps. GMR saves 30, and Isaac Lab expects 30 from a CSV."
        )
    rows = np.hstack([motion.root_pos, motion.root_quat, motion.joints])
    header = ",".join(ROOT_COLUMNS + motion.joint_names)
    np.savetxt(path, rows, delimiter=",", fmt="%.6f", header=header, comments="")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("motion", help="the .pkl file GMR saved")
    parser.add_argument("csv", help="the file to write")
    parser.add_argument("--start", type=float, default=0, help="first second to keep")
    parser.add_argument("--end", type=float, help="last second to keep")
    args = parser.parse_args()

    model = load_model()
    motion = on_the_floor(cut(load_motion(args.motion, model), args.start, args.end), model)
    save(motion, args.csv)
    print(
        f"{args.csv}: {motion.seconds:.1f} s, {len(motion)} frames. Look at it next: uv run check.py {args.csv}"
    )


if __name__ == "__main__":
    main()
