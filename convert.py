# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Turn a motion saved by GMR into a file Isaac Lab can train on.

    uv run convert.py kick.pkl kick.csv
    uv run convert.py kick.pkl kick.csv --start 1.5 --end 6
    uv run convert.py kick.pkl kick.csv --start 1.5 --end 6 --jumps 1.73-2.37
    uv run convert.py kick.pkl kick.csv --speed 0.7

It keeps the seconds you ask for, starts the clip at the origin, and lowers or raises it so that the feet
stand on the floor.

A video shows how a body moves, but not well how high it is. The feet drift off the floor or into it, and jumps
float or drop too fast. --jumps fixes both. Convert the clip without it first. Then check.py lists the moments with
both feet in the air. Convert it again, and give those that are jumps to --jumps. In every other moment the lower
foot then stands on the floor. In a jump the body rises and falls as gravity makes it. A jump keeps its time in the
air, unless the body would have to rise more than 36 cm. That is how high the jump that comes already trained goes.
Then it gets shorter. For a clip without any jump, write --jumps with nothing after it.

Every column carries its joint's name. Without names, Isaac Lab goes by order, and joints in the wrong
order load without an error.
"""

import argparse

import numpy as np

from g1 import ROOT_COLUMNS, Motion, center_heights, load_model, load_motion, poses, sole_heights

FPS = 30  # Isaac Lab takes every .csv for 30 frames per second
GRAVITY = 9.81
HIGHEST_JUMP_M = 0.36  # how far the body may rise. The jump that comes already trained gets this far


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


def retime(motion, when):
    """The same motion with each frame at a new second, and with the frame rate Isaac Lab expects."""
    now = np.arange(0, when[-1] + 1e-9, 1 / FPS)

    def at(values):
        return np.stack([np.interp(now, when, column) for column in values.T], axis=1)

    # the same direction can be written as q or as -q, and going from one to the other would spin the robot
    same_side = np.where(np.sum(motion.root_quat[1:] * motion.root_quat[:-1], axis=1) < 0, -1, 1)
    quat = at(motion.root_quat * np.cumprod([1, *same_side])[:, None])
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return Motion(FPS, at(motion.root_pos), quat, at(motion.joints), motion.joint_names)


def played_at(motion, speed):
    return retime(motion, np.arange(len(motion)) / (motion.fps * speed))


def with_real_jumps(motion, model, jumps):
    """Put the lower foot on the floor in every frame but the jumps, and let gravity shape those.

    Each jump is a pair of seconds: the last one with a foot on the floor, and the next one.
    """
    qpos = poses(motion, model)
    lower_foot, center = sole_heights(qpos, model).min(axis=1), center_heights(qpos, model)
    too_high = lower_foot.copy()  # by how much to lower the robot in each frame
    when = np.arange(len(motion)) / motion.fps
    longest = np.sqrt(8 * HIGHEST_JUMP_M / GRAVITY)  # seconds in the air
    for up, down in sorted(jumps):
        first, last = round(up * motion.fps), round(down * motion.fps)
        if not 0 <= first < last < len(motion):
            raise SystemExit(
                f"The jump {up:g}-{down:g} is not in the clip, which is {motion.seconds:.2f} s long"
            )
        if (shorter := down - up - longest) > 0:
            when[first:last] = np.linspace(when[first], when[last] - shorter, last - first, endpoint=False)
            when[last:] -= shorter
            print(
                f"The jump at {up:g} s takes {longest:.2f} s instead of {down - up:.2f}, or it would be too high"
            )
        seconds = when[first : last + 1] - when[first]
        takeoff, landing = (center[frame] - lower_foot[frame] for frame in (first, last))
        path = takeoff + (landing - takeoff) * seconds / seconds[-1]
        path += GRAVITY * seconds * (seconds[-1] - seconds) / 2
        too_high[first : last + 1] = center[first : last + 1] - path
    root_pos = motion.root_pos - np.outer(too_high, [0, 0, 1])
    return retime(Motion(motion.fps, root_pos, motion.root_quat, motion.joints, motion.joint_names), when)


def save(motion, path):
    rows = np.hstack([motion.root_pos, motion.root_quat, motion.joints])
    header = ",".join(ROOT_COLUMNS + motion.joint_names)
    np.savetxt(path, rows, delimiter=",", fmt="%.6f", header=header, comments="")


def jump(text):
    up, down = map(float, text.split("-"))
    return up, down


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("motion", help="the .pkl file GMR saved. A .csv or .npz works too")
    parser.add_argument("csv", help="the file to write")
    parser.add_argument("--start", type=float, default=0, help="first second to keep")
    parser.add_argument("--end", type=float, help="last second to keep")
    parser.add_argument(
        "--jumps",
        type=jump,
        nargs="*",
        metavar="FROM-TO",
        help="when both feet are in the air, as check.py lists it",
    )
    parser.add_argument("--speed", type=float, default=1, help="0.7 plays it at 70%% of its speed")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed has to be more than 0")

    model = load_model()
    motion = cut(load_motion(args.motion, model), args.start, args.end)
    motion = on_the_floor(played_at(motion, args.speed), model)
    if args.jumps is not None:
        motion = with_real_jumps(motion, model, args.jumps)
    save(motion, args.csv)
    print(
        f"{args.csv}: {motion.seconds:.1f} s, {len(motion)} frames. Look at it next: uv run check.py {args.csv}"
    )


if __name__ == "__main__":
    main()
