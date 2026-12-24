# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Turn a motion saved by GMR into a file Isaac Lab can train on.

    uv run convert.py kick.pkl kick.csv
    uv run convert.py kick.pkl kick.csv --start 1.5 --end 6 --jumps 3.23-3.87
    uv run convert.py kick.pkl kick.csv --start 1.5 --end 6 --jumps 3.23-3.87 --speed 0.7

It keeps the seconds you ask for, starts the clip at the origin, and lowers or raises it so that the feet
stand on the floor. All times are those of the file it reads, so of the video, also with --start and --speed.

A video shows how a body moves, but not well how high it is. The feet drift off the floor or into it, and jumps
float or drop too fast. --jumps fixes both. Give it every moment in the air, from the last second with a foot on the
floor to the first with a foot back. For a clip without a jump, write --jumps with nothing after it. In all other
moments the lower foot then stands on the floor. In a jump the body rises and falls as gravity makes it. With a slower
--speed a jump takes longer, so it gets higher too. If the body would have to rise more than 36 cm, the jump gets
shorter. That is how high the jump that comes already trained goes.

If both feet are in the air at another moment too, it says so, in case that is a jump you forgot. Read its times off the
video. The ones it prints come from the recording, which is often wrong about that.

Every column carries its joint's name. Without names, Isaac Lab goes by order, and joints in the wrong
order load without an error.
"""

import argparse
from typing import NamedTuple

import numpy as np

from g1 import ROOT_COLUMNS, Motion, center_heights, load_model, load_motion, poses, sole_heights

FPS = 30  # Isaac Lab takes every .csv for 30 frames per second
GRAVITY = 9.81
HIGHEST_JUMP_M = 0.36  # how far the body may rise. The jump that comes already trained gets this far
LONGEST_JUMP_S = (8 * HIGHEST_JUMP_M / GRAVITY) ** 0.5  # 0.54 s in the air make it rise that far
# What counts as another moment in the air: both feet are more than 3 cm up, and at some point 10 cm or more. The 0.2 s
# around a jump don't count, because a recording often starts to rise too early and is still too high after the landing
OFF_THE_FLOOR_M, CLEARLY_UP_M, AROUND_A_JUMP_S = 0.03, 0.1, 0.2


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


def in_frames(jumps, start, speed, length):
    """The jumps as frames of a clip with this start, speed and length, instead of seconds of the video."""
    pairs, landed = [], 0
    for up, down in sorted(jumps):
        first, last = (round((second - start) / speed * FPS) for second in (up, down))
        if not landed <= first < last < length:
            raise SystemExit(f"The jump {up:g}-{down:g} is not in the clip, or overlaps another one")
        if (last - first) / FPS > LONGEST_JUMP_S:
            print(
                f"The jump {up:g}-{down:g} takes {LONGEST_JUMP_S:.2f} s instead of {(last - first) / FPS:.2f}, "
                f"or the body would have to rise more than {100 * HIGHEST_JUMP_M:.0f} cm"
            )
        pairs.append((first, last))
        landed = last
    return pairs


class Flight(NamedTuple):
    """A moment with both feet in the air."""

    first: int  # the last frame with a foot on the floor
    last: int  # the next one
    rise: float  # how far the body rises in between, in meters
    gravity: float  # how far gravity makes it rise in that time


def other_jumps(motion, model, jumps):
    """The moments apart from these jumps in which both feet are in the air."""
    qpos = poses(motion, model)
    lower_foot, center = sole_heights(qpos, model).min(axis=1), center_heights(qpos, model)
    around = round(AROUND_A_JUMP_S * motion.fps)
    for first, last in jumps:
        lower_foot[max(first - around, 0) : last + around + 1] = 0
    changes = np.flatnonzero(np.diff(lower_foot > OFF_THE_FLOOR_M, prepend=False, append=False))
    flights = []
    for up, down in zip(changes[::2], changes[1::2], strict=True):
        if lower_foot[up:down].max() >= CLEARLY_UP_M:
            first, last = max(up - 1, 0), min(down, len(motion) - 1)
            path = center[first : last + 1]
            rise = (path - np.linspace(path[0], path[-1], len(path))).max()
            flights.append(Flight(first, last, rise, GRAVITY * ((last - first) / motion.fps) ** 2 / 8))
    return flights


def with_real_jumps(motion, model, jumps):
    """Put the lower foot on the floor in every frame but the jumps, and let gravity shape those.

    Each jump is a pair of frames: the last one with a foot on the floor, and the next one.
    """
    qpos = poses(motion, model)
    lower_foot, center = sole_heights(qpos, model).min(axis=1), center_heights(qpos, model)
    too_high = lower_foot.copy()  # by how much to lower the robot in each frame
    when = np.arange(len(motion)) / motion.fps
    for first, last in jumps:
        if (shorter := (last - first) / motion.fps - LONGEST_JUMP_S) > 0:
            when[first:last] = np.linspace(when[first], when[last] - shorter, last - first, endpoint=False)
            when[last:] -= shorter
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
        action="extend",
        metavar="FROM-TO",
        help="every moment with both feet in the air. Puts a foot on the floor in all others",
    )
    parser.add_argument("--speed", type=float, default=1, help="0.7 plays it at 70%% of its speed")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed has to be more than 0")

    model = load_model()
    motion = cut(load_motion(args.motion, model), args.start, args.end)
    motion = on_the_floor(played_at(motion, args.speed), model)
    jumps = in_frames(args.jumps or [], args.start, args.speed, len(motion))
    for flight in other_jumps(motion, model, jumps):
        up, down = (args.start + frame / FPS * args.speed for frame in (flight.first, flight.last))
        print(
            f"Both feet are in the air at {up:.2f}-{down:.2f} s, and the body rises {100 * flight.rise:.0f} cm. "
            f"Gravity would make it {100 * flight.gravity:.0f}. "
            "If that is a jump, read its times off the video and add them to --jumps"
        )
    if args.jumps is not None:
        motion = with_real_jumps(motion, model, jumps)
    save(motion, args.csv)
    print(
        f"{args.csv}: {motion.seconds:.1f} s, {len(motion)} frames. Look at it next: uv run check.py {args.csv}"
    )


if __name__ == "__main__":
    main()
