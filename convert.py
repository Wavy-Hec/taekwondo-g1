# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Turn a motion saved by GMR into a file Isaac Lab can train on.

    uv run convert.py kick.pkl kick.csv
    uv run convert.py kick.pkl kick.csv --start 1.5 --end 6 --jumps 3.23-3.87

All times are seconds of the video, also with --speed. With --jumps, gravity
shapes the jumps, and the lower foot stands on the floor the rest of the time. A
jump goes from the last picture with a foot on the floor to the first one with a
foot back. If there is none, write --jumps with nothing after it.
"""

import argparse

import numpy as np

from g1 import COLUMNS, Motion, foot_height, load_motion, play, turned

FPS = 30  # what Isaac Lab expects from a .csv
GRAVITY = 9.81
HIGHEST_JUMP = 0.36  # meters that the body may rise, as in the jump that comes already trained
LONGEST_JUMP = (8 * HIGHEST_JUMP / GRAVITY) ** 0.5  # 0.54 seconds in the air


def cut(motion, start, end):
    first = round(start * motion.fps)
    last = len(motion.qpos) if end is None else min(round(end * motion.fps) + 1, len(motion.qpos))
    if not 0 <= first < last - 1:
        raise SystemExit(f"--start and --end leave nothing: the clip is {motion.seconds:.1f} s long")
    return Motion(motion.fps, motion.qpos[first:last])


def retime(qpos, when):
    """Move every frame to a new second, and bring the motion to 30 frames per second."""
    qpos = qpos.copy()
    for frame in range(1, len(qpos)):
        # q and -q are the same direction, but on the way from one to the other the robot would spin
        if qpos[frame, 3:7] @ qpos[frame - 1, 3:7] < 0:
            qpos[frame, 3:7] *= -1
    now = np.arange(0, when[-1] + 1e-9, 1 / FPS)
    qpos = np.stack([np.interp(now, when, column) for column in qpos.T], axis=1)
    qpos[:, 3:7] /= np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
    return Motion(FPS, qpos)


def in_frames(jumps, start, speed, length):
    """The jumps as pairs of frames: the last one with a foot on the floor, and the first one with a foot back."""
    pairs, landed = [], 0
    for up, down in sorted(jumps):
        first, last = round((up - start) / speed * FPS), round((down - start) / speed * FPS)
        if not landed <= first < last < length:
            raise SystemExit(f"The jump {up:g}-{down:g} is not in the clip, or overlaps another one")
        if (last - first) / FPS > LONGEST_JUMP:
            limit = f"Otherwise the body would have to rise more than {100 * HIGHEST_JUMP:.0f} cm"
            print(f"The jump {up:g}-{down:g} is cut to {LONGEST_JUMP:.2f} s. {limit}")
        pairs.append((first, last))
        landed = last
    return pairs


def other_jumps(motion, jumps):
    """The other moments in which both feet are more than 3 cm off the floor, and at some point 10 cm."""
    height = foot_height(motion)
    for first, last in jumps:
        height[max(first - 6, 0) : last + 7] = 0  # 0.2 s around it, because a recording rises too early and lands late
    # where the feet get higher than 3 cm and where they come back, in pairs
    edges = np.flatnonzero(np.diff(height > 0.03, prepend=False, append=False)).reshape(-1, 2)
    return [(max(up - 1, 0), min(down, len(height) - 1)) for up, down in edges if height[up:down].max() >= 0.1]


def with_real_jumps(motion, jumps):
    """Put the lower foot on the floor in every frame but the jumps, and let gravity shape those."""
    center = np.array([data.subtree_com[0][2] for data in play(motion)])
    wanted = center - foot_height(motion)  # its height when the lower foot stands on the floor
    steps = np.full(len(center) - 1, 1 / FPS)  # seconds from each frame to the next
    for first, last in jumps:
        steps[first:last] = min(1 / FPS, LONGEST_JUMP / (last - first))
    when = np.append(0, np.cumsum(steps))
    for first, last in jumps:
        # a straight line from take-off to landing, plus the arc of a throw, g/2 * t * (T - t)
        air = when[first : last + 1] - when[first]
        line = np.linspace(wanted[first], wanted[last], len(air))
        wanted[first : last + 1] = line + GRAVITY / 2 * air * (air[-1] - air)
    qpos = motion.qpos.copy()
    qpos[:, 2] += wanted - center
    return retime(qpos, when)


def save(motion, path):
    """Isaac Lab wants the direction as x y z w, and finds the joints by the names in the first line."""
    order = [0, 1, 2, 4, 5, 6, 3, *range(7, len(COLUMNS))]
    header = ",".join(COLUMNS[i] for i in order)
    np.savetxt(path, motion.qpos[:, order], delimiter=",", fmt="%.6f", header=header, comments="")


def jump(text):
    up, down = map(float, text.split("-"))
    return up, down


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion", help="the .pkl file GMR saved. A .csv or .npz works too")
    parser.add_argument("csv", help="the file to write")
    parser.add_argument("--start", type=float, default=0, help="first second to keep")
    parser.add_argument("--end", type=float, help="last second to keep")
    parser.add_argument("--jumps", type=jump, nargs="*", action="extend", metavar="FROM-TO", help="all jumps, or none")
    parser.add_argument("--speed", type=float, default=1, help="0.7 plays it at 70%% of its speed")
    parser.add_argument("--ahead", type=float, default=0, help="the direction in the file that becomes ahead (degrees)")
    args = parser.parse_args()
    if args.speed <= 0:
        parser.error("--speed has to be more than 0")

    motion = cut(load_motion(args.motion), args.start, args.end)
    motion = retime(motion.qpos, np.arange(len(motion.qpos)) / (motion.fps * args.speed))
    # start at the origin, with the lower foot on the floor. The median, because of jumps and bad frames
    motion.qpos[:, :3] -= [*motion.qpos[0, :2], np.median(foot_height(motion))]
    motion = Motion(FPS, turned(motion.qpos, -np.radians(args.ahead)))

    jumps = in_frames(args.jumps or [], args.start, args.speed, len(motion.qpos))
    for first, last in other_jumps(motion, jumps):
        up, down = args.start + first / FPS * args.speed, args.start + last / FPS * args.speed
        advice = "If it's a jump, look up its times in the video and add them to --jumps"
        print(f"Both feet are in the air at {up:.2f}-{down:.2f} s. {advice}")
    if args.jumps is not None:
        motion = with_real_jumps(motion, jumps)
    save(motion, args.csv)
    print(f"{args.csv}: {motion.seconds:.1f} s. Look at it next: uv run check.py {args.csv}")


if __name__ == "__main__":
    main()
