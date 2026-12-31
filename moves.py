# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Cut recordings of a martial artist into moves that can follow each other in any order.

    uv run moves.py recordings --sequences 40

Every move starts and ends in the same guard. This writes moves/frontkick.csv and so on, and sequences/00.csv to 39.csv
with the moves in a random order. A policy that trains on all of them can go from any move to any other.
"""

import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np

from check import run_checks
from convert import cut, retime, save, with_real_jumps
from g1 import JOINTS, Motion, load_motion, turned
from routine import change, ease, go_on_from

STILL = 0.6  # rad/s, no joint is faster while the robot waits
MARGIN = 0.1  # seconds that stay before and after the movement
SHORTEST = 0.2  # seconds between the guard and a move, if their poses are nearly the same
PAUSE = 0.5  # seconds at most between two moves of a sequence
MOST = 30  # degrees, how far a move of a sequence turns to one side at most when it begins
TURN = 0.4  # seconds for that


class Cut(NamedTuple):
    """A part of a recording, in seconds of the file."""

    file: str
    start: float = 0
    end: float | None = None
    speed: float = 1
    mirrored: bool = False  # recorded with the other foot in front


GUARD = Cut("D8", 0, 3.2)  # its last pose
MOVES = {
    "bounce": Cut("E8", 0.3, 4.5),
    "stepin": Cut("E3", 0.4, 1.45),
    "stepinfast": Cut("E3", 0.4, 1.45, speed=2.5),  # 0.58 m/s, or nobody who walks away is ever reached
    "stepback": Cut("E5", 5.1, 6.2),
    "stepleft": Cut("E9", 0, 2),
    "stepright": Cut("E10"),
    "blocklefthigh": Cut("E11"),
    "blockleftlow": Cut("E12", 3),
    "blockrighthigh": Cut("E13"),
    "blockrightlow": Cut("E14"),
    "blockleftmiddle": Cut("E15"),
    "blockrightmiddle": Cut("E16"),
    "blockhigh": Cut("E17"),
    "blocklow": Cut("E18"),
    "leanleft": Cut("E19"),
    "leanright": Cut("E20"),
    "duckleft": Cut("E21"),
    "duckright": Cut("E22"),
    "frontkick": Cut("G3", speed=0.74),  # these three are too fast for the robot at full speed
    "backkick": Cut("G5"),
    "axekick": Cut("G6", speed=0.85),
    "pushkick": Cut("G18"),
    "pushkick2": Cut("G17", 1.6, mirrored=True),
    "crescentkick": Cut("G13", speed=0.9, mirrored=True),
}

# In a mirror, left and right change places, and rolling and turning change their direction
SWAP = {"left": "right", "right": "left"}
OTHER_SIDE = [JOINTS.index("_".join(SWAP.get(word, word) for word in name.split("_"))) for name in JOINTS]
DIRECTION = [-1 if "roll" in name or "yaw" in name else 1 for name in JOINTS]


def mirror(motion):
    qpos = motion.qpos * [1, -1, 1, 1, -1, 1, -1, *DIRECTION]
    qpos[:, 7:] = qpos[:, 7:][:, OTHER_SIDE]
    return Motion(motion.fps, qpos)


def without_waiting(motion):
    """Cut off the beginning and the end, in which nothing moves."""
    speed = np.abs(np.diff(motion.qpos[:, 7:], axis=0)).max(axis=1) * motion.fps
    first, *_, last = np.flatnonzero(speed > STILL)
    margin = round(MARGIN * motion.fps)
    return Motion(motion.fps, motion.qpos[max(first - margin, 0) : last + 2 + margin])


def from_guard_to_guard(move, guard):
    """The move with the way from the guard before it and the way back after it."""
    move = go_on_from(guard, move)
    end = go_on_from(move.qpos[-1], Motion(move.fps, guard[None])).qpos
    before, after = change(guard, move.qpos[0], SHORTEST), change(move.qpos[-1], end[0], SHORTEST)
    return Motion(move.fps, np.vstack([guard, before, move.qpos, after, end]))


def with_turn(move, angle):
    """The same move, but while it begins, the robot turns by this angle (in radians) around where it stands."""
    done = ease(np.clip(np.arange(len(move.qpos)) / (TURN * move.fps), 0, 1))
    qpos, start = move.qpos.copy(), move.qpos[0, :2]
    qpos[:, :2] -= start
    qpos = np.vstack([turned(pose[None], angle * part) for pose, part in zip(qpos, done, strict=True)])
    qpos[:, :2] += start
    return Motion(move.fps, qpos)


def sequence(moves, seconds, random):
    """Moves in a random order, each with a turn to one side and short pauses between them, until it is this long."""
    names, fps = list(moves), next(iter(moves.values())).fps
    qpos = moves[names[0]].qpos[:1]
    while len(qpos) <= seconds * fps:
        move = go_on_from(qpos[-1], moves[random.choice(names)])
        move = with_turn(move, np.radians(random.uniform(-MOST, MOST)))
        wait = np.tile(qpos[-1], (random.integers(round(PAUSE * fps) + 1), 1))
        qpos = np.vstack([qpos, wait, move.qpos[1:]])
    return Motion(fps, qpos)


def prepare(folder, part):
    """A part of a recording at its own speed, standing on the floor."""
    motion = cut(load_motion(folder / f"{part.file}.npy"), part.start, part.end)
    motion = without_waiting(mirror(motion) if part.mirrored else motion)
    motion = retime(motion.qpos, np.arange(len(motion.qpos)) / (motion.fps * part.speed))
    return with_real_jumps(motion, [])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("recordings", type=Path, help="the folder with the .npy files")
    parser.add_argument("--sequences", type=int, default=40, help="how many (%(default)s)")
    parser.add_argument("--seconds", type=float, default=15, help="for each sequence (%(default)s)")
    args = parser.parse_args()
    guard = prepare(args.recordings, GUARD).qpos[-1]
    for folder in ("moves", "sequences"):
        Path(folder).mkdir(exist_ok=True)

    moves = {}
    for name, part in MOVES.items():
        moves[name] = from_guard_to_guard(prepare(args.recordings, part), guard)
        save(moves[name], f"moves/{name}.csv")
        checks = run_checks(moves[name])
        bad = [f"{check} {value:.0f} {unit}" for check, limit, unit, value, *_ in checks if not value <= limit]
        print(f"{name:<18}{moves[name].seconds:>4.1f} s  {'LOOK: ' + ', '.join(bad) if bad else 'ok'}")
    for number in range(args.sequences):
        save(sequence(moves, args.seconds, np.random.default_rng(number)), f"sequences/{number:02d}.csv")
    print(f"{len(moves)} moves, and {args.sequences} sequences of them")


if __name__ == "__main__":
    main()
