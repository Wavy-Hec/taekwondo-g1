# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy"]
# ///
"""Put the moves of two robots on one clock: an attacker, and a defender who faces it.

    uv run drill.py --attacker 0=ready.csv 5=frontkick.csv --defender 0=ready.csv 5.1=stepback.csv --distance 1.2

5=frontkick.csv starts the front kick in second 5, from where the robot stands. Until then the robot waits in its last
pose, and just before, it changes into the first pose of the kick. "bow" is the bow from routine.py.

This writes attacker.csv and defender.csv, and says how close the two robots get.
"""

import argparse
import itertools
from typing import NamedTuple

import mujoco
import numpy as np

from convert import FPS, save
from g1 import MODEL_FILE, Motion, load_motion, turned
from routine import bow, change

BOTH = mujoco.MjModel.from_xml_string(f"""
<mujoco>
  <option integrator="implicitfast"/>
  <asset>
    <model name="g1" file="{MODEL_FILE}"/>
  </asset>
  <worldbody>
    <attach model="g1" body="pelvis" prefix="attacker's "/>
    <attach model="g1" body="pelvis" prefix="defender's "/>
  </worldbody>
</mujoco>
""")
FAR = 10.0  # m. MuJoCo doesn't look for gaps that are wider


class Gap(NamedTuple):
    meters: float
    second: float
    parts: str


def on_the_clock(moves):
    """One motion from pairs of a second and the move that starts then."""
    (second, move), *others = moves
    qpos = np.vstack([np.tile(move.qpos[0], (round(second * FPS), 1)), move.qpos])
    for second, move in others:
        last, start = qpos[-1], round(second * FPS)
        after = move.qpos.copy()
        after[:, :2] += last[:2] - after[0, :2]
        between = change(last, after[0])
        ready = len(qpos) + len(between)
        if start < ready:
            raise SystemExit(f"{second:g} s is too early. The robot is ready at {ready / FPS:.2f} s")
        qpos = np.vstack([qpos, np.tile(last, (start - ready, 1)), between, after])
    return Motion(FPS, qpos)


def facing(motion, distance):
    """The same motion from the other side: it starts this many meters ahead, and the robot looks back."""
    qpos = turned(motion.qpos, np.pi)
    qpos[:, 0] += distance
    return Motion(motion.fps, qpos)


def closest(attacker, defender):
    """The narrowest gap between the two robots. Below 0 they are inside each other."""
    solid = np.flatnonzero(BOTH.geom_contype)
    pairs = list(itertools.product(solid[: len(solid) // 2], solid[len(solid) // 2 :]))
    data, narrowest = mujoco.MjData(BOTH), Gap(FAR, 0, "")
    for frame, poses in enumerate(zip(attacker.qpos, defender.qpos, strict=True)):
        data.qpos[:] = np.concatenate(poses)
        mujoco.mj_kinematics(BOTH, data)
        for pair in pairs:
            meters = mujoco.mj_geomDistance(BOTH, data, *pair, narrowest.meters, None)
            if meters < narrowest.meters:
                parts = " and ".join(BOTH.body(BOTH.geom_bodyid[geom]).name for geom in pair)
                narrowest = Gap(meters, frame / attacker.fps, parts)
    return narrowest


def move(text):
    second, name = text.split("=", 1)
    return float(second), bow() if name == "bow" else load_motion(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("--attacker", "--defender"):
        parser.add_argument(name, nargs="+", type=move, required=True, metavar="SECOND=MOVE")
    parser.add_argument("--distance", type=float, required=True, help="meters between the two at the start")
    args = parser.parse_args()
    attacker, defender = on_the_clock(args.attacker), facing(on_the_clock(args.defender), args.distance)
    length = max(len(attacker.qpos), len(defender.qpos))
    both = []
    for name, motion in (("attacker.csv", attacker), ("defender.csv", defender)):
        wait = np.tile(motion.qpos[-1], (length - len(motion.qpos), 1))
        both.append(Motion(FPS, np.vstack([motion.qpos, wait])))
        save(both[-1], name)
    gap = closest(*both)
    print(f"attacker.csv and defender.csv: {both[0].seconds:.1f} s")
    print(f"They get closest at {gap.second:.1f} s, with {100 * gap.meters:.0f} cm between the {gap.parts}")
    print("Look at them next: uv run check.py attacker.csv, and the same with defender.csv")


if __name__ == "__main__":
    main()
