# /// script
# requires-python = ">=3.11"
# ///
"""Find out how many robots to train at once on this computer's graphics card.

    uv run bench.py                       # tries 2048, 4096, 8192 and 16384
    uv run bench.py --robots 4096 6144    # or your own numbers

It trains each number of robots on the spin kick for 60 iterations with Isaac Lab's own benchmark, and measures the last
30 of them. Every row is for the same amount of practice: twice the robots only need half the iterations. The row with
the fewest hours gets there first, and ends with what to give train.py. If two are close, take the one with fewer
robots, because PPO then changes its policy more often.

Settings for Isaac Lab go at the end, to see if one makes training faster:

    uv run bench.py --robots 4096 env.sim.physics.solver_cfg.njmax=128 env.sim.physics.solver_cfg.nconmax=32
"""

import argparse
import json
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

from train import HERE, ISAACLAB, TASK, TRAINERS, parse

MOTION = HERE / "g1_spinkick.npz"
TRY, SKIP = 60, 30  # iterations to train, and how many of the first to ignore while things warm up


def measure(trainer, robots, device, settings):
    """Train for a moment. Returns steps per second and GB of the card's memory in use, or None if it failed."""
    with tempfile.TemporaryDirectory() as folder:
        command = ["uv", "run", "isaaclab", "benchmark", "training", "--rl_library", "rsl_rl", "--task", TASK]
        command += ["--num_envs", str(robots), "--max_iterations", str(TRY), "--device", device]
        command += ["--experiment_name", "bench", "--output_path", folder, "--agent", trainer.agent]
        command += [f"env.commands.motion.motion_file={MOTION}", *trainer.settings, *settings]
        done = subprocess.run(
            command, cwd=ISAACLAB, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        reports = list(Path(folder).glob("*.json"))
        if done.returncode or not reports:
            print("\n".join(done.stdout.splitlines()[-15:]))
            return None
        memory = json.loads(reports[0].read_text())["resources"]["gpu_mem_gb"]["peak"]
        return usual_speed(done.stdout), memory


def usual_speed(output):
    """Steps per second over all iterations but the slow first ones.

    Every iteration has the same number of steps, so the harmonic mean is all steps divided by all the time.
    """
    return statistics.harmonic_mean(
        [int(speed) for speed in re.findall(r"Steps per second: (\d+)", output)[SKIP:]]
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--robots", type=int, nargs="+", default=[2048, 4096, 8192, 16384], help="the numbers to try"
    )
    parser.add_argument("--trainer", choices=TRAINERS, default="ppo", help="how to train (%(default)s)")
    parser.add_argument("--device", default="cuda:0", help="where to train (%(default)s)")
    args, settings = parse(parser)

    trainer = TRAINERS[args.trainer]
    practice = trainer.robots * trainer.iterations
    print(f"{'robots':>7} {'steps per second':>17} {'card memory':>12} {'training':>10}  for train.py")
    for robots in args.robots:
        result = measure(trainer, robots, args.device, settings)
        if result is None:
            print(f"{robots:>7,}  didn't work, see above. If it ran out of memory, this is too many")
            break
        speed, memory = result
        hours = practice * trainer.steps / speed / 3600
        options = f"--trainer {args.trainer} --robots {robots} --iterations {round(practice / robots)}"
        print(f"{robots:>7,} {speed:>17,.0f} {memory:>9.1f} GB {hours:>8.1f} h  {options}", flush=True)


if __name__ == "__main__":
    main()
