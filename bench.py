# /// script
# requires-python = ">=3.11"
# ///
"""Find out how many robots to train at once on this computer's graphics card.

    uv run bench.py                       # tries 2048, 4096, 8192 and 16384
    uv run bench.py --robots 4096 6144    # or your own numbers

It trains on the spin kick for 60 iterations and measures the last 30. Every row
is for the same amount of practice and ends with what to give train.py. If two
rows take about as long, take the one with fewer robots.

To see if one of Isaac Lab's settings makes it faster, put it at the end:

    uv run bench.py --robots 4096 env.sim.physics.solver_cfg.njmax=128
"""

import argparse
import json
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

from runs import HERE, ISAACLAB, TASK, TRAINERS, parse

ITERATIONS, WARM_UP = 60, 30  # the first 30 are slower, so they don't count


def measure(trainer, robots, device, settings):
    """Train for a moment. Returns steps per second and the GB in use on the card."""
    with tempfile.TemporaryDirectory() as folder:
        command = ["uv", "run", "isaaclab", "benchmark", "training", "--rl_library", "rsl_rl", "--task", TASK]
        command += ["--num_envs", str(robots), "--max_iterations", str(ITERATIONS), "--device", device]
        command += ["--experiment_name", "bench", "--output_path", folder, "--agent", trainer.agent]
        command += [f"env.commands.motion.motion_file={HERE / 'g1_spinkick.npz'}", *trainer.settings, *settings]
        done = subprocess.run(command, cwd=ISAACLAB, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        reports = list(Path(folder).glob("*.json"))
        if done.returncode or not reports:
            print(*done.stdout.splitlines()[-15:], sep="\n")
            raise SystemExit(f"{robots:,} robots didn't work. If the card ran out of memory, that is too many")
        memory = json.loads(reports[0].read_text())["resources"]["gpu_mem_gb"]["peak"]
    speeds = [int(speed) for speed in re.findall(r"Steps per second: (\d+)", done.stdout)[WARM_UP:]]
    return statistics.harmonic_mean(speeds), memory  # harmonic, because every iteration has the same number of steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robots", type=int, nargs="+", default=[2048, 4096, 8192, 16384])
    parser.add_argument("--trainer", choices=TRAINERS, default="ppo", help="how to train (%(default)s)")
    parser.add_argument("--device", default="cuda:0", help="where to train (%(default)s)")
    args, settings = parse(parser)

    trainer = TRAINERS[args.trainer]
    print(" robots  steps per second  card memory   training  for train.py")
    for robots in args.robots:
        speed, memory = measure(trainer, robots, args.device, settings)
        iterations = round(trainer.robots * trainer.iterations / robots)
        hours = robots * iterations * trainer.steps / speed / 3600
        options = f"--trainer {args.trainer} --robots {robots} --iterations {iterations}"
        print(f"{robots:>7,} {speed:>17,.0f} {memory:>9.1f} GB {hours:>8.1f} h  {options}", flush=True)


if __name__ == "__main__":
    main()
