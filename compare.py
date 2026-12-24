# /// script
# requires-python = ">=3.11"
# ///
"""Compare the runs: a table for every motion with the best run on top, and a GIF with all of them side by side.

    uv run compare.py

A run shows up once train.py has scored it. The best one is the one that finishes the most tries. Roughly are those
that got to the end too, but with a hand or foot too high or too low on the way. They only decide a tie. The other
numbers are averages over all tries that got to the end: how high the foot gets, how far off the pose is, how far the
robot is from its place, and how far it is turned or tilted away at the worst moment. The hours are the time it took to
train that far.

The GIFs are in results, named after the motion, with the best run first.
"""

import argparse
import json
import re
import subprocess
from itertools import groupby
from pathlib import Path

import train


def scored_runs():
    """Every run with its score, sorted by motion and then by how many tries finish."""
    runs = []
    for file in train.RESULTS.glob("*/run.json"):
        name, saved = file.parent.name, file.with_name("score.json")
        if saved.exists():
            score = json.loads(saved.read_text())
            if "finished_roughly" in score:
                runs.append((train.Run.load(name), score))
            else:
                print(
                    f"{name} has an older kind of score. To score it again: uv run train.py --resume {name}\n"
                    "  If it was stopped early, that trains on first. Press Ctrl+C once to skip that"
                )
    return sorted(runs, key=lambda pair: (pair[0].motion, -share(pair[1]), -pair[1]["finished_roughly"]))


def share(score):
    return score["finished"] / score["tries"]


def by_motion(runs):
    return [(motion, list(group)) for motion, group in groupby(runs, key=lambda pair: pair[0].motion)]


def hours(run, iteration):
    """How long it trained up to this iteration. Isaac Lab prints the time since its start after each one."""
    block = re.compile(r"iteration (\d+)/.*?Time elapsed: (?:(\d+) days?, )?(\d+):(\d+):(\d+)", re.DOTALL)
    total = 0
    for log in run.results.glob("train_*.log"):  # one for each time it was started or resumed
        past = [found for found in block.findall(log.read_text()) if int(found[0]) <= iteration]
        if past:
            _, days, hours, minutes, seconds = (int(number or 0) for number in past[-1])
            total += 24 * days + hours + minutes / 60 + seconds / 3600
    return total


def row(run, score):
    foot = pose = place = angle = "-"
    if "kick_height_m" in score:  # if any try got to the end
        foot, pose = f"{score['kick_height_m']:.2f} m", f"{score['body_error_cm']:.1f} cm"
        place, angle = f"{score['place_error_cm']:.0f} cm", f"{score['worst_angle_deg']:.0f}°"
    last = train.number(score["checkpoint"])
    how = [run.trainer, f"{run.robots:,} robots", f"{last + 1 - run.first:,} iterations"]
    how += [f"from {run.start_from}"] if run.start_from else []
    roughly = score["finished_roughly"] / score["tries"]
    numbers = f"{share(score):>8.1%} {roughly:>8.1%} {foot:>7} {pose:>8} {place:>7} {angle:>6}"
    return f"{numbers} {hours(run, last):>6.1f}  {run.name}: {', '.join(how + run.settings)}"


def show(runs):
    for motion, group in by_motion(runs):
        seconds, foot = group[0][1]["seconds"], group[0][1]["recorded_kick_height_m"]
        print(f"\n{motion}: {seconds:.1f} s, and the highest foot at {foot:.2f} m")
        print(
            f"{'finished':>8} {'roughly':>8} {'foot':>7} {'pose':>8} {'place':>7} {'angle':>6} {'hours':>6}  run"
        )
        for run, score in group:
            print(row(run, score))


def draw(runs):
    for motion, group in by_motion(runs):
        last = [train.RESULTS / run.name / f"{Path(score['checkpoint']).stem}.npz" for run, score in group]
        tries = [str(path) for path in last if path.exists()]
        if len(tries) > 1:
            gif = train.RESULTS / f"{Path(motion).stem}.gif"
            subprocess.run(
                ["uv", "run", str(train.HERE / "render.py"), *tries, "--together", str(gif)], check=True
            )


def main():
    argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    ).parse_args()
    runs = scored_runs()
    if not runs:
        raise SystemExit("There is nothing to compare yet: train.py scores a run when it ends")
    show(runs)
    print()
    draw(runs)


if __name__ == "__main__":
    main()
