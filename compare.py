# /// script
# requires-python = ">=3.11"
# ///
"""Compare the runs: a table for every motion, and a GIF with the runs side by side.

    uv run compare.py

The run on top finished the most tries. Tries that finished roughly decide a tie.
foot, pose, place and angle are averages over all tries that got to the end, and
docs/rules.md says what they mean. hours is how long the run trained.
"""

import argparse
import re
import subprocess
from pathlib import Path

import runs


def scored_runs():
    """All runs with a score, the best one first."""
    scored = []
    names = [file.parent.name for file in runs.RESULTS.glob("*/run.json") if file.with_name("score.json").exists()]
    for run in map(runs.Run.load, names):
        if "finished_roughly" in run.score:
            scored.append(run)
        else:
            print(f"{run.name} has an older kind of score. For a new one: uv run train.py --resume {run.name}")
            print("  If that goes on training, press Ctrl+C once")
    return sorted(scored, key=shares, reverse=True)


def shares(run):
    """Of the tries that finished, and of those that finished roughly."""
    return run.score["finished"] / run.score["tries"], run.score["finished_roughly"] / run.score["tries"]


def hours(run, iteration):
    """How long it trained up to this iteration, from the logs of all its starts."""
    text = "".join(log.read_text() for log in run.results.glob("train_*.log"))
    times = re.findall(r"iteration (\d+)/.*?Iteration time: ([\d.]+)s", text, re.DOTALL)
    return sum(float(seconds) for number, seconds in times if int(number) <= iteration) / 3600


def row(run):
    score, last = run.score, runs.number(run.score["checkpoint"])
    foot = pose = place = angle = "-"
    if "kick_height_m" in score:  # if any try got to the end
        foot, pose = f"{score['kick_height_m']:.2f} m", f"{score['body_error_cm']:.1f} cm"
        place, angle = f"{score['place_error_cm']:.0f} cm", f"{score['worst_angle_deg']:.0f}°"
    finished, roughly = shares(run)
    numbers = f"{finished:>8.1%} {roughly:>8.1%} {foot:>7} {pose:>8} {place:>7} {angle:>6} {hours(run, last):>6.1f}"
    how = [run.trainer, f"{run.robots:,} robots", f"{last + 1 - run.first:,} iterations"]
    if run.start_from:
        how.append(f"from {run.start_from}")
    return f"{numbers}  {run.name}: {', '.join(how + run.settings)}"


def show(motion, group):
    """The table, and the last tries of all runs in one GIF."""
    seconds, foot = group[0].score["seconds"], group[0].score["recorded_kick_height_m"]
    print(f"\n{motion}: {seconds:.1f} s, highest foot {foot:.2f} m")
    print("finished  roughly    foot     pose   place  angle  hours  run")
    for run in group:
        print(row(run))
    tries = [run.replay_file(run.score["checkpoint"]) for run in group]
    tries = [replay for replay in tries if replay.exists()]
    if len(tries) > 1:
        gif = runs.RESULTS / f"{Path(motion).stem}.gif"
        subprocess.run(runs.render_command(*tries, "--together", gif), check=True)


def main():
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    scored = scored_runs()
    if not scored:
        raise SystemExit("There is nothing to compare yet: train.py scores a run when it ends")
    for motion in sorted({run.motion for run in scored}):
        show(motion, [run for run in scored if run.motion == motion])


if __name__ == "__main__":
    main()
