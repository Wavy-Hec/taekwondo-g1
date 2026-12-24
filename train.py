# /// script
# requires-python = ">=3.11"
# ///
"""Train the G1 on a motion.

    uv run train.py g1_spinkick.npz --name spinkick
    uv run train.py kick.csv --robots 8192 --iterations 15000  # from bench.py
    uv run train.py kick.csv --start-from spinkick  # go on from what it learned
    uv run train.py kick.csv --name kick-7 agent.seed=7  # Isaac Lab's settings
    uv run train.py --resume spinkick  # carry on with a run that was stopped

While Isaac Lab trains, GIFs of what the robot can do so far appear in
results/<name>. At the end it puts all of them in one GIF and scores the last
checkpoint. Ctrl+C stops the training and goes straight to the end.
"""

import argparse
import re
import shlex
import subprocess
import time
from pathlib import Path

from runs import HERE, ISAACLAB, TRAINERS, Run, number, parse, render_command, report

STAMP = "%Y-%m-%d_%H-%M-%S"
JUMP = (  # the policy that comes already trained
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/"
    "PretrainedCheckpoints/rsl_rl/Isaac-Motion-Tracking-G1_newtonmjwarp_none_rsl_rl.pt"
)


def inside(path, folder):
    """The path from the folder on, if it's in there. That keeps the home folder out of the results."""
    path = Path(path).resolve()
    return str(path.relative_to(folder.resolve()) if path.is_relative_to(folder.resolve()) else path)


def starting_point(source, trainer):
    """For --start-from: the file and the iterations of a run, of a model_*.pt file or of 'pretrained'."""
    if source.endswith(".pt"):
        if not Path(source).exists():
            raise SystemExit(f"{source} doesn't exist")
        return inside(source, ISAACLAB), number(source)
    other = "ppo" if source == "pretrained" else Run.load(source).trainer
    if other != trainer:
        raise SystemExit(f"{source} was trained with {other}, so {trainer} can't start from it")
    if source == "pretrained":
        return JUMP, 25_000
    checkpoint = Run.load(source).last_checkpoint()
    return checkpoint, number(checkpoint)


def say(text, end="\n"):
    """Every line is as wide as the one that shows the progress, to cover it."""
    print(f"  {text:<74}", end=end, flush=True)


def call(result, command, cwd, log):
    """Run the command that makes this result, with its output in the log. Returns whether it worked."""
    with open(log, "a") as file:
        print("$", shlex.join(command), file=file, flush=True)
        failed = subprocess.run(command, cwd=cwd, stdout=file, stderr=file).returncode
    if failed:
        say(f"{result:<18}didn't work. The end of {inside(log, HERE)} says why")
    return not failed


def draw(run, checkpoint):
    """Let a checkpoint try the motion once, and make a GIF of it, if there is none yet."""
    log, replay = run.results / "gifs.log", run.replay_file(checkpoint)
    gif = replay.with_suffix(".gif")
    if gif.exists():
        return
    played = call(gif.name, run.replay_command(checkpoint), ISAACLAB, log)
    if played and call(gif.name, render_command(replay), HERE, log):
        how_it_went = re.findall("iterations, (.*)", log.read_text())[-1]  # from replay.py
        say(f"{gif.name:<18}{how_it_went}")


def progress(log):
    """How far Isaac Lab is, from the end of its log."""
    with open(log, "rb") as file:
        file.seek(max(0, log.stat().st_size - 10_000))
        text = file.read().decode(errors="replace")
    blocks = re.findall(r"iteration (\d+/\d+).*?per second: (\d+).*?ETA: ([^\n]+)", text, re.DOTALL)
    if not blocks:
        return "starting"
    iteration, speed, left = blocks[-1]
    return f"iteration {iteration}, {int(speed):,} steps per second, {left} left"


def train(run):
    """Let Isaac Lab train, and start it again after an error, until it's done or Ctrl+C is pressed."""
    while (left := run.iterations_left()) > 0:
        stamp = time.strftime(STAMP)
        command, log = run.train_command(stamp), run.results / f"train_{stamp}.log"
        run.folders.append(f"logs/rsl_rl/{run.name}/{stamp}")
        run.save()
        print(f"\nTraining {run.name} with {run.trainer}: {run.robots:,} robots, {left:,} iterations to go")
        print(f"Isaac Lab's output is in {inside(log, HERE)}\n")
        with open(log, "w") as file:
            print("$", shlex.join(command), file=file, flush=True)
            isaac_lab = subprocess.Popen(command, cwd=ISAACLAB, stdout=file, stderr=file)
        tried = 0  # or a GIF that didn't work would be tried again every 10 seconds
        try:
            while isaac_lab.poll() is None:
                time.sleep(10)
                say(progress(log), end="\r")
                for checkpoint in run.milestones()[tried:]:
                    draw(run, checkpoint)
                    tried += 1
        except KeyboardInterrupt:
            print("\nStopping the training. Press Ctrl+C again to skip the GIFs and the score too")
            isaac_lab.wait()
            return
        if isaac_lab.returncode:
            say(f"Isaac Lab stopped with an error. The end of {inside(log, HERE)} says why")
        if run.iterations_left() == left:
            again = f"--resume {run.name}" if run.checkpoints() else "correct the command and start it again"
            raise SystemExit(f"There is no new checkpoint to go on from. To try again: {again}")


def finish(run):
    """Draw what is missing, put all GIFs in one, and score the last checkpoint."""
    last = run.last_checkpoint()
    for checkpoint in [*run.milestones(), last]:
        draw(run, checkpoint)
    replays = sorted(run.results.glob("model_*.npz"), key=number)
    together = render_command(*replays, "--together", run.results / "progress.gif")
    call("progress.gif", together, HERE, run.results / "gifs.log")
    say("Scoring 1,000 tries. This takes a few minutes")
    if not call("score.json", run.score_command(last), ISAACLAB, run.results / "score.log"):
        raise SystemExit(1)
    report(run.score)
    print(f"\nEverything is in {inside(run.results, HERE)}")


def new_run(args, settings):
    trainer = args.trainer or "ppo"
    run = Run(
        name=args.name or Path(args.motion).stem,
        motion=inside(args.motion, HERE),
        trainer=trainer,
        robots=args.robots or TRAINERS[trainer].robots,
        iterations=args.iterations or TRAINERS[trainer].iterations,
        device=args.device or "cuda:0",
        settings=settings,
    )
    if args.start_from:
        run.start_from, last = starting_point(args.start_from, trainer)
        run.first = last + 1
    return run


def show_commands(run):
    """With the checkpoint after 500 iterations as an example."""
    stamp = time.strftime(STAMP)
    checkpoint = f"logs/rsl_rl/{run.name}/{stamp}/model_500.pt"
    commands = {
        f"train, in {ISAACLAB}": run.train_command(stamp),
        "let a checkpoint try the motion, in the same folder": run.replay_command(checkpoint),
        "draw that, in any folder": render_command(run.replay_file(checkpoint)),
        "score a checkpoint, in Isaac Lab's folder again": run.score_command(checkpoint),
    }
    for what, command in commands.items():
        print(f"# {what}\n{shlex.join(command)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("motion", nargs="?", help="a .csv from convert.py or a .npz from Isaac Lab")
    parser.add_argument("--name", help="what to call the run (the motion's file name)")
    parser.add_argument("--trainer", choices=TRAINERS, help="how to train (ppo)")
    parser.add_argument("--robots", type=int, help="how many train at once (ppo 4096, supermimic 2048)")
    parser.add_argument("--iterations", type=int, help="how long to train (ppo 30000, supermimic 40000)")
    parser.add_argument("--start-from", metavar="RUN", help="another run, a model_*.pt file, or 'pretrained'")
    parser.add_argument("--resume", metavar="RUN", help="carry on with this run as it was set up")
    parser.add_argument("--device", help="where to train (cuda:0). 'cpu' works without a card, but very slowly")
    parser.add_argument("--dry-run", action="store_true", help="only show the commands")
    args, settings = parse(parser)

    if args.resume:
        given = [name for name, value in vars(args).items() if value and name not in ("resume", "dry_run")]
        if given or settings:
            parser.error("--resume takes no other options. To change something, start a new run")
        run = Run.load(args.resume)
    elif not args.motion:
        parser.error("say which motion to train on, or --resume a run")
    elif not Path(args.motion).exists():
        raise SystemExit(f"{args.motion} doesn't exist")
    else:
        run = new_run(args, settings)

    if args.dry_run:
        show_commands(run)
        return
    if not ISAACLAB.exists():
        raise SystemExit(f"Isaac Lab is not in {ISAACLAB}. setup.sh installs it")
    gifs = list(run.results.glob("model_*.gif"))
    checkpoints = Run.load(run.name).checkpoints() if (run.results / "run.json").exists() else []
    if (gifs or checkpoints) and not args.resume:
        raise SystemExit(f"{run.name} already has results. Pick another --name, or --resume it")
    if gifs and not checkpoints:
        raise SystemExit(f"The checkpoints of {run.name} are not in {ISAACLAB} any more. Start a new run")
    train(run)
    finish(run)


if __name__ == "__main__":
    main()
