# /// script
# requires-python = ">=3.11"
# ///
"""Train the G1 on a motion: a whole night's work in one command.

    uv run train.py g1_spinkick.npz --name spinkick
    uv run train.py kick.csv --robots 8192           # as many robots as bench.py found best
    uv run train.py kick.csv --start-from spinkick   # begin with what another run learned
    uv run train.py kick.csv --trainer supermimic    # Isaac Lab's new, much faster but experimental method
    uv run train.py --resume spinkick                # carry on with a run that was stopped, or finish it
    uv run train.py kick.csv --dry-run               # only show the commands

What it does:

1. Isaac Lab trains. Everything it prints goes to a log in results/<name>.
2. Meanwhile, GIFs of what the robot can do so far appear in results/<name>: after 0, 500, 1,000, 2,000, 4,000...
   iterations (SuperMimic starts at 1,000). The processor plays these tries, so the graphics card can keep training.
3. At the end it plays the last checkpoint, makes progress.gif out of all of them, and scores 1,000 tries.

Ctrl+C stops the training early and goes straight to step 3, with the last checkpoint. The iterations after it are
lost: up to 500, or 1,000 with SuperMimic.

If Isaac Lab stops with an error, it is started again from the last checkpoint. It stays stopped when it didn't get to a
new one since its last start. One kind of error is prevented: a robot can fall so badly that its simulation breaks, and
Isaac Lab then ends the whole training. With PPO, that only ends the robot's try here, see protect() in tracking.py.

Settings for Isaac Lab go at the end. Give such a run its own name, to compare it with the others:

    uv run train.py kick.csv --name kick-explore-more agent.algorithm.entropy_coef=0.01
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ISAACLAB = Path(os.environ.get("ISAACLAB", Path.home() / "isaaclab-g1"))
RESULTS = HERE / "results"
STAMP = "%Y-%m-%d_%H-%M-%S"  # the time of a start, which its folder and its log are named after
TASK = "Isaac-Motion-Tracking-G1"
JUMP = (  # the ready-made policy, for --start-from pretrained
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.3/Isaac/IsaacLab/"
    "PretrainedCheckpoints/rsl_rl/Isaac-Motion-Tracking-G1_newtonmjwarp_none_rsl_rl.pt"
)


class Trainer(NamedTuple):
    """One of the two ways Isaac Lab can train this task."""

    agent: str
    settings: list[str]
    robots: int
    iterations: int
    steps: int  # how many steps each robot takes in one iteration
    save_every: int  # iterations between two checkpoints


TRAINERS = {
    # learns from what thousands of robots try out. The numbers are Isaac Lab's own
    "ppo": Trainer("rsl_rl_cfg_entry_point", [], robots=4096, iterations=30_000, steps=24, save_every=500),
    # learns to predict the robot, and practices in its predictions. Isaac Lab uses 4,096 robots and a batch of
    # 4,096, which someone found too much for the RTX 5080's 16 GB (github.com/rzc156/supermimic-rtx5080)
    "supermimic": Trainer(
        "rsl_rl_supermimic_cfg_entry_point",
        ["presets=state_obs", "agent.algorithm.policy_batch_size=2048"],
        robots=2048,
        iterations=40_000,
        steps=1,
        save_every=1000,
    ),
}


def parse(parser):
    """The script's own options, and apart from them Isaac Lab's settings: the words with a = in them."""
    settings = [word for word in sys.argv[1:] if "=" in word and not word.startswith("-")]
    return parser.parse_args([word for word in sys.argv[1:] if word not in settings]), settings


def short(path, folder):
    """The path from the folder on, if it's in there. Results can then be shared without the home folder in them."""
    path = Path(path).resolve()
    return str(path.relative_to(folder.resolve()) if path.is_relative_to(folder.resolve()) else path)


def number(checkpoint):
    """12500 for .../model_12500.pt"""
    digits = Path(checkpoint).stem.removeprefix("model_")
    if not digits.isdigit():
        raise SystemExit(f"{checkpoint}: expected a file called model_<iterations>.pt")
    return int(digits)


class Run:
    """One training run. What it needs to carry on after a stop is kept in results/<name>/run.json."""

    def __init__(
        self,
        name,
        motion,
        trainer,
        robots,
        iterations,
        device,
        settings,
        start_from=None,
        first=0,
        folders=(),
    ):
        self.name, self.motion, self.trainer, self.settings = name, motion, trainer, list(settings)
        self.robots, self.iterations, self.device = robots, iterations, device
        self.start_from = start_from
        self.first = first  # Isaac Lab goes on counting from the policy it starts from
        self.folders = list(folders)  # one more each time it's resumed
        self.results = RESULTS / name
        self.shown = {path.stem for path in self.results.glob("model_*.gif")}

    @classmethod
    def load(cls, name):
        file = RESULTS / name / "run.json"
        if not file.exists():
            raise SystemExit(f"There is no run called {name}: {file} doesn't exist")
        return cls(name, **json.loads(file.read_text()))

    def save(self):
        self.results.mkdir(parents=True, exist_ok=True)
        keep = (
            "motion",
            "trainer",
            "robots",
            "iterations",
            "device",
            "settings",
            "start_from",
            "first",
            "folders",
        )
        (self.results / "run.json").write_text(
            json.dumps({k: getattr(self, k) for k in keep}, indent=2) + "\n"
        )

    def checkpoints(self):
        """All its model_*.pt files, oldest first, without any that are half written."""
        files = [path for folder in self.folders for path in (ISAACLAB / folder).glob("model_*.pt")]
        return sorted(filter(zipfile.is_zipfile, files), key=number)  # .pt files are zip files

    def iterations_left(self):
        done = self.checkpoints()
        return self.first + self.iterations - number(done[-1]) - 1 if done else self.iterations

    def is_milestone(self, checkpoint):
        """After 0, 500, 1,000, 2,000, 4,000... iterations: each GIF shows twice the practice of the one before."""
        every = TRAINERS[self.trainer].save_every
        saves = number(checkpoint) // every - self.first // every
        return number(checkpoint) % every == 0 and saves.bit_count() <= 1

    def motion_settings(self):
        named = ["env.commands.motion.csv.header=true"] if self.motion.endswith(".csv") else []
        return [f"env.commands.motion.motion_file={HERE / self.motion}", *named]

    def train_command(self, stamp):
        """Isaac Lab's training command, from the start or from where the run stopped."""
        done, trainer = self.checkpoints(), TRAINERS[self.trainer]
        command = ["uv", "run", "isaaclab", "train", "--rl_library", "rsl_rl", "--task", TASK]
        if self.trainer == "ppo":  # SuperMimic refuses rules it doesn't know
            command = ["env", f"PYTHONPATH={HERE}", *command, "--external_callback", "tracking.protect"]
        command += ["--num_envs", str(self.robots), "--max_iterations", str(self.iterations_left())]
        command += ["--device", self.device, "--experiment_name", self.name, "--run_timestamp", stamp]
        if done:
            command += ["--checkpoint", short(done[-1], ISAACLAB)]
        elif self.start_from:
            # a new motion: keep what the policy knows, but start learning at full speed again
            command += ["--checkpoint", self.start_from, "--no-resume_optimizer_state"]
        command += ["--agent", trainer.agent, f"agent.save_interval={trainer.save_every}", *trainer.settings]
        return command + self.motion_settings() + self.settings

    def replay_command(self, checkpoint):
        command = [
            "uv",
            "run",
            "python",
            str(HERE / "replay.py"),
            "--checkpoint",
            short(checkpoint, ISAACLAB),
        ]
        command += ["--motion", str(HERE / self.motion), "--trainer", self.trainer, "--device", "cpu"]
        return [*command, "--save", str(self.results), *self.settings]

    def render_command(self, *options):
        return ["uv", "run", str(HERE / "render.py"), *map(str, options)]

    def score_command(self, checkpoint):
        command = ["uv", "run", "python", str(HERE / "score.py"), "--checkpoint", short(checkpoint, ISAACLAB)]
        command += ["--motion", str(HERE / self.motion), "--trainer", self.trainer, "--device", self.device]
        return [*command, "--save", str(self.results / "score.json"), *self.settings]


def last_checkpoint(source, trainer):
    """--start-from: another run's name, a model_*.pt file, or 'pretrained'. Returns its path and iterations."""
    if source.endswith(".pt"):
        if not Path(source).exists():
            raise SystemExit(f"{source} doesn't exist")
        return short(source, ISAACLAB), number(source)
    other = "ppo" if source == "pretrained" else Run.load(source).trainer
    if other != trainer:
        raise SystemExit(f"{source} was trained with {other}, so {trainer} can't start from it")
    if source == "pretrained":
        return JUMP, 25_000
    checkpoints = Run.load(source).checkpoints()
    if not checkpoints:
        raise SystemExit(f"{source} has no checkpoints yet")
    return short(checkpoints[-1], ISAACLAB), number(checkpoints[-1])


def call(command, cwd, log, **variables):
    """Run a command with its output in the log. A failed GIF shouldn't end the night, so it only says so."""
    with open(log, "a") as file:
        file.write(f"\n$ {shlex.join(command)}\n")
        file.flush()
        env = {**os.environ, **variables}
        failed = subprocess.run(command, cwd=cwd, env=env, stdout=file, stderr=subprocess.STDOUT).returncode
    if failed:
        print(f"This didn't work, see {log}:\n  {shlex.join(command)}")
    return not failed


def show_new(run, finished=False):
    """Play and draw every milestone that has no GIF yet, and at the end the last checkpoint too."""
    log, checkpoints = run.results / "gifs.log", run.checkpoints()
    for checkpoint in checkpoints:
        wanted = run.is_milestone(checkpoint) or (finished and checkpoint == checkpoints[-1])
        if checkpoint.stem in run.shown or not wanted:
            continue
        replay = run.results / f"{checkpoint.stem}.npz"
        # hiding the card from the replay leaves all of its memory to the training
        played = call(run.replay_command(checkpoint), ISAACLAB, log, CUDA_VISIBLE_DEVICES="")
        if played and call(run.render_command(replay), HERE, log):
            result = re.findall(r"iterations, (.*)", log.read_text())[-1]
            print(f"{replay.with_suffix('.gif')}: {result}")
        run.shown.add(checkpoint.stem)  # also when it failed, or it would be tried again every 10 seconds


def progress(log):
    """How far Isaac Lab is, from the end of what it printed."""
    with open(log, "rb") as file:
        file.seek(max(0, log.stat().st_size - 10_000))
        text = file.read().decode(errors="replace")
    found = [re.findall(p, text) for p in (r"iteration (\d+/\d+)", r"per second: (\d+)", r"ETA: (.+)")]
    if not all(found):
        return "starting"
    iteration, speed, left = (matches[-1] for matches in found)
    return f"iteration {iteration}, {int(speed):,} steps per second, {left} left"


def train(run):
    """Start Isaac Lab and draw the milestones until it ends or Ctrl+C is pressed. Returns whether to start it again."""
    stamp, left = time.strftime(STAMP), run.iterations_left()
    command, log = run.train_command(stamp), run.results / f"train_{stamp}.log"
    run.folders.append(f"logs/rsl_rl/{run.name}/{stamp}")
    run.save()
    print(f"Training {run.name}. Isaac Lab's output is in {log}\n  {shlex.join(command)}")
    with open(log, "w") as file:
        training = subprocess.Popen(command, cwd=ISAACLAB, stdout=file, stderr=subprocess.STDOUT)
    try:
        while training.poll() is None:
            time.sleep(10)
            print(f"  {progress(log):<70}", end="\r", flush=True)
            show_new(run)
    except KeyboardInterrupt:
        print("\nStopping the training. Press Ctrl+C again to skip the GIFs and the score too.")
        training.wait()
        return False
    if not training.returncode or run.iterations_left() == 0:
        return False
    if run.iterations_left() == left:
        raise SystemExit(
            f"Isaac Lab stopped with an error. The end of {log} says why. Then: --resume {run.name}"
        )
    print(
        f"\nIsaac Lab stopped with an error, see the end of {log}. It starts again from the last checkpoint"
    )
    return True


def finish(run):
    """Draw what's missing, put all the GIFs in one, and score the last checkpoint."""
    checkpoints = run.checkpoints()
    if not checkpoints:
        raise SystemExit("It stopped before the first checkpoint, so there is nothing to score")
    show_new(run, finished=True)
    replays = sorted(run.results.glob("model_*.npz"), key=number)
    call(
        run.render_command(*replays, "--together", run.results / "progress.gif"),
        HERE,
        run.results / "gifs.log",
    )
    subprocess.run(run.score_command(checkpoints[-1]), cwd=ISAACLAB, check=True)
    print(f"\nEverything is in {run.results}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("motion", nargs="?", help="a .csv from convert.py or a .npz from Isaac Lab")
    parser.add_argument("--name", help="what to call the run (the motion's file name)")
    parser.add_argument("--trainer", choices=TRAINERS, help="how to train (ppo)")
    parser.add_argument("--robots", type=int, help="how many train at once (ppo 4096, supermimic 2048)")
    parser.add_argument("--iterations", type=int, help="how long to train (ppo 30000, supermimic 40000)")
    parser.add_argument("--start-from", metavar="RUN", help="another run, a .pt file, or 'pretrained'")
    parser.add_argument("--resume", metavar="RUN", help="carry on with this run, exactly as it was set up")
    parser.add_argument(
        "--device", help="where to train (cuda:0). 'cpu' tries it all without a card, very slowly"
    )
    parser.add_argument("--dry-run", action="store_true", help="show the commands and stop")
    args, settings = parse(parser)

    if args.resume:
        given = [name for name, value in vars(args).items() if value and name not in ("resume", "dry_run")]
        if given or settings:
            parser.error(
                "--resume carries on with a run as it was set up. To change something, start a new one"
            )
        run = Run.load(args.resume)
    elif args.motion:
        if not Path(args.motion).exists():
            raise SystemExit(f"{args.motion} doesn't exist")
        name, trainer = args.name or Path(args.motion).stem, args.trainer or "ppo"
        robots = args.robots or TRAINERS[trainer].robots
        iterations = args.iterations or TRAINERS[trainer].iterations
        device = args.device or "cuda:0"
        run = Run(name, short(args.motion, HERE), trainer, robots, iterations, device, settings)
        if args.start_from:
            run.start_from, last = last_checkpoint(args.start_from, trainer)
            run.first = last + 1
    else:
        parser.error("say which motion to train on, or --resume a run")

    if args.dry_run:
        stamp = time.strftime(STAMP)
        example = ISAACLAB / "logs" / "rsl_rl" / run.name / stamp / "model_500.pt"
        for command in (
            run.train_command(stamp),
            run.replay_command(example),
            run.render_command(run.results / "model_500.npz"),
            run.score_command(example),
        ):
            print(shlex.join(command), end="\n\n")
        return
    if not ISAACLAB.exists():
        raise SystemExit(f"Isaac Lab is not in {ISAACLAB}. setup.sh installs it.")
    if args.resume and run.shown and not run.checkpoints():
        raise SystemExit(
            f"{run.name} has no checkpoints in {ISAACLAB} any more. Start again with another --name"
        )
    if not args.resume and (run.results / "run.json").exists():
        old = Run.load(run.name)
        if old.checkpoints() or old.shown:  # if not, it never got anywhere and can start again
            raise SystemExit(
                f"{run.results} already has results. Pick another --name, or --resume {run.name}"
            )
    again = run.iterations_left() > 0
    while again:
        again = train(run)
    finish(run)


if __name__ == "__main__":
    main()
