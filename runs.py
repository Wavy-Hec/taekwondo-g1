"""The two ways to train, and a training run with its files, commands and score. Shared by all scripts for training."""

import json
import os
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
ISAACLAB = Path(os.environ.get("ISAACLAB", Path.home() / "isaaclab-g1"))
TASK = "Isaac-Motion-Tracking-G1"
MILESTONES = (0, 500, 1000, 2000, 4000, 8000, 16_000, 32_000, 64_000)  # the iterations that get a GIF


class Trainer(NamedTuple):
    agent: str  # Isaac Lab's name for it
    settings: list
    robots: int
    iterations: int
    steps: int  # that every robot takes in one iteration
    save_every: int  # iterations


TRAINERS = {  # docs/rules.md says why these numbers
    "ppo": Trainer("rsl_rl_cfg_entry_point", [], robots=4096, iterations=30_000, steps=24, save_every=500),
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
    """The script's own options, and Isaac Lab's settings: the words with a = in them."""
    settings = [word for word in sys.argv[1:] if "=" in word and not word.startswith("-")]
    return parser.parse_args([word for word in sys.argv[1:] if word not in settings]), settings


def number(checkpoint):
    """12500 for .../model_12500.pt"""
    return int(Path(checkpoint).stem.removeprefix("model_"))


def render_command(*words):
    return ["uv", "run", str(HERE / "render.py"), *map(str, words)]


def report(score):
    """Print what score.json says. docs/rules.md explains it."""
    tries = score["tries"]
    print(f"\n{tries:,} tries at {score['seconds']:.1f} s of motion, with one shove each\n")
    counts = {"finished": score["finished"], "finished roughly, a hand or foot was off": score["finished_roughly"]}
    for result, count in {**counts, **score["ended_by"]}.items():
        print(f"  {count:>5} {count / tries:>7.1%}  {result}")
    if "kick_height_m" in score:
        print("\n  On average, in the tries that got to the end:")
        print(f"  foot   {score['kick_height_m']:.2f} m high, {score['recorded_kick_height_m']:.2f} m in the motion")
        print(f"  pose   {score['body_error_cm']:.1f} cm off")
        print(f"  place  {score['place_error_cm']:.0f} cm off")
        print(f"  angle  {score['worst_angle_deg']:.0f}° off at the worst moment, {score['worst_angle_at_s']:.1f} s")
    if "most_go_wrong_at_s" in score:
        start = score["most_go_wrong_at_s"]
        print(f"\n  Most go wrong between {start:.1f} and {start + 0.5:.1f} s")


@dataclass
class Run:
    """Everything but the name is kept in results/<name>/run.json, to carry on after a stop."""

    name: str
    motion: str
    trainer: str
    robots: int
    iterations: int
    device: str
    settings: list
    start_from: str | None = None
    first: int = 0  # its first iteration, because Isaac Lab goes on counting from the policy it starts from
    folders: list = field(default_factory=list)  # in Isaac Lab, a new one for every start

    @classmethod
    def load(cls, name):
        file = RESULTS / name / "run.json"
        if not file.exists():
            names = sorted(other.parent.name for other in RESULTS.glob("*/run.json"))
            raise SystemExit(f"There is no run called {name}. There are: {', '.join(names) or 'none yet'}")
        return cls(name, **json.loads(file.read_text()))

    def save(self):
        kept = {key: value for key, value in asdict(self).items() if key != "name"}
        self.results.mkdir(parents=True, exist_ok=True)
        (self.results / "run.json").write_text(json.dumps(kept, indent=2) + "\n")

    @property
    def results(self):
        return RESULTS / self.name

    @property
    def score(self):
        return json.loads((self.results / "score.json").read_text())

    def checkpoints(self):
        """Its model_*.pt files, oldest first. The paths start in Isaac Lab's folder."""
        files = [file for folder in self.folders for file in (ISAACLAB / folder).glob("model_*.pt")]
        # a .pt file is a zip file, unless it is only half written
        whole = [str(file.relative_to(ISAACLAB)) for file in files if zipfile.is_zipfile(file)]
        return sorted(whole, key=number)

    def last_checkpoint(self):
        checkpoints = self.checkpoints()
        if not checkpoints:
            raise SystemExit(f"{self.name} has no checkpoint yet")
        return checkpoints[-1]

    def milestones(self):
        every = TRAINERS[self.trainer].save_every
        start = self.first // every * every  # Isaac Lab saves at round numbers
        return [checkpoint for checkpoint in self.checkpoints() if number(checkpoint) - start in MILESTONES]

    def iterations_left(self):
        done = self.checkpoints()
        return self.first + self.iterations - number(done[-1]) - 1 if done else self.iterations

    def train_command(self, stamp):
        done, trainer = self.checkpoints(), TRAINERS[self.trainer]
        command = ["uv", "run", "isaaclab", "train", "--rl_library", "rsl_rl", "--task", TASK]
        if self.trainer == "ppo":  # SuperMimic refuses rules it doesn't know
            command = ["env", f"PYTHONPATH={HERE}", *command, "--external_callback", "tracking.protect"]
        command += ["--num_envs", str(self.robots), "--max_iterations", str(self.iterations_left())]
        command += ["--device", self.device, "--experiment_name", self.name, "--run_timestamp", stamp]
        if done:
            command += ["--checkpoint", done[-1]]
        elif self.start_from:  # keep what the policy knows, but learn at full speed again
            command += ["--checkpoint", self.start_from, "--no-resume_optimizer_state"]
        command += ["--agent", trainer.agent, *trainer.settings, f"agent.save_interval={trainer.save_every}"]
        command += [f"env.commands.motion.motion_file={HERE / self.motion}"]
        if not self.motion.endswith(".npz"):
            command += ["env.commands.motion.csv.header=true"]  # match the joints by name
        return command + self.settings

    def policy_command(self, script, checkpoint, motion, device, save):
        """For replay.py and score.py, which run in Isaac Lab too."""
        command = ["uv", "run", "python", str(HERE / script), "--checkpoint", checkpoint]
        command += ["--motion", str(motion), "--trainer", self.trainer, "--device", device]
        return [*command, "--save", str(save), *self.settings]

    def replay_file(self, checkpoint):
        return self.results / f"{Path(checkpoint).stem}.npz"

    def replay_command(self, checkpoint):
        motion = HERE / self.motion
        if motion.is_dir():  # the first one of many
            motion = min(motion.glob("*.csv"))
        command = self.policy_command("replay.py", checkpoint, motion, "cpu", self.replay_file(checkpoint))
        return ["env", "CUDA_VISIBLE_DEVICES=", *command]  # leaves all of the card's memory to the training

    def score_command(self, checkpoint):
        return self.policy_command("score.py", checkpoint, HERE / self.motion, self.device, self.results / "score.json")
