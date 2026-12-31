# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest"]
# ///
"""uv run test_training.py

These run without Isaac Lab. score.py and replay.py need it, so setup.sh tries them.
"""

import json
import shutil
import sys
import zipfile
from pathlib import Path
from unittest.mock import Mock

import pytest

import bench
import compare
import runs
import train

SCORE = {
    "checkpoint": "model_29999.pt",
    "tries": 1000,
    "seconds": 4.5,
    "finished": 985,
    "finished_roughly": 3,
    "ended_by": {"body too high or too low": 12},
    "kick_height_m": 1.38,
    "body_error_cm": 4.1,
    "place_error_cm": 20.4,
    "worst_angle_deg": 21.7,
    "worst_angle_at_s": 1.2,
    "recorded_kick_height_m": 1.4,
    "most_go_wrong_at_s": 2.0,
}
REPORT = """
1,000 tries at 4.5 s of motion, with one shove each

    985   98.5%  finished
      3    0.3%  finished roughly, a hand or foot was off
     12    1.2%  body too high or too low

  On average, in the tries that got to the end:
  foot   1.38 m high, 1.40 m in the motion
  pose   4.1 cm off
  place  20 cm off
  angle  22° off at the worst moment, 1.2 s

  Most go wrong between 2.0 and 2.5 s
"""


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RESULTS", tmp_path / "results")
    for module in (runs, train):
        monkeypatch.setattr(module, "ISAACLAB", tmp_path / "isaaclab")
    runs.ISAACLAB.mkdir()
    monkeypatch.chdir(tmp_path)


def option(command, name):
    return command[command.index(name) + 1]


def checkpoints(commands, script):
    """The iterations of the checkpoints that this script was called with."""
    path = str(runs.HERE / script)
    return [runs.number(option(command, "--checkpoint")) for command in commands if path in command]


@pytest.fixture
def run_train(tmp_path, monkeypatch):
    """Runs train.py with a stand-in for Isaac Lab, and returns all commands that it called.

    For every start of the training, give the checkpoints it saves and its exit code, or KeyboardInterrupt for Ctrl+C.
    """
    (tmp_path / "kick.csv").touch()
    (tmp_path / "spinkick.npz").touch()
    names = iter("abcd")  # of the folders, instead of the time
    monkeypatch.setattr(train.time, "strftime", lambda _: next(names))
    monkeypatch.setattr(train.time, "sleep", lambda _: None)

    def run(words, *starts, broken=None):
        commands, starts = [], list(starts)

        def isaac_lab(command, **_):
            commands.append(command)
            numbers, code = starts.pop(0)
            folder = runs.ISAACLAB / "logs/rsl_rl" / option(command, "--experiment_name")
            folder /= option(command, "--run_timestamp")
            folder.mkdir(parents=True)
            for number in numbers:
                zipfile.ZipFile(folder / f"model_{number}.pt", "w").close()  # .pt files are zip files
            return Mock(poll=Mock(side_effect=[None, None, code]), returncode=code)  # None as long as it runs

        def script(command, stdout, **_):
            commands.append(command)
            name = next(name for name in ("replay.py", "render.py", "score.py") if str(runs.HERE / name) in command)
            if name == broken:
                return Mock(returncode=1)
            if name == "replay.py":
                print("model.npz: 500 iterations, finished", file=stdout)
            if name == "render.py":
                Path(command[-1]).with_suffix(".gif").touch()
            if name == "score.py":
                Path(option(command, "--save")).write_text(json.dumps(SCORE))
            return Mock(returncode=0)

        monkeypatch.setattr(train.subprocess, "Popen", isaac_lab)
        monkeypatch.setattr(train.subprocess, "run", script)
        monkeypatch.setattr(sys, "argv", ["train.py", *words.split()])
        train.main()
        return commands

    return run


COMMANDS = """
# train, in isaaclab
env PYTHONPATH=HERE uv run isaaclab train --rl_library rsl_rl --task Isaac-Motion-Tracking-G1
    --external_callback tracking.protect --num_envs 8192 --max_iterations 30000 --device cuda:0
    --experiment_name kick --run_timestamp a --agent rsl_rl_cfg_entry_point agent.save_interval=500
    env.commands.motion.motion_file=kick.csv env.commands.motion.csv.header=true agent.seed=7

# let a checkpoint try the motion, in the same folder
env CUDA_VISIBLE_DEVICES= uv run python HERE/replay.py --checkpoint logs/rsl_rl/kick/a/model_500.pt
    --motion kick.csv --trainer ppo --device cpu --save results/kick/model_500.npz agent.seed=7

# draw that, in any folder
uv run HERE/render.py results/kick/model_500.npz

# score a checkpoint, in Isaac Lab's folder again
uv run python HERE/score.py --checkpoint logs/rsl_rl/kick/a/model_500.pt
    --motion kick.csv --trainer ppo --device cuda:0 --save results/kick/score.json agent.seed=7
"""


def test_the_commands(run_train, tmp_path, capsys):
    assert run_train("kick.csv --robots 8192 agent.seed=7 --dry-run") == []  # it only shows them
    printed = capsys.readouterr().out.replace(f"{tmp_path}/", "").replace(str(runs.HERE), "HERE")
    assert printed.split() == COMMANDS.split()


def test_a_whole_run(run_train, capsys):
    saved = [*range(0, 30_000, 500), 29_999]
    training, *rest = run_train("kick.csv", (saved, 0))
    assert "--checkpoint" not in training
    assert checkpoints(rest, "replay.py") == [0, 500, 1000, 2000, 4000, 8000, 16_000, 29_999]
    assert "progress.gif" in rest[-2][-1]
    assert checkpoints(rest, "score.py") == [29_999]
    printed = capsys.readouterr().out
    assert "  model_16000.gif   finished" in printed
    assert REPORT in printed


def test_a_folder_of_motions(run_train, tmp_path):
    folder = tmp_path / "sequences"
    folder.mkdir()
    for name in ("01.csv", "00.csv"):
        (folder / name).touch()
    training, *rest = run_train("sequences", ([0, 29_999], 0))
    assert f"env.commands.motion.motion_file={folder}" in training
    assert "env.commands.motion.csv.header=true" in training
    for script, motion in (("replay.py", folder / "00.csv"), ("score.py", folder)):  # GIFs only show the first one
        used = [option(command, "--motion") for command in rest if str(runs.HERE / script) in command]
        assert set(used) == {str(motion)}


def test_supermimic(run_train):
    training, *_ = run_train("spinkick.npz --trainer supermimic --iterations 5000", ([0, 4999], 0))
    assert option(training, "--agent") == "rsl_rl_supermimic_cfg_entry_point"
    assert option(training, "--num_envs") == "2048"
    assert option(training, "--max_iterations") == "5000"
    assert "--external_callback" not in training  # it refuses rules it doesn't know
    assert "env.commands.motion.csv.header=true" not in training  # this isn't a .csv


def test_training_goes_on_after_an_error(run_train, capsys):
    commands = run_train("kick.csv", ([0, 500], 1), ([1000], 1), ([1500, 29_999], 1))
    left = [option(command, "--max_iterations") for command in commands if "train" in command]
    assert left == ["30000", "29499", "28999"]
    assert checkpoints(commands, "score.py") == [29_999]
    assert capsys.readouterr().out.count("Isaac Lab stopped with an error") == 3


def test_an_error_that_keeps_coming(run_train):
    with pytest.raises(SystemExit, match="correct the command and start it again"):
        run_train("kick.csv agent.sed=7", ([], 1))
    with pytest.raises(SystemExit, match="To try again: --resume kick"):
        run_train("kick.csv agent.seed=7", ([0], 1), ([], 1))


def test_a_failed_gif_does_not_stop_the_training(run_train, capsys):
    commands = run_train("kick.csv", ([0, 500, 29_999], 0), broken="replay.py")
    assert checkpoints(commands, "replay.py") == [0, 500, 0, 500, 29_999]  # once more at the end
    assert checkpoints(commands, "score.py") == [29_999]
    assert "  model_500.gif     didn't work. The end of " in capsys.readouterr().out
    with pytest.raises(SystemExit, match="already has results"):  # also without a GIF
        run_train("kick.csv")


def test_ctrl_c_and_resume(run_train, capsys):
    stopped = run_train("kick.csv agent.seed=7", ([0, 12_500], KeyboardInterrupt))
    assert checkpoints(stopped, "score.py") == [12_500]
    printed = capsys.readouterr().out
    assert printed.index("model_0.gif") < printed.index("Stopping the training") < printed.index("model_12500.gif")

    run_train("--resume kick", ([], KeyboardInterrupt))  # stopped before its first checkpoint
    (runs.ISAACLAB / "logs/rsl_rl/kick/b/model_13000.pt").write_bytes(b"PK the power went out here")
    training, *_ = run_train("--resume kick", ([29_999], 0))
    assert option(training, "--checkpoint") == "logs/rsl_rl/kick/a/model_12500.pt"
    assert option(training, "--max_iterations") == "17499"
    assert training[-1] == "agent.seed=7"
    assert checkpoints(run_train("--resume kick"), "score.py") == [29_999]  # nothing left to train


def test_ctrl_c_before_the_first_checkpoint(run_train):
    with pytest.raises(SystemExit, match="no checkpoint yet"):
        run_train("kick.csv", ([], KeyboardInterrupt))


@pytest.mark.parametrize("source", ["spinkick", "isaaclab/logs/rsl_rl/spinkick/a/model_29999.pt"])
def test_start_from(run_train, source):
    run_train("spinkick.npz", ([0, 29_999], 0))
    training, *_ = run_train(f"kick.csv --start-from {source}", ([30_000, 42_000], KeyboardInterrupt))
    assert option(training, "--checkpoint") == "logs/rsl_rl/spinkick/a/model_29999.pt"
    assert option(training, "--max_iterations") == "30000"
    assert "--no-resume_optimizer_state" in training
    training, *_ = run_train("--resume kick", ([59_999], 0))
    assert option(training, "--checkpoint") == "logs/rsl_rl/kick/b/model_42000.pt"
    assert option(training, "--max_iterations") == "17999"  # Isaac Lab goes on counting, so to 59,999
    assert "--no-resume_optimizer_state" not in training


def test_gifs_after_starting_from_an_odd_iteration(run_train):
    run_train("spinkick.npz --trainer supermimic", ([0, 5499], KeyboardInterrupt))
    saved = [*range(6000, 25_500, 1000), 25_499]
    _, *rest = run_train("kick.csv --trainer supermimic --start-from spinkick --iterations 20000", (saved, 0))
    assert checkpoints(rest, "replay.py") == [6000, 7000, 9000, 13_000, 21_000, 25_499]


def test_start_from_the_ready_made_jump(run_train):
    saved = [*range(25_500, 55_000, 500), 55_000]
    training, *rest = run_train("kick.csv --start-from pretrained", (saved, 0))
    assert option(training, "--checkpoint") == train.JUMP
    assert checkpoints(rest, "replay.py") == [25_500, 26_000, 27_000, 29_000, 33_000, 41_000, 55_000]


@pytest.mark.parametrize(
    ("words", "reason"),
    [
        ("kick.csv", "already has results"),
        ("punch.csv", "punch.csv doesn't exist"),
        ("kick.csv --name new --start-from model_5.pt", "model_5.pt doesn't exist"),
        ("kick.csv --name new --trainer supermimic --start-from kick", "trained with ppo"),
        ("--resume punch", "no run called punch. There are: kick"),
        ("--resume kick --robots 1024", "2"),  # the exit code for wrong options
        ("--resume kick agent.seed=7", "2"),
        ("kick.csv --name new --num_envs 1024", "2"),
        ("", "2"),
    ],
)
def test_refused(run_train, words, reason):
    run_train("kick.csv", ([0, 29_999], 0))
    with pytest.raises(SystemExit, match=reason):
        run_train(words)


def test_a_run_without_its_checkpoints(run_train):
    run_train("kick.csv", ([0, 500], KeyboardInterrupt))
    shutil.rmtree(runs.ISAACLAB / "logs")
    with pytest.raises(SystemExit, match="already has results"):
        run_train("kick.csv")
    with pytest.raises(SystemExit, match="checkpoints of kick are not in"):
        run_train("--resume kick")
    runs.ISAACLAB.rmdir()
    with pytest.raises(SystemExit, match="Isaac Lab is not in"):
        run_train("--resume kick")


def test_results_do_not_name_the_home_folder():
    assert train.inside(runs.HERE / "kick.csv", runs.HERE) == "kick.csv"


def test_progress(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("loading\n")
    assert train.progress(log) == "starting"
    block = "Learning iteration {}/30000\nSteps per second: {}\nETA: {}\n"
    log.write_text(block.format(1, 90_000, "9:00:00") + block.format(2, 101_000, "8:59:00"))
    assert train.progress(log) == "iteration 2/30000, 101,000 steps per second, 8:59:00 left"


def test_the_report_when_all_tries_or_none_finish(capsys):
    runs.report({key: value for key, value in SCORE.items() if key != "most_go_wrong_at_s"})
    assert "Most go wrong" not in capsys.readouterr().out
    runs.report({key: value for key, value in SCORE.items() if key != "kick_height_m"})
    assert "On average" not in capsys.readouterr().out


@pytest.fixture
def run_bench(monkeypatch, capsys):
    """Runs bench.py with a stand-in for Isaac Lab's benchmark, in which every robot takes 10 steps per second."""

    def benchmark(command, **_):
        steps = 10 * int(option(command, "--num_envs"))
        speeds = [1] * 30 + [steps * 3 // 4, steps * 3 // 2] * 15  # slow at first
        assert option(command, "--max_iterations") == str(len(speeds))
        report = {"resources": {"gpu_mem_gb": {"peak": 9.5}}}
        (Path(option(command, "--output_path")) / "report.json").write_text(json.dumps(report))
        output = "".join(f"Steps per second: {speed}\n" for speed in speeds)
        return Mock(stdout=output, returncode=int("agent.seed=broken" in command))

    def run(words):
        monkeypatch.setattr(bench.subprocess, "run", benchmark)
        monkeypatch.setattr(sys, "argv", ["bench.py", *words.split()])
        bench.main()
        return capsys.readouterr().out.splitlines()[1:]

    return run


def test_bench_compares_the_same_practice(run_bench):
    assert run_bench("--robots 4096 8192") == [
        "  4,096            40,960       9.5 GB     20.0 h  --trainer ppo --robots 4096 --iterations 30000",
        "  8,192            81,920       9.5 GB     10.0 h  --trainer ppo --robots 8192 --iterations 15000",
    ]
    assert run_bench("--trainer supermimic --robots 4096") == [
        "  4,096            40,960       9.5 GB      0.6 h  --trainer supermimic --robots 4096 --iterations 20000"
    ]


def test_bench_stops_when_a_size_does_not_work(run_bench):
    with pytest.raises(SystemExit, match="4,096 robots didn't work"):
        run_bench("--robots 4096 8192 agent.seed=broken")


def save_score(name, finished, roughly=0, motion="kick.csv", settings=(), **more):
    """What train.py leaves behind after 9.5 hours."""
    run = runs.Run(name, motion, "ppo", 4096, 30_000, "cuda:0", list(settings), **more)
    run.save()
    last = run.first + 29_999
    log = f"Learning iteration {last}/30000\nSteps per second: 98304\nIteration time: 34200.00s\n"
    (run.results / "train_now.log").write_text(log)
    score = {**SCORE, "checkpoint": f"model_{last}.pt", "finished": finished, "finished_roughly": roughly}
    if finished + roughly == 0:  # then there is nothing to measure
        del score["kick_height_m"]
    (run.results / "score.json").write_text(json.dumps(score))


TABLE = """
kick.csv: 4.5 s, highest foot 1.40 m
finished  roughly    foot     pose   place  angle  hours  run
   98.5%     0.0%  1.38 m   4.1 cm   20 cm    22°    9.5  best: ppo, 4,096 robots, 30,000 iterations, from jump
   91.0%     0.0%  1.38 m   4.1 cm   20 cm    22°    9.5  plain: ppo, 4,096 robots, 30,000 iterations
    0.0%    80.0%  1.38 m   4.1 cm   20 cm    22°    9.5  sloppy: ppo, 4,096 robots, 30,000 iterations
    0.0%     0.0%       -        -       -      -    9.5  bad: ppo, 4,096 robots, 30,000 iterations, agent.seed=7

punch.csv: 4.5 s, highest foot 1.40 m
finished  roughly    foot     pose   place  angle  hours  run
   50.0%     0.0%  1.38 m   4.1 cm   20 cm    22°    9.5  other: ppo, 4,096 robots, 30,000 iterations
"""


def test_compare(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["compare.py"])
    with pytest.raises(SystemExit, match="nothing to compare"):
        compare.main()
    save_score("plain", 910)
    save_score("bad", 0, settings=["agent.seed=7"])
    save_score("sloppy", 0, roughly=800)
    save_score("best", 985, start_from="jump", first=25_001)
    save_score("other", 500, motion="punch.csv")
    runs.Run("unscored", "kick.csv", "ppo", 4096, 30_000, "cuda:0", []).save()
    (runs.RESULTS / "jump").mkdir()
    (runs.RESULTS / "jump/score.json").write_text(json.dumps(SCORE))  # not from train.py
    compare.main()
    assert capsys.readouterr().out == TABLE


def test_hours():
    run = runs.Run("kick", "kick.csv", "ppo", 4096, 30_000, "cuda:0", [])
    run.save()
    block = "Learning iteration {}/30000\nIteration time: {}s\n"
    hour = "3600.00"
    (run.results / "train_monday.log").write_text(block.format(3000, hour) + block.format(3001, hour))
    (run.results / "train_tuesday.log").write_text(block.format(3001, hour) + block.format(3002, hour))
    assert compare.hours(run, 3000) == 1
    assert compare.hours(run, 3002) == 4  # the lost iteration also took its time


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
