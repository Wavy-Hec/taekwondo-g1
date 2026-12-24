# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pillow", "pytest"]
# ///
"""uv run test_training.py

These run without Isaac Lab. score.py and replay.py need it, so setup.sh tries them for real.
"""

import json
import sys
import zipfile

import numpy as np
import pytest
from PIL import Image

import bench
import compare
import render
import train
from g1 import load_model, load_motion, model_joints, poses

MODEL = load_model()


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(train, "ISAACLAB", tmp_path / "isaaclab")


def make_run(motion="kick.npz", iterations=30_000, **more):
    return train.Run("kick", motion, "ppo", 4096, iterations, "cuda:0", ["agent.seed=7"], **more)


def make_checkpoints(run, folder, numbers):
    (train.ISAACLAB / folder).mkdir(parents=True)
    for number in numbers:
        zipfile.ZipFile(
            train.ISAACLAB / folder / f"model_{number}.pt", "w"
        ).close()  # .pt files are zip files
    run.folders.append(folder)


def milestones(run):
    return [train.number(path) for path in run.checkpoints() if run.is_milestone(path)]


def test_each_milestone_has_twice_the_practice_of_the_one_before():
    run = make_run()
    make_checkpoints(run, "a", [*range(0, 30_000, 500), 29_999])
    assert milestones(run) == [0, 500, 1000, 2000, 4000, 8000, 16_000]


def test_milestones_count_from_where_a_run_started():
    # Isaac Lab goes on counting from the policy it starts from, and saves at round numbers
    run = make_run(first=25_001)
    make_checkpoints(run, "a", range(25_500, 40_000, 500))
    assert milestones(run) == [25_500, 26_000, 27_000, 29_000, 33_000]


def option(command, name):
    return command[command.index(name) + 1]


def test_a_fresh_run_trains_from_nothing():
    command = make_run().train_command("now")
    assert option(command, "--max_iterations") == "30000"
    assert "--checkpoint" not in command
    assert command[-1] == "agent.seed=7"  # what the user adds comes last, so that it wins


def test_a_resumed_run_trains_only_what_is_left():
    run = make_run()
    make_checkpoints(run, "a", [0, 500, 1000, 12_500])  # 12,501 iterations done
    command = run.train_command("now")
    assert option(command, "--max_iterations") == "17499"
    assert option(command, "--checkpoint") == "a/model_12500.pt"  # from Isaac Lab's folder, where it runs
    assert "--no-resume_optimizer_state" not in command


def test_a_checkpoint_that_was_cut_short_is_skipped():
    run = make_run()
    make_checkpoints(run, "a", [0, 500])
    (train.ISAACLAB / "a" / "model_1000.pt").write_bytes(b"PK the power went out here")
    assert option(run.train_command("now"), "--checkpoint") == "a/model_500.pt"


def test_resuming_works_twice_and_after_starting_from_another_policy():
    run = make_run(start_from="/other/model_29999.pt", first=30_000)
    command = run.train_command("now")
    assert option(command, "--checkpoint") == "/other/model_29999.pt"
    assert "--no-resume_optimizer_state" in command
    make_checkpoints(run, "a", [30_000, 30_500])
    make_checkpoints(run, "b", [31_000, 41_000])
    command = run.train_command("now")
    assert option(command, "--checkpoint") == "b/model_41000.pt"
    assert option(command, "--max_iterations") == "18999"  # to 59,999


def test_joints_in_a_csv_are_matched_by_name():
    named = "env.commands.motion.csv.header=true"
    assert named in make_run("kick.csv").train_command("now")
    assert named not in make_run("kick.npz").train_command("now")


def test_a_run_is_remembered():
    run = make_run(start_from="/other/model_29999.pt", first=30_000, folders=["a"])
    run.save()
    loaded = train.Run.load("kick")
    assert vars(loaded) == vars(run)
    with pytest.raises(SystemExit, match="no run called punch"):
        train.Run.load("punch")


def test_paths_are_kept_without_the_home_folder(tmp_path):
    assert train.short(tmp_path / "isaaclab" / "logs" / "model_0.pt", train.ISAACLAB) == "logs/model_0.pt"
    assert train.short("/elsewhere/kick.csv", train.HERE) == "/elsewhere/kick.csv"


def test_a_policy_only_starts_from_one_trained_the_same_way():
    make_run().save()
    with pytest.raises(SystemExit, match="trained with ppo"):
        train.last_checkpoint("kick", "supermimic")


def start(monkeypatch, *words):
    """Run train.py with these words, but only write down what it would do."""
    did = []
    monkeypatch.setattr(train, "train", lambda run, stamp: did.append("train"))
    monkeypatch.setattr(train, "finish", lambda run: did.append("finish"))
    monkeypatch.setattr(sys, "argv", ["train.py", *map(str, words)])
    train.ISAACLAB.mkdir(exist_ok=True)
    train.main()
    return did


@pytest.fixture
def kick(tmp_path):
    (tmp_path / "kick.npz").touch()
    return tmp_path / "kick.npz"


def test_a_new_run_trains_and_then_scores(monkeypatch, kick):
    assert start(monkeypatch, kick) == ["train", "finish"]


def test_a_finished_run_only_makes_its_gifs_and_score_again(monkeypatch):
    run = make_run()
    make_checkpoints(run, "a", [0, 29_999])
    run.save()
    assert start(monkeypatch, "--resume", "kick") == ["finish"]


@pytest.mark.parametrize(
    "words", ["--num_envs 4096", "--resume kick --robots 1024", "--resume kick --trainer ppo"]
)
def test_options_that_would_do_nothing_are_refused(monkeypatch, words):
    make_run().save()
    with pytest.raises(SystemExit) as stopped:
        start(monkeypatch, *words.split())
    assert stopped.value.code == 2  # refused by the option parser, not stopped by something else


def test_a_run_is_not_mixed_with_an_older_one(monkeypatch, kick):
    # its checkpoints are gone, for example to free disk space, but the GIFs it made are still there
    run = make_run()
    run.save()
    (run.results / "model_0.gif").touch()
    with pytest.raises(SystemExit, match="already has results"):
        start(monkeypatch, kick)


def test_a_run_without_its_checkpoints_is_not_resumed(monkeypatch):
    run = make_run()
    run.save()
    (run.results / "model_0.gif").touch()
    with pytest.raises(SystemExit, match="no checkpoints in") as stopped:
        start(monkeypatch, "--resume", "kick")
    assert "elete" not in stopped.value.code  # they may just be in another folder


def test_a_missing_isaac_lab_is_not_mistaken_for_missing_checkpoints(monkeypatch):
    run = make_run()
    run.save()
    (run.results / "model_0.gif").touch()
    monkeypatch.setattr(sys, "argv", ["train.py", "--resume", "kick"])
    with pytest.raises(SystemExit, match="Isaac Lab is not in"):
        train.main()


def test_a_run_that_never_got_anywhere_can_be_started_again(monkeypatch, kick):
    make_run().save()
    assert start(monkeypatch, kick) == ["train", "finish"]


def test_settings_can_follow_the_numbers_of_robots(monkeypatch):
    tried = []
    monkeypatch.setattr(bench, "measure", lambda *what: tried.append(what) or (1000, 1.0))
    monkeypatch.setattr(sys, "argv", ["bench.py", "--robots", "4096", "8192", "agent.seed=7"])
    bench.main()
    assert [(robots, settings) for _, robots, _, settings in tried] == [
        (4096, ["agent.seed=7"]),
        (8192, ["agent.seed=7"]),
    ]


def test_the_hours_add_up_over_stops(monkeypatch, tmp_path):
    run = make_run(hours=1.0)
    train.ISAACLAB.mkdir()
    monkeypatch.setattr(train.Run, "train_command", lambda run, stamp: ["true"])  # does nothing, successfully
    monkeypatch.setattr(train.time, "sleep", lambda seconds: None)
    clock = iter([0, 1800])
    monkeypatch.setattr(train.time, "time", lambda: next(clock))
    train.train(run, "now")
    assert train.Run.load("kick").hours == 1.5


def score(name, finished, roughly=0, motion="kick.csv", settings=(), **more):
    """Leave behind what train.py does after a whole run."""
    train.Run(name, motion, "ppo", 4096, 30_000, "cuda:0", settings, hours=9.5, **more).save()
    result = {
        "checkpoint": f"logs/{name}/model_29999.pt",
        "tries": 1000,
        "seconds": 4.5,
        "finished": finished,
        "finished_roughly": roughly,
    }
    if finished or roughly:
        result |= {
            "kick_height_m": 1.38,
            "body_error_cm": 4.1,
            "place_error_cm": 20.4,
            "angle_error_deg": 6.2,
        }
    (train.RESULTS / name / "score.json").write_text(json.dumps(result | {"recorded_kick_height_m": 1.4}))


def test_runs_are_compared_with_the_best_on_top(capsys):
    score("plain", 910)
    score("hopeless", 0, settings=["agent.seed=7"])
    score("sloppy", 0, roughly=800)
    score("best", 985, start_from="logs/rsl_rl/spinkick/now/model_29999.pt", first=30_000)
    score("other", 500, motion="punch.csv")
    make_run().save()  # still training, so it has no score yet
    compare.show(compare.scored_runs())
    kick, punch = capsys.readouterr().out.strip().split("\n\n")
    assert kick.startswith("kick.csv: 4.5 s, and the highest foot at 1.40 m")
    best, plain, sloppy, hopeless = kick.splitlines()[2:]
    assert best.split()[:2] == ["98.5%", "0.0%"] and "best" in best and "from logs/rsl_rl/spinkick" in best
    assert plain.split()[:2] == ["91.0%", "0.0%"]
    assert sloppy.split()[:4] == ["0.0%", "80.0%", "1.38", "m"]  # its kick still counts
    assert hopeless.split()[:3] == ["0.0%", "0.0%", "-"] and "agent.seed=7" in hopeless
    assert "other" in punch and "50.0%" in punch


def test_side_by_side_gifs_of_several_runs_say_which_is_which(tmp_path):
    for run in "ab":
        (tmp_path / run).mkdir()
        make_replay(tmp_path / run / "model_1.npz")
    clip = make_replay(tmp_path / "clip.npz", plain=True)
    a, b = (tmp_path / run / "model_1.npz" for run in "ab")
    assert [take.title for take in render.load([clip, a, b], MODEL)] == ["clip", "a", "b"]
    assert [take.title for take in render.load([clip, a], MODEL)] == ["clip", "5,000 iterations"]


def test_progress_reads_the_newest_iteration(tmp_path):
    log = tmp_path / "train.log"
    log.write_text("loading\n")
    assert train.progress(log) == "starting"
    block = "Learning iteration {}/30000\nSteps per second: {}\nETA: {}\n"
    log.write_text(block.format(1, 90_000, "9:00:00") + block.format(2, 101_000, "1 day, 8:59:00"))
    assert train.progress(log) == "iteration 2/30000, 101,000 steps per second, 1 day, 8:59:00 left"


def test_speed_ignores_the_slow_start():
    # half the steps at 1,000 per second and half at 4,000 take as long as all of them at 1,600
    output = "".join(f"Steps per second: {speed}\n" for speed in [100] * bench.SKIP + [1000, 4000])
    assert bench.usual_speed(output) == pytest.approx(1600)


POSE = np.concatenate([MODEL.key("stand").qpos[:3], [0.8, 0.2, -0.4, 0.4], MODEL.key("stand").qpos[7:]])


def make_replay(path, seconds=0.4, lost_at=-1.0, off_at=-1.0, plain=False):
    """What replay.py saves, for a robot that keeps one pose. Its joints are in another order than the model's.

    plain leaves out the motion it follows and how it went, like Isaac Lab's own clips.
    """
    pose, frames = POSE, round(seconds * 50) + 1
    body = {"body_pos_w": pose[None, :3], "body_quat_w": pose[None, 3:7], "joint_pos": pose[7:]}
    body = {name: np.tile(value, (frames, *[1] * value.ndim)) for name, value in body.items()}
    order = np.random.default_rng(0).permutation(29)
    body["joint_pos"] = body["joint_pos"][:, order]
    names = {"joint_names": [model_joints(MODEL)[i] for i in order], "body_names": ["pelvis"], "fps": 50.0}
    result = {"iteration": 5000, "lost_at": lost_at, "lost_because": "", "off_at": off_at}
    result |= {f"motion_{name}": value for name, value in body.items()}
    np.savez(path, **body, **names, **({} if plain else result))
    return path


def test_a_replay_opens_like_any_other_motion(tmp_path):
    motion = load_motion(make_replay(tmp_path / "model_5000.npz"), MODEL)
    assert motion.seconds == pytest.approx(0.4)
    np.testing.assert_allclose(poses(motion, MODEL)[0], POSE)


def test_the_gif_says_how_the_try_went(tmp_path):
    lost = render.Take(make_replay(tmp_path / "model_1.npz", lost_at=0.2), MODEL)
    assert lost.title == "5,000 iterations"
    assert lost.status(0.1) is None
    assert lost.status(0.2) == lost.status(0.4) == ("lost it at 0.2 s", render.RED)
    made_it = render.Take(make_replay(tmp_path / "model_2.npz"), MODEL)
    assert made_it.status(0.3) is None
    assert made_it.status(0.4) == ("finished", render.GREEN)


def test_a_foot_that_is_off_is_not_the_same_as_losing_it(tmp_path):
    roughly = render.Take(make_replay(tmp_path / "model_1.npz", off_at=0.1), MODEL)
    assert roughly.status(0.0) is None
    assert roughly.status(0.1) == roughly.status(0.4) == ("hand or foot off at 0.1 s", render.ORANGE)
    fell_later = render.Take(make_replay(tmp_path / "model_2.npz", off_at=0.1, lost_at=0.3), MODEL)
    assert fell_later.status(0.2) == ("hand or foot off at 0.1 s", render.ORANGE)
    assert fell_later.status(0.3) == ("lost it at 0.3 s", render.RED)


def test_the_gif_of_a_plain_motion_shows_the_time(tmp_path):
    clip = render.Take(make_replay(tmp_path / "clip.npz", plain=True), MODEL)
    assert (clip.title, clip.recording) == ("clip", None)
    assert clip.status(0.2) == ("0.20 s", render.BLACK)


def test_the_gif_reaches_the_end_of_the_motion(tmp_path):
    # 0.42 s falls between two of the GIF's pictures, which are 0.04 s apart
    take = render.Take(make_replay(tmp_path / "model_0.npz", seconds=0.42), MODEL)
    assert render.moments([take])[-1] >= take.seconds


def test_gifs_play_at_the_right_speed_side_by_side(tmp_path, monkeypatch):
    takes = [render.Take(make_replay(tmp_path / f"model_{i}.npz"), MODEL) for i in range(2)]
    drawn = []  # the second of the motion that each picture shows
    monkeypatch.setattr(render.Take, "status", lambda take, seconds: drawn.append(seconds))
    render.save(render.draw(takes, size=64, angle=40), tmp_path / "both.gif")
    assert drawn[::2] == pytest.approx(render.moments(takes))
    with Image.open(tmp_path / "both.gif") as gif:
        assert gif.size == (2 * 64 + render.GAP, 64)
        assert gif.info["loop"] == 0  # forever
        length = 0
        for frame in range(gif.n_frames):
            gif.seek(frame)
            length += gif.info["duration"]
    assert length == 400 + render.LAST_FRAME_MS


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
