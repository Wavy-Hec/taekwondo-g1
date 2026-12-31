# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pillow", "pytest"]
# ///
"""uv run test_motion.py"""

import pickle
import sys
from collections import Counter

import numpy as np
import pytest
from PIL import Image, ImageSequence

import render  # before the others, because it tells MuJoCo how to draw
import check
import convert
import drill
import film
import moves
import routine
from g1 import COLUMNS, FEET, JOINTS, MODEL, Motion, foot_height, load_motion, play, turned

STAND = MODEL.key("stand").qpos
KNEE, HIP = COLUMNS.index("left_knee_joint"), COLUMNS.index("left_hip_pitch_joint")


def standing(frames=60):
    return Motion(30, np.tile(STAND, (frames, 1)))


def save_like_gmr(motion, path):
    """GMR leaves out a video's first picture. KungfuAthleteBot's clips were made with it."""
    qpos = motion.qpos[1:]
    if path.suffix == ".npz":
        np.savez(path, fps=30, qpos=qpos)
    else:
        parts = {"root_pos": qpos[:, :3], "root_rot": qpos[:, [4, 5, 6, 3]], "dof_pos": qpos[:, 7:]}
        path.write_bytes(pickle.dumps({"fps": 30, **parts}))


@pytest.fixture
def run_convert(tmp_path, monkeypatch):
    def run(motion, options=""):
        save_like_gmr(motion, tmp_path / "kick.pkl")
        files = [str(tmp_path / name) for name in ("kick.pkl", "kick.csv")]
        monkeypatch.setattr(sys, "argv", ["convert.py", *files, *options.split()])
        convert.main()
        return load_motion(tmp_path / "kick.csv")

    return run


def test_joints_are_matched_by_name(tmp_path):
    motion = standing()
    motion.qpos[:, 7:] += np.linspace(0, 0.2, 29)  # a different angle on every joint
    convert.save(motion, tmp_path / "kick.csv")
    rows = [line.split(",") for line in (tmp_path / "kick.csv").read_text().splitlines()]
    order = np.random.default_rng(0).permutation(len(rows[0]))
    (tmp_path / "shuffled.csv").write_text("\n".join(",".join(row[i] for i in order) for row in rows))
    np.testing.assert_allclose(load_motion(tmp_path / "shuffled.csv").qpos, motion.qpos, atol=1e-5)


@pytest.mark.parametrize(("file", "reason"), [("plain.csv", "no joint names"), ("kick.bvh", "expected a .pkl")])
def test_other_files_are_refused(tmp_path, file, reason):
    np.savetxt(tmp_path / file, standing().qpos, delimiter=",")
    with pytest.raises(SystemExit, match=reason):
        load_motion(tmp_path / file)


def test_another_robot_is_refused(tmp_path):
    (tmp_path / "kick.pkl").write_bytes(pickle.dumps({"fps": 30, "dof_pos": np.zeros((60, 43))}))
    with pytest.raises(SystemExit, match="other joints"):
        load_motion(tmp_path / "kick.pkl")


@pytest.mark.parametrize("file", ["kick.pkl", "278.npz"])
def test_gmr_files_keep_the_time_of_the_video(tmp_path, file):
    motion = standing()
    motion.qpos[:, 0] = np.arange(60) / 30  # each frame says which second of the video it is
    motion.qpos[:, 3:7] = [0.927, 0.1, 0.2, 0.3]
    save_like_gmr(motion, tmp_path / file)
    loaded = load_motion(tmp_path / file)
    assert (loaded.fps, len(loaded.qpos)) == (30, 60)
    np.testing.assert_allclose(loaded.qpos[1:], motion.qpos[1:])


def test_recordings_from_amass(tmp_path):
    motion = standing(3)
    motion.qpos[:, 3:7] = [0.927, 0.1, 0.2, 0.3]
    motion.qpos[:, 7:] += np.linspace(0, 0.2, 29)
    np.save(tmp_path / "kick.npy", motion.qpos[:, [0, 1, 2, 4, 5, 6, 3, *range(7, 36)]])  # x y z w
    loaded = load_motion(tmp_path / "kick.npy")
    assert loaded.fps == 120
    np.testing.assert_allclose(loaded.qpos, motion.qpos)


@pytest.mark.parametrize("file", ["kick.csv", "kick.pkl", "kick.npz"])
def test_motions_are_loaded_the_way_mujoco_wants_them(tmp_path, file):
    motion = standing()._replace(qpos=standing().qpos.astype(np.float32))
    save = convert.save if file == "kick.csv" else save_like_gmr
    save(motion, tmp_path / file)
    qpos = load_motion(tmp_path / file).qpos
    assert qpos.dtype == float and qpos.flags.c_contiguous  # each pose in one piece


def test_cut_keeps_the_seconds_asked_for():
    motion = standing()
    motion.qpos[:, 0] = np.arange(60) / 30
    kept = convert.cut(motion, 0.5, 1.5).qpos[:, 0]
    assert (kept[0], kept[-1]) == (0.5, 1.5)


def test_turning_goes_the_short_way():
    half = np.linspace(0, 0.75, 60)  # half the angle, so the robot turns by 86 degrees
    qpos = standing().qpos
    qpos[:, 3:7] = np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], axis=1)
    smooth = convert.retime(qpos, np.arange(60) / 20).qpos
    np.testing.assert_allclose(np.linalg.norm(smooth[:, 3:7], axis=1), 1)
    qpos[30:, 3:7] *= -1  # the same directions, written the other way
    np.testing.assert_allclose(convert.retime(qpos, np.arange(60) / 20).qpos, smooth)


def test_the_feet_end_up_on_the_floor(run_convert):
    motion = standing()
    motion.qpos[:, :3] += [3, -2, 0.4]
    motion.qpos[20:30, 2] += 0.3
    place = np.tile([0, 0, STAND[2]], (60, 1))
    np.testing.assert_allclose(run_convert(motion, "--jumps").qpos[:, :3], place, atol=0.005)
    place[20:30, 2] += 0.3  # without --jumps, the clip only moves as a whole
    np.testing.assert_allclose(run_convert(motion).qpos[:, :3], place, atol=0.005)


def test_a_clip_is_turned_towards_the_opponent(run_convert):
    motion = standing()
    motion.qpos[:, 1] = np.linspace(0, 1, 60)  # it walks sideways to its left, where the opponent stands
    clip = run_convert(motion, "--ahead 90")
    assert clip.qpos[-1, :2] == pytest.approx([1, 0], abs=0.02)
    assert routine.heading(clip.qpos[0]) == pytest.approx(-np.pi / 2)


def test_turning_to_the_left():
    qpos = np.tile(STAND, (2, 1))
    qpos[1, 0] = 1
    after = turned(qpos, np.pi / 2)
    assert after[1, :2] == pytest.approx([0, 1])
    assert routine.heading(after[0]) == pytest.approx(np.pi / 2)
    assert qpos[1, 0] == 1  # the motion itself stays as it was


def heights(motion):
    """Of the lower foot, and of the center of mass above where it starts."""
    center = np.array([data.subtree_com[0][2] for data in play(motion)])
    return foot_height(motion), center - center[0]


def test_jumps_follow_gravity(run_convert, capsys):
    motion = standing(90)
    motion.qpos[33:46, 2] += 0.2 * np.sin(np.linspace(0, np.pi, 13))  # the recording is 0.1 s late
    motion.qpos[54:67, 2] += 0.3 * np.sin(np.linspace(0, np.pi, 13))
    motion.qpos[:, 2] -= np.linspace(0, 0.1, 90)  # and its floor sinks
    motion.qpos[:, HIP] -= np.interp(range(90), [30, 42], [0, 1.5])  # a leg swings up
    clip = run_convert(motion, "--start 0.2 --end 2.6 --speed 0.8 --jumps 1.8-2.2 --jumps 1-1.4")
    assert capsys.readouterr().out.count("\n") == 1  # both jumps are known and short enough, so no warnings
    assert clip.seconds == pytest.approx(3)
    foot, center = heights(clip)
    for first, last in ((30, 45), (60, 75)):  # 1-1.5 and 2-2.5 s, at this speed and from this start
        fall = np.diff(center[first : last + 1], 2) * 30**2
        np.testing.assert_allclose(fall, -9.81, atol=0.01)
        assert foot[first + 1 : last].min() > 0.01
        foot[first + 1 : last] = 0
    np.testing.assert_allclose(foot, 0, atol=1e-5)  # on the floor in all other frames


def test_a_long_jump_gets_shorter(run_convert, capsys):
    clip = run_convert(standing(120), "--jumps 1-1.8 2.2-2.6")
    assert "The jump 1-1.8 is cut to 0.54 s" in capsys.readouterr().out
    assert clip.seconds == pytest.approx(119 / 30 - 0.8 + 0.54, abs=1 / 30)
    foot, center = heights(clip)
    assert foot.min() == pytest.approx(0, abs=1e-5)
    assert center[:50].max() == pytest.approx(0.36, abs=0.005)
    assert center[50:].max() == pytest.approx(9.81 * 0.4**2 / 8, abs=0.005)


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        ("--jumps 1-5", "not in the clip, or overlaps"),
        ("--jumps 1.5-1", "not in the clip, or overlaps"),
        ("--jumps 0.5-1 0.9-1.5", "not in the clip, or overlaps"),
        ("--jumps 0.1-0.5 --start 0.3", "not in the clip, or overlaps"),
        ("--start 5", "leave nothing"),
        ("--start -1", "leave nothing"),
        ("--end -1", "leave nothing"),
        ("--speed 0", "2"),  # the exit code for wrong options
    ],
)
def test_impossible_options_are_refused(run_convert, options, reason):
    with pytest.raises(SystemExit, match=reason):
        run_convert(standing(), options)


def test_a_forgotten_jump_is_named(run_convert, capsys):
    motion = standing(90)
    motion.qpos[55:66, 2] += 0.3
    motion.qpos[80:, 2] += 0.3
    run_convert(motion, "--start 0.2 --speed 0.8 --jumps 0.5-0.8")
    printed = capsys.readouterr().out
    assert "in the air at 1.80-2.20 s" in printed
    assert "in the air at 2.63-2.95 s" in printed  # up to the last frame, not further


@pytest.fixture
def run_check(tmp_path, monkeypatch, capsys):
    """Runs check.py, and returns its exit code and what it prints."""

    def run(motion):
        convert.save(motion, tmp_path / "kick.csv")
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["check.py", "kick.csv"])
        code = 0
        try:
            check.main()
        except SystemExit as stop:
            code = stop.code
        return code, [line.rstrip() for line in capsys.readouterr().out.splitlines()]

    return run


def test_standing_still_passes(run_check):
    code, printed = run_check(standing())
    assert code == 0
    assert not any("LOOK" in line for line in printed)


@pytest.mark.parametrize(
    ("name", "frames", "column", "change"),
    [
        ("foot in the floor", 30, 2, -0.1),
        ("joint past its range", slice(None), KNEE, 3.6),
        ("motor speed", slice(30, None), KNEE, 1),
        ("body speed", slice(30, None), 0, 0.5),
        ("0.04 s late", slice(30, None), HIP, -1),
        ("0.04 s late", slice(30, None), COLUMNS.index("left_shoulder_pitch_joint"), -1.5),
        ("parts overlap", slice(None), COLUMNS.index("left_shoulder_roll_joint"), -1.2),
    ],
)
def test_broken_recordings_are_caught(name, frames, column, change):
    motion = standing()
    motion.qpos[frames, column] += change
    assert name in {name for name, limit, _, value, *_ in check.run_checks(motion) if value > limit}


CHECKS = """\
kick.csv: 2.0 s, highest foot 0.18 m, left, at 1.5 s

                               worst  limit         at
  LOOK  foot in the floor       10.2      5 cm    1.0 s
  ok    joint past its range     0.0     30 °     0.0 s  left_hip_pitch_joint
  LOOK  motor speed            150.0    100 %     1.5 s  left_knee_joint
  ok    body speed               3.0      4 m/s   1.0 s
  ok    0.04 s late             17.5     25 cm    1.5 s  left_ankle_roll_link
  ok    parts overlap            0.0      3 cm    0.0 s
"""


def test_the_table_of_checks(run_check):
    motion = standing(61)
    motion.qpos[30, 2] -= 0.1  # in 1/30 s, so at 3 m/s
    motion.qpos[45:, KNEE] += 1  # 30 rad/s, and the knee's motor reaches 20
    assert run_check(motion) == (1, CHECKS.splitlines())


def test_a_missing_number_does_not_pass(run_check):
    motion = standing()
    motion.qpos[30, KNEE] = np.nan
    assert run_check(motion)[0] == 1


def test_top_speeds():
    assert Counter(map(check.top_speed, JOINTS)) == {20: 4, 32: 5, 22: 4, 37: 16}


def save_replay(path, seconds=0.4, lost_at=-1.0, off_at=-1.0):
    """What replay.py saves for a robot that stands still, but with the joints in a random order."""
    path.parent.mkdir(exist_ok=True)
    order = np.random.default_rng(0).permutation(29)
    parts = {"body_pos_w": [STAND[:3]], "body_quat_w": [STAND[3:7]], "joint_pos": STAND[7:][order]}
    parts = {name: np.stack([part] * (round(seconds * 50) + 1)) for name, part in parts.items()}
    np.savez(
        path,
        **parts,
        **{f"motion_{name}": part + 0.01 for name, part in parts.items()},
        joint_names=[JOINTS[i] for i in order],
        body_names=["pelvis"],
        fps=50.0,
        iteration=5000,
        lost_at=lost_at,
        off_at=off_at,
    )
    return path


def test_a_replay_has_the_robot_and_the_motion(tmp_path):
    clip = render.Clip(save_replay(tmp_path / "model_5000.npz"))
    assert (clip.title, clip.robot.seconds) == ("5,000 iterations", 0.4)
    np.testing.assert_allclose(clip.robot.qpos[0], STAND)
    np.testing.assert_allclose(clip.blue.qpos[0], STAND + 0.01)


@pytest.mark.parametrize(
    ("lost_at", "off_at", "labels"),
    [
        (-1, -1, ["", "", "finished"]),
        (0.2, -1, ["", "failed at 0.2 s", "failed at 0.2 s"]),
        (-1, 0.2, ["", "hand or foot off at 0.2 s", "hand or foot off at 0.2 s"]),
        (0.4, 0.2, ["", "hand or foot off at 0.2 s", "failed at 0.4 s"]),
    ],
)
def test_labels(tmp_path, lost_at, off_at, labels):
    clip = render.Clip(save_replay(tmp_path / "model_1.npz", lost_at=lost_at, off_at=off_at))
    assert [clip.result(second)[0] for second in (0, 0.2, 0.4)] == labels


def test_the_robot_has_a_shadow_everywhere():
    scene, pictures = render.Scene(size=240), []
    for forward in (0, 10):  # the tiles look the same every 2 m
        motion = standing(1)
        motion.qpos[:, 0] += forward
        scene.aim(motion, angle=40)
        pictures.append(np.asarray(scene.picture(motion.qpos[0], motion.qpos[0], show_blue=False), dtype=float))
    different = np.abs(pictures[0] - pictures[1]).max(axis=2) > 20
    assert different.sum() < 200  # it's 480 without the shadow


def test_a_tile_is_1_m_wide():
    scene, corners = render.Scene(size=48), []
    for forward in (0, 1, 2):
        motion = standing(1)
        motion.qpos[:, 0] += forward
        scene.aim(motion, angle=0)
        corners.append(np.asarray(scene.picture(motion.qpos[0], motion.qpos[0], show_blue=False))[-1, 0, 0])
    assert corners[0] == corners[2] != corners[1]


def test_gifs_play_at_the_right_speed_side_by_side(tmp_path, monkeypatch):
    drawn, result = [], render.Clip.result
    monkeypatch.setattr(render.Clip, "result", lambda clip, second: drawn.append(second) or result(clip, second))
    replays = [save_replay(tmp_path / run / "model_1.npz", seconds=0.1) for run in "ab"]
    monkeypatch.setattr(sys, "argv", ["render.py", *map(str, replays), "--together", str(tmp_path / "ab.gif")])
    render.main()
    assert drawn[::2] == pytest.approx([0, 0.04, 0.08, 0.1])
    with Image.open(tmp_path / "ab.gif") as gif:
        assert gif.size == (2 * 256 + render.GAP, 256)
        lengths = [picture.info["duration"] for picture in ImageSequence.Iterator(gif)]
    assert sum(lengths) == 3 * 40 + render.LAST_PICTURE


def test_only_the_jump_is_in_slow_motion():
    motion = standing(31)  # 1 s
    motion.qpos[12:19, 2] += 0.2  # in the air from 0.4 to 0.6 s
    times = film.moments(motion)
    slow = [second for second, in_the_air in times if in_the_air]
    assert 0.38 < min(slow) and max(slow) < 0.62
    assert len(slow) == pytest.approx(film.SLOW * 0.2 * film.FPS, abs=3)
    assert times[0] == (0, False) and times[-1] == (1, False)


def test_with_two_robots_the_kicks_are_in_slow_motion():
    kick = standing(31)
    kick.qpos[12:19, HIP] -= 1.5  # the leg is up from 0.4 to 0.6 s
    slow = [second for second, kicking in film.moments(standing(31), kick) if kicking]
    assert 0.38 < min(slow) and max(slow) < 0.62


def test_two_robots_wear_blue_and_red():
    robots = [standing(2), drill.facing(standing(2), 1.2)]
    picture = np.asarray(film.film(robots, size=120, angle=-90, distance=3.5)[0], dtype=int)
    red, green, blue = picture.transpose(2, 0, 1)
    for more, less, side in ((blue, red, slice(None, 60)), (red, blue, slice(60, None))):
        colored = (more > less + 40) & (more > green + 40)
        assert colored[:, side].sum() > 20  # the first robot is on the left and wears blue
        assert colored.sum() == colored[:, side].sum()


def test_a_pose_between_two_frames():
    motion = Motion(30, standing(2).qpos.astype(np.float32))  # as in the files from replay.py
    motion.qpos[1, KNEE] += 0.2
    assert film.pose_at(MODEL, motion, 0.25 / 30)[KNEE] == pytest.approx(STAND[KNEE] + 0.05, abs=1e-6)


def test_a_bow_keeps_its_balance_and_comes_back_up():
    bow = routine.bow()
    assert bow.qpos[[0, -1]] == pytest.approx(np.tile(STAND, (2, 1)), abs=1e-6)
    leans = [np.degrees(np.arccos(data.body("pelvis").xmat[8])) for data in play(bow)]
    assert max(leans) == pytest.approx(routine.LEAN, abs=0.1)
    for pose in bow.qpos:
        feet, center = routine.feet_and_center(pose)
        assert feet == pytest.approx(routine.START_FEET, abs=1e-6)  # they stay where they are
        assert center[0] - feet[0] == pytest.approx(routine.START_AHEAD, abs=0.002)


def test_a_move_goes_on_where_the_last_one_ended():
    last, ahead = STAND.copy(), standing(11)
    last[:2] = 3, -2
    last[3:7] = np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)  # turned to the left
    ahead.qpos[:, 0] += np.linspace(5, 6, 11)
    moved = routine.go_on_from(last, ahead)
    assert moved.qpos[[0, -1], :2] == pytest.approx(np.array([[3, -2], [3, -1]]))
    assert routine.heading(moved.qpos[-1]) == pytest.approx(np.pi / 2)


def test_between_two_moves_nothing_is_too_fast_and_a_foot_stays_on_the_floor():
    first = STAND.copy()
    first[KNEE] += 1
    first[HIP] -= 2
    poses = routine.change(STAND, first)
    steps = np.abs(np.diff(np.vstack([STAND, poses, first])[:, 7:], axis=0)).max()
    assert steps * routine.FPS < 1.6 * routine.FASTEST  # it's slower at both ends, so faster in the middle
    assert foot_height(Motion(30, poses)) == pytest.approx(0, abs=1e-6)


def test_a_routine_has_all_its_moves(tmp_path, monkeypatch, capsys):
    convert.save(standing(31), tmp_path / "kick.csv")
    words = ["routine.py", "bow", str(tmp_path / "kick.csv"), "bow", "--save", str(tmp_path / "all.csv")]
    monkeypatch.setattr(sys, "argv", words)
    routine.main()
    whole = load_motion(tmp_path / "all.csv")
    assert whole.seconds == pytest.approx(2 * routine.bow().seconds + 1 + 2 * routine.SHORTEST, abs=0.05)
    assert "Look at it next" in capsys.readouterr().out


def test_every_move_starts_on_its_second():
    kick = standing(31)
    kick.qpos[:, 0] += np.linspace(5, 6, 31)
    kick.qpos[:, KNEE] += 1
    both = drill.on_the_clock([(0, standing(31)), (3, kick)])
    assert both.seconds == pytest.approx(4)
    np.testing.assert_allclose(both.qpos[30:70], np.tile(STAND, (40, 1)))  # it waits
    np.testing.assert_allclose(both.qpos[90:, KNEE], STAND[KNEE] + 1)
    np.testing.assert_allclose(both.qpos[90:, 0], np.linspace(0, 1, 31), atol=1e-9)  # from where it stood


def test_a_move_that_starts_too_early_is_refused():
    with pytest.raises(SystemExit, match="1.2 s is too early. The robot is ready at 1.43 s"):
        drill.on_the_clock([(0, standing(32)), (1.2, standing(31))])
    assert drill.on_the_clock([(0, standing(32)), (1.43, standing(31))]).seconds == pytest.approx(73 / 30)


def test_the_defender_faces_the_attacker():
    walk = standing(31)
    walk.qpos[:, 0] = np.linspace(0, 0.5, 31)
    moved = drill.facing(walk, 2)
    assert moved.qpos[[0, -1], :2] == pytest.approx(np.array([[2, 0], [1.5, 0]]))
    assert abs(routine.heading(moved.qpos[0])) == pytest.approx(np.pi)


def test_the_gap_between_two_robots():
    walk = standing(31)
    walk.qpos[15, 0] += 0.3
    near, far = (drill.closest(walk, drill.facing(standing(31), distance)) for distance in (1.2, 1.7))
    assert (near.second, far.second) == (0.5, 0.5)
    assert far.meters - near.meters == pytest.approx(0.5, abs=0.01)
    assert drill.closest(walk, drill.facing(standing(31), 0.2)).meters < 0  # inside each other


def test_a_drill_has_two_motions_of_the_same_length(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    convert.save(standing(31), "kick.csv")
    words = "--attacker 0=bow 4=kick.csv --defender 0=bow --distance 1.5"
    monkeypatch.setattr(sys, "argv", ["drill.py", *words.split()])
    drill.main()
    attacker, defender = (load_motion(f"{name}.csv") for name in ("attacker", "defender"))
    assert attacker.seconds == defender.seconds == pytest.approx(5)
    assert defender.qpos[0, 0] == pytest.approx(1.5)
    assert "closest" in capsys.readouterr().out


def test_a_mirrored_move_uses_the_other_side():
    kick = standing(3)
    kick.qpos[:, 1] = [0, 0.1, 0.2]  # it goes to the left
    kick.qpos[1, [KNEE, HIP]] += [0.5, -0.8]
    kick.qpos[1, COLUMNS.index("left_hip_roll_joint")] += 0.3
    kick.qpos[1, 3:7] = np.array([1, 0.1, 0.2, 0.3]) / np.sqrt(1.14)
    other = moves.mirror(kick)
    left, right = ([data.body(foot).xpos.copy() for data in play(motion)] for motion, foot in zip((kick, other), FEET))
    np.testing.assert_allclose(right, np.array(left) * [1, -1, 1], atol=1e-6)
    np.testing.assert_allclose(moves.mirror(other).qpos, kick.qpos, atol=1e-12)


def test_waiting_is_cut_off():
    motion = standing(121)
    motion.qpos[45:, KNEE] += np.minimum(np.arange(76) / 30, 0.5)  # it only moves from 1.5 to 2 s
    short = moves.without_waiting(motion)
    assert short.seconds == pytest.approx(0.5 + 2 * moves.MARGIN, abs=0.07)
    assert short.qpos[0, KNEE] == STAND[KNEE] and short.qpos[-1, KNEE] == pytest.approx(STAND[KNEE] + 0.5)


@pytest.fixture
def kick():
    """It starts and ends in another pose than the guard, goes ahead and turns to the left."""
    motion = standing(31)
    motion.qpos[:, 0] = np.linspace(2, 2.5, 31)
    motion.qpos[:, KNEE] += 0.4
    half = np.linspace(0, 0.3, 31)
    motion.qpos[:, 3:7] = np.stack([np.cos(half), 0 * half, 0 * half, np.sin(half)], axis=1)
    return motion


def test_a_move_goes_from_guard_to_guard(kick):
    whole = moves.from_guard_to_guard(kick, STAND)
    np.testing.assert_allclose(whole.qpos[0], STAND, atol=1e-9)
    np.testing.assert_allclose(whole.qpos[-1, 7:], STAND[7:], atol=1e-9)
    assert whole.qpos[-1, :2] == pytest.approx([0.5, 0]) and routine.heading(whole.qpos[-1]) == pytest.approx(0.6)
    assert np.abs(np.diff(whole.qpos[:, 7:], axis=0)).max() * 30 < 1.6 * routine.FASTEST


def test_a_move_can_begin_with_a_turn():
    ahead = standing(61)
    ahead.qpos[:, 0] = 1 + np.linspace(0, 1, 61)  # one meter ahead in 2 s
    left = moves.with_turn(ahead, np.pi / 2)
    np.testing.assert_allclose(left.qpos[0], ahead.qpos[0], atol=1e-12)
    faces = np.array([routine.heading(pose) for pose in left.qpos])
    done = round(moves.TURN * 30)
    assert faces[done:] == pytest.approx(np.pi / 2) and 0 < faces[done // 2] < np.pi / 2
    assert np.abs(np.diff(faces)).max() < 1.6 * np.pi / 2 / done  # not at once
    np.testing.assert_allclose(left.qpos[-1, :2], [1, 1], atol=1e-9)  # it went to the left from where it stood
    np.testing.assert_allclose(left.qpos[:, 2], ahead.qpos[:, 2])


def test_the_moves_of_a_sequence_begin_with_turns_to_both_sides():
    ways = moves.sequence({"wait": standing(20)}, 60, np.random.default_rng(0))
    faces = np.degrees([routine.heading(pose) for pose in ways.qpos])
    changes = np.diff(faces[np.flatnonzero(np.abs(np.diff(faces)) < 1e-9)])  # between the moments without a turn
    changes = (changes[np.abs(changes) > 1e-6] + 180) % 360 - 180
    assert 15 < changes.max() <= moves.MOST + 1e-6 and -moves.MOST - 1e-6 <= changes.min() < -15


def test_moves_in_random_order(kick):
    known = {"kick": moves.from_guard_to_guard(kick, STAND), "wait": standing(20)}
    one, again, other = (moves.sequence(known, 20, np.random.default_rng(seed)) for seed in (0, 0, 1))
    np.testing.assert_array_equal(one.qpos, again.qpos)
    assert one.qpos.shape != other.qpos.shape or not np.allclose(one.qpos, other.qpos)
    assert 20 <= one.seconds < 23
    steps = np.linalg.norm(np.diff(one.qpos[:, :2], axis=0), axis=1)
    assert steps.max() < 0.03  # it goes on where the last move ended
    assert np.abs(np.diff(one.qpos[:, 7:], axis=0)).max() * 30 < 1.6 * routine.FASTEST


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
