# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pytest"]
# ///
"""uv run test_motion.py"""

import pickle
import re
import sys

import numpy as np
import pytest

import convert
from check import run_checks
from convert import (
    GRAVITY,
    HIGHEST_JUMP_M,
    LONGEST_JUMP_S,
    cut,
    in_frames,
    on_the_floor,
    other_jumps,
    played_at,
    save,
    with_real_jumps,
)
from g1 import Motion, center_heights, load_model, load_motion, model_joints, poses, sole_heights

MODEL = load_model()


def standing(frames=60):
    """The G1 standing still for two seconds."""
    pose = MODEL.key("stand").qpos
    return Motion(
        30.0,
        np.tile(pose[:3], (frames, 1)),
        np.tile(pose[[4, 5, 6, 3]], (frames, 1)),
        np.tile(pose[7:], (frames, 1)),
        model_joints(MODEL),
    )


def failed(motion):
    return {name: text for name, (passed, text) in run_checks(motion, MODEL).items() if not passed}


def test_joints_are_matched_by_name(tmp_path):
    motion = standing()
    motion.joints = motion.joints + np.linspace(0, 0.2, 29)  # a different angle on every joint
    order = np.random.default_rng(0).permutation(29)
    shuffled = Motion(
        30.0,
        motion.root_pos,
        motion.root_quat,
        motion.joints[:, order],
        [motion.joint_names[i] for i in order],
    )
    save(shuffled, tmp_path / "shuffled.csv")
    loaded = load_motion(tmp_path / "shuffled.csv", MODEL)
    np.testing.assert_allclose(poses(loaded, MODEL), poses(motion, MODEL), atol=1e-5)


def test_a_csv_without_names_is_refused(tmp_path):
    motion = standing()
    np.savetxt(
        tmp_path / "plain.csv", np.hstack([motion.root_pos, motion.root_quat, motion.joints]), delimiter=","
    )
    with pytest.raises(SystemExit, match="no joint names"):
        load_motion(tmp_path / "plain.csv", MODEL)


def test_every_clip_is_brought_to_30_fps():
    motion = standing(frames=101)
    motion.root_pos[:, 0] = np.arange(101) / 50  # walks at 1 m/s
    motion.fps = 50.0
    now = played_at(motion, speed=1)
    assert (now.fps, now.seconds) == (30, pytest.approx(motion.seconds))
    np.testing.assert_allclose(np.diff(now.root_pos[:, 0]) * 30, 1)  # still at 1 m/s


def test_slowing_down_changes_only_the_time():
    motion = standing()
    knee = motion.joint_names.index("left_knee_joint")
    motion.joints[:, knee] = np.linspace(0.3, 1.3, 60)
    slow = played_at(motion, speed=0.5)
    assert slow.seconds == pytest.approx(2 * motion.seconds)
    np.testing.assert_allclose(slow.joints[::2, knee], motion.joints[:, knee])


def test_turning_goes_the_short_way():
    motion = standing()
    half = np.linspace(0, 0.75, 60)  # half the angle, so the robot turns by 86 degrees
    motion.root_quat = np.stack([0 * half, 0 * half, np.sin(half), np.cos(half)], axis=1)
    smooth = played_at(motion, speed=0.7).root_quat
    motion.root_quat[30:] *= -1  # the same directions, written the other way
    np.testing.assert_allclose(np.abs(played_at(motion, speed=0.7).root_quat), np.abs(smooth), atol=1e-9)


def save_like_gmr(motion, path):
    """GMR starts with the second picture of the video. KungfuAthleteBot saves GMR's motions in MuJoCo's order."""
    if path.suffix == ".npz":
        np.savez(path, fps=30, qpos=poses(motion, MODEL)[1:])
    else:
        parts = {"root_pos": motion.root_pos, "root_rot": motion.root_quat, "dof_pos": motion.joints}
        path.write_bytes(pickle.dumps({"fps": 30} | {name: part[1:] for name, part in parts.items()}))


@pytest.mark.parametrize("file", ["kick.pkl", "278.npz"])
def test_motions_from_gmr_keep_the_time_of_the_video(tmp_path, file):
    motion = standing()
    motion.root_pos[:, 0] = np.arange(60) / 30  # each frame says which second of the video it is
    motion.root_quat = np.tile([0.1, 0.2, 0.3, 0.927], (60, 1))
    save_like_gmr(motion, tmp_path / file)
    loaded = load_motion(tmp_path / file, MODEL)
    np.testing.assert_allclose(poses(loaded, MODEL)[1:], poses(motion, MODEL)[1:], atol=1e-9)
    assert (loaded.fps, len(loaded)) == (30, len(motion))


def test_feet_end_up_on_the_floor():
    motion = standing()
    motion.root_pos = motion.root_pos + [3, -2, 0.4]
    placed = on_the_floor(motion, MODEL)
    np.testing.assert_allclose(placed.root_pos[0, :2], 0, atol=1e-9)
    assert abs(sole_heights(poses(placed, MODEL), MODEL).min()) < 1e-6


def test_cut_keeps_the_seconds_asked_for():
    motion = standing()
    motion.root_pos = motion.root_pos * 0
    motion.root_pos[:, 0] = np.arange(60) / 30  # each frame says which second it is
    kept = cut(motion, 0.5, 1.5).root_pos[:, 0]
    assert (kept[0], kept[-1]) == (0.5, 1.5)
    for end in (None, 8):
        with pytest.raises(SystemExit, match="leave nothing"):
            cut(standing(), 5, end)


def floating_jump(frames, height=0.1, drift=0.1):
    """A jump as it comes out of a video: too low for its time in the air, while the floor sinks away."""
    motion = on_the_floor(standing(frames=90), MODEL)
    motion.root_pos[30 : 31 + frames, 2] += height * np.sin(np.linspace(0, np.pi, frames + 1))
    motion.root_pos[:, 2] -= np.linspace(0, drift, 90)
    return motion, (30, 30 + frames)  # the last frame with the feet on the floor, and the next one


def heights(motion):
    """Of the lower foot, and of the center of mass above where it starts."""
    qpos = poses(motion, MODEL)
    center = center_heights(qpos, MODEL)
    return sole_heights(qpos, MODEL).min(axis=1), center - center[0]


def test_a_jump_follows_gravity():
    motion, jump = floating_jump(frames=12)  # gravity makes 0.4 s in the air 20 cm high
    foot, center = heights(with_real_jumps(motion, MODEL, [jump]))
    np.testing.assert_allclose(np.diff(center[30:43], 2) * 30**2, -GRAVITY)
    assert center.max() == pytest.approx(GRAVITY * 0.4**2 / 8)
    assert np.flatnonzero(foot > 1e-6).tolist() == list(range(31, 42))  # the timing stays


def test_a_jump_is_no_higher_than_the_robot_can():
    motion, jump = floating_jump(frames=24)  # gravity would make 0.8 s in the air 78 cm high
    real = with_real_jumps(motion, MODEL, [jump])
    foot, center = heights(real)
    assert center.max() == pytest.approx(HIGHEST_JUMP_M, abs=0.01)
    air = np.arange((foot > 1e-6).sum()) / 30
    fall, _, _ = np.polyfit(air, center[foot > 1e-6], 2)
    assert 2 * fall == pytest.approx(-GRAVITY, rel=0.02)
    assert real.seconds == pytest.approx(motion.seconds - 0.8 + LONGEST_JUMP_S, abs=1 / 30)


def test_a_second_jump_is_right_too():
    # the first one gets shorter, so the second one no longer starts exactly on a frame
    motion, first = floating_jump(frames=19)
    motion.root_pos[60:75, 2] += 0.4 * np.sin(np.linspace(0, np.pi, 15))
    foot, center = heights(with_real_jumps(motion, MODEL, [first, (60, 74)]))
    assert center[55:].max() == pytest.approx(GRAVITY * (14 / 30) ** 2 / 8, abs=0.005)
    assert foot.min() == pytest.approx(0, abs=1e-9)


def test_the_lower_foot_stands_on_the_floor_outside_jumps():
    motion, jump = floating_jump(frames=12)
    foot, _ = heights(with_real_jumps(motion, MODEL, [jump]))
    np.testing.assert_allclose(np.delete(foot, range(31, 42)), 0, atol=1e-9)
    foot, _ = heights(with_real_jumps(motion, MODEL, []))
    np.testing.assert_allclose(foot, 0, atol=1e-9)


def test_jumps_are_given_in_seconds_of_the_video(capsys):
    assert in_frames([(5.0, 5.8), (2.0, 2.4)], start=1, speed=1, length=200) == [(30, 42), (120, 144)]
    assert in_frames([(2.0, 2.4)], start=1, speed=0.5, length=200) == [(60, 84)]
    assert capsys.readouterr().out.splitlines() == [
        "The jump 5-5.8 takes 0.54 s instead of 0.80, or the body would have to rise more than 36 cm",
        "The jump 2-2.4 takes 0.54 s instead of 0.80, or the body would have to rise more than 36 cm",
    ]


@pytest.mark.parametrize(
    "jumps", [[(1.0, 5.0)], [(-1.0, 1.0)], [(1.5, 1.0)], [(0.5, 1.0), (0.9, 1.5)], [(0.5, 1.0)] * 2]
)
def test_jumps_that_cannot_be_are_refused(jumps):
    with pytest.raises(SystemExit, match="is not in the clip, or overlaps another"):
        in_frames(jumps, start=0, speed=1, length=60)
    in_frames([(0.5, 1.0), (1.0, 1.5)], start=0, speed=1, length=60)  # these only touch


def two_jumps():
    """On a floor that sinks by 10 cm, with a leg that swings up in the first jump."""
    motion, first = floating_jump(frames=12, height=0.2)
    motion.root_pos[60:71, 2] += 0.3 * np.sin(np.linspace(0, np.pi, 11))
    hip = motion.joint_names.index("left_hip_pitch_joint")
    motion.joints[:, hip] -= np.interp(range(90), [30, 42], [0, 1.5])
    return on_the_floor(motion, MODEL), [first, (60, 70)]


def test_wrong_heights_in_the_recording_do_not_matter():
    motion, jumps = two_jumps()
    repaired = with_real_jumps(motion, MODEL, jumps)
    motion.root_pos[:, 2] += np.random.default_rng(0).uniform(-0.3, 0.3, 90)
    np.testing.assert_allclose(with_real_jumps(motion, MODEL, jumps).root_pos, repaired.root_pos, atol=1e-9)


def test_other_moments_in_the_air_are_found():
    motion, (first, second) = two_jumps()
    assert (
        other_jumps(motion, MODEL, [first, second]) == []
    )  # and the floor that sinks is not mistaken for one
    (flight,) = other_jumps(motion, MODEL, [first])
    assert (flight.first, flight.last) == (pytest.approx(60, abs=1), pytest.approx(70, abs=1))
    assert flight.rise == pytest.approx(0.3, abs=0.03)
    assert flight.gravity == pytest.approx(GRAVITY * ((flight.last - flight.first) / 30) ** 2 / 8)
    half_a_second_late = [(first + 15, last + 15) for first, last in (first, second)]
    assert len(other_jumps(motion, MODEL, half_a_second_late)) == 2


@pytest.fixture
def run_convert(tmp_path, monkeypatch):
    def run(motion, *options):
        """From GMR's file to a clip to train on."""
        save_like_gmr(motion, tmp_path / "kick.pkl")
        files = [str(tmp_path / name) for name in ("kick.pkl", "kick.csv")]
        monkeypatch.setattr(sys, "argv", ["convert.py", *files, *options])
        convert.main()
        return load_motion(tmp_path / "kick.csv", MODEL)

    return run


@pytest.mark.parametrize(("start", "speed"), [(0, 1), (0.4, 1), (0, 0.8), (0.4, 0.8)])
def test_a_jumping_kick_goes_the_whole_way(run_convert, capsys, start, speed):
    motion, _ = two_jumps()
    jumps = ["--jumps", "1-1.4", "--jumps", "2-2.33"]  # in the video's seconds, whatever the start and speed
    clip = run_convert(motion, "--start", str(start), "--end", "2.8", "--speed", str(speed), *jumps)
    assert "in the air" not in capsys.readouterr().out  # both jumps are known
    assert clip.seconds == pytest.approx((2.8 - start) / speed, abs=0.04)

    foot, center = heights(clip)
    for up, down in ((1, 1.4), (2, 2.33)):
        first, last = (round((second - start) / speed * 30) for second in (up, down))
        np.testing.assert_allclose(np.diff(center[first : last + 1], 2) * 30**2, -GRAVITY, atol=0.01)
        assert foot[first + 1 : last].min() > 0.01
        foot[first + 1 : last] = 0
    np.testing.assert_allclose(foot, 0, atol=1e-5)  # in all other frames, also right before and after a jump


def test_a_forgotten_jump_is_told_in_the_time_of_the_video(run_convert, capsys):
    motion, _ = two_jumps()
    run_convert(motion, "--start", "0.4", "--speed", "0.5", "--jumps", "1-1.4")
    out = capsys.readouterr().out
    (told,) = re.findall(r"in the air at ([\d.]+)-([\d.]+) s", out)
    assert [float(second) for second in told] == pytest.approx([2, 2.33], abs=0.05)
    assert (
        "read its times off the video" in out
    )  # because these come from the recording, which is often wrong


def test_standing_still_passes():
    assert failed(on_the_floor(standing(), MODEL)) == {}


def test_broken_recordings_are_caught():
    """And the text says how much would still be fine."""
    motion = on_the_floor(standing(), MODEL)
    knee = motion.joint_names.index("left_knee_joint")

    sunk = on_the_floor(standing(), MODEL)
    sunk.root_pos[30, 2] -= 0.1
    assert "(limit -5 cm)" in failed(sunk)["floor"]

    bent = on_the_floor(standing(), MODEL)
    bent.joints[:, knee] = MODEL.joint("left_knee_joint").range[1] + 0.7
    assert "(limit 30°)" in failed(bent)["joint range"]

    glitch = on_the_floor(standing(), MODEL)
    glitch.joints[30:, knee] += 1.0  # one frame, 30 rad/s
    assert "(limit 100%)" in failed(glitch)["joint speed"]

    jump = on_the_floor(standing(), MODEL)
    jump.root_pos[30:, 0] += 0.5
    assert "(limit 4 m/s)" in failed(jump)["body speed"]

    crossed = on_the_floor(standing(), MODEL)
    crossed.joints[:, motion.joint_names.index("left_shoulder_roll_joint")] = -1.0  # an arm through the body
    assert "(limit 3 cm)" in failed(crossed)["self-contact"]

    quick = on_the_floor(standing(), MODEL)
    quick.root_pos[30:, 2] += 0.25  # in one frame, so a robot that is 0.04 s late is still down
    assert "(training ends a try at 25 cm)" in failed(quick)["hands and feet"]

    assert "(limit 60 s)" in failed(on_the_floor(standing(frames=2000), MODEL))["length"]
    assert failed(motion) == {}


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
