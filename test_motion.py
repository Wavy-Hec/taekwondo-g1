# /// script
# requires-python = ">=3.11"
# dependencies = ["mujoco>=4.1,<5", "numpy", "pytest"]
# ///
"""uv run test_motion.py"""

import pickle
import sys

import numpy as np
import pytest

from check import run_checks
from convert import cut, on_the_floor, save
from g1 import Motion, load_model, load_motion, model_joints, poses, sole_heights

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
    return {name for name, (passed, _) in run_checks(motion, MODEL).items() if not passed}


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


def test_only_clips_at_30_fps_are_saved(tmp_path):
    motion = standing()
    motion.fps = 29.925  # GMR writes this for motion capture when the number of frames doesn't divide by 4
    save(motion, tmp_path / "kick.csv")
    motion.fps = 50.0
    with pytest.raises(SystemExit, match="50 fps"):
        save(motion, tmp_path / "kick.csv")


def test_gmr_files_load(tmp_path):
    motion = standing()
    saved = {"fps": 30, "root_pos": motion.root_pos, "root_rot": motion.root_quat, "dof_pos": motion.joints}
    (tmp_path / "gmr.pkl").write_bytes(pickle.dumps(saved))
    np.testing.assert_allclose(poses(load_motion(tmp_path / "gmr.pkl", MODEL), MODEL), poses(motion, MODEL))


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


def test_standing_still_passes():
    assert failed(on_the_floor(standing(), MODEL)) == set()


def test_broken_recordings_are_caught():
    motion = on_the_floor(standing(), MODEL)
    knee = motion.joint_names.index("left_knee_joint")

    sunk = on_the_floor(standing(), MODEL)
    sunk.root_pos[30, 2] -= 0.1
    assert "floor" in failed(sunk)

    bent = on_the_floor(standing(), MODEL)
    bent.joints[:, knee] = MODEL.joint("left_knee_joint").range[1] + 0.7
    assert "joint range" in failed(bent)

    glitch = on_the_floor(standing(), MODEL)
    glitch.joints[30:, knee] += 1.0  # one frame, 30 rad/s
    assert "joint speed" in failed(glitch)

    jump = on_the_floor(standing(), MODEL)
    jump.root_pos[30:, 0] += 0.5
    assert "body speed" in failed(jump)

    crossed = on_the_floor(standing(), MODEL)
    crossed.joints[:, motion.joint_names.index("left_shoulder_roll_joint")] = -1.0  # an arm through the body
    assert "self-contact" in failed(crossed)

    assert "length" in failed(on_the_floor(standing(frames=400), MODEL))
    assert failed(motion) == set()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
