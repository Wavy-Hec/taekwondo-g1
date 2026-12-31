"""cd ~/isaaclab-g1 && uv run --with pytest pytest ~/taekwondo-g1/test_blows.py

These need Isaac Lab's folder for PyTorch, but no simulation.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).parent))
import blows  # noqa: E402

STEP = 0.02  # s
NAMES = ["pelvis", "torso_link", "left_knee_link", "left_ankle_roll_link", "right_ankle_roll_link", "left_elbow_link"]


class Robot:
    """Stands still with its feet on the floor, and writes down the forces on it."""

    def __init__(self, robots):
        height, speed = torch.zeros(robots, len(NAMES), 3), torch.zeros(robots, len(NAMES), 3)
        self.data = SimpleNamespace(
            body_pos_w=SimpleNamespace(torch=height), body_lin_vel_w=SimpleNamespace(torch=speed)
        )
        self.permanent_wrench_composer = SimpleNamespace(set_forces_and_torques_index=self.write)
        self.forces = []

    def find_bodies(self, words):
        import re

        numbers = [i for i, name in enumerate(NAMES) if any(re.fullmatch(word, name) for word in words)]
        return numbers, [NAMES[i] for i in numbers]

    def write(self, forces, body_ids, is_global):
        assert is_global
        whole = torch.zeros(len(forces), len(NAMES), 3)
        whole[:, body_ids] = forces
        self.forces.append(whole)


def hit(robots, steps, change=lambda robot, step: None, **settings):
    torch.manual_seed(0)
    robot = Robot(robots)
    env = SimpleNamespace(num_envs=robots, device="cpu", step_dt=STEP, scene={"robot": robot})
    term = blows.Blows(SimpleNamespace(params={}), env)
    for step in range(steps):
        change(robot, step)
        term(env, None, **{"every": 1e9, "lands": 0.0, **settings})
    return torch.stack(robot.forces), term  # steps x robots x parts x 3


def test_without_kicks_and_opponents_nothing_happens():
    forces, _ = hit(50, 100)
    assert not forces.any()


def test_somebody_hits_it_every_few_seconds():
    forces, _ = hit(400, 500, every=2.0)  # 10 s
    pushed = forces.norm(dim=-1) > 0
    assert not pushed[:, :, [3, 4]].any()  # not at the feet, they stand on the floor
    begins = pushed[1:] & ~pushed[:-1]
    assert begins.sum().item() == pytest.approx(400 * 10 / 2, rel=0.1)
    assert forces[..., 2].abs().max() < 0.5 * forces.norm(dim=-1).max()  # mostly from the side


def test_blows_are_as_strong_as_the_measured_ones():
    _, term = hit(2000, 1)
    term.strike(torch.arange(2000), torch.zeros(2000, dtype=torch.long), torch.randn(2000, 3))
    impulse = term.force[:, 0].norm(dim=1) * term.left[:, 0] * STEP
    assert impulse.min() == pytest.approx(blows.IMPULSE[0], abs=0.1)
    assert impulse.max() == pytest.approx(blows.IMPULSE[1], abs=0.1)
    assert term.left[:, 0].unique().tolist() == list(range(blows.STEPS[0], blows.STEPS[1] + 1))


def kick(robot, step):
    """The right foot goes up and ahead from step 10 to 30. At the top it nearly stops, before it comes back."""
    robot.data.body_pos_w.torch[:, 4, 2] = 0.8 if 10 <= step < 30 else 0.05
    robot.data.body_lin_vel_w.torch[:, 4, 0] = {1: 5.0, 2: -5.0}.get(step // 10, 0.0) if step % 10 else 0.5


def test_a_landed_kick_pushes_the_foot_back():
    forces, _ = hit(1000, 60, kick, lands=0.5)
    foot = forces[:, :, 4]
    assert not forces[:, :, [0, 1, 2, 3, 5]].any()
    landed = foot.abs().sum(dim=(0, 2)) > 0
    assert landed.float().mean().item() == pytest.approx(0.5, abs=0.06)  # one chance for each kick, not for each step
    assert foot[..., 0].max() <= 0 and foot[..., 0].min() < -50  # against its way, and never on the way back
    longest = (foot.norm(dim=-1) > 0).sum(dim=0).max()
    assert longest == blows.STEPS[1]


def test_a_new_try_starts_without_a_blow():
    _, term = hit(10, 12, kick, lands=1.0)
    assert term.force.any()
    term.reset(torch.arange(5))
    assert not term.force[:5].any() and term.force[5:].any()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", *sys.argv[1:]]))
