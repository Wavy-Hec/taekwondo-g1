"""cd ~/isaaclab-g1 && uv run --with pytest pytest ~/taekwondo-g1/test_aim.py

The aiming needs Isaac Lab. The last two tests run its simulation on the processor, which takes about a minute.
"""

import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("isaaclab")
sys.path.insert(0, str(Path(__file__).parent))
from rsl_rl.models import MLPModel  # noqa: E402
from tensordict import TensorDict  # noqa: E402

import aim  # noqa: E402
import aim_score  # noqa: E402
import aim_task  # noqa: E402
import chooser  # noqa: E402
import ghost  # noqa: E402
import runs  # noqa: E402

STEP = 0.02  # s


def network(sizes=(25, 13)):
    """The chooser as rsl_rl builds it, for eight numbers that it sees."""
    torch.manual_seed(0)
    return MLPModel(
        looks(1.0), {"actor": ["chooser"]}, "actor", len(sizes),
        network_cfg={"class_name": "chooser:OnlyWhenFree", "hidden_dims": [32, 32], "activation": "elu"},
        distribution_cfg={"class_name": "chooser:Choices", "sizes": list(sizes)},
    )  # fmt: skip


def looks(free, robots=1000):
    seen = torch.cat([torch.full((robots, 1), free), torch.randn(robots, 7)], dim=1)
    return TensorDict({"chooser": seen}, batch_size=[robots])


def test_every_choice_can_be_picked_and_nothing_else():
    picked = network((3, 2))(looks(1.0), stochastic_output=True)
    assert picked.shape == (1000, 2)
    assert picked[:, 0].unique().tolist() == [0, 1, 2] and picked[:, 1].unique().tolist() == [0, 1]


def test_the_chance_of_a_choice_is_that_of_both_answers_together():
    questions = chooser.Choices(2, [2, 2])
    questions.update(torch.log(torch.tensor([[0.25, 0.75, 0.5, 0.5]])))
    assert questions.log_prob(torch.tensor([[1.0, 0.0]])).exp().item() == pytest.approx(0.375)
    assert questions.deterministic_output(torch.tensor([[1.0, 3.0, 2.0, 0.0]])).tolist() == [[1.0, 0.0]]
    assert questions.entropy.item() == pytest.approx(math.log(2) - 0.25 * math.log(0.25) - 0.75 * math.log(0.75))
    same = (questions.numbers,)
    other = (torch.log(torch.tensor([[0.5, 0.5, 0.25, 0.75]])),)
    assert questions.kl_divergence(same, same).item() == pytest.approx(0)
    first, second = 0.25 * math.log(0.5) + 0.75 * math.log(1.5), 0.5 * math.log(2) + 0.5 * math.log(2 / 3)
    assert questions.kl_divergence(same, other).item() == pytest.approx(first + second)


@pytest.mark.parametrize("free", [0.0, 1.0])
def test_it_only_learns_from_the_moments_in_which_it_had_a_choice(free):
    model = network()
    picked = model(looks(free), stochastic_output=True)
    (model.get_output_log_prob(picked) * torch.randn(1000) + 0.01 * model.output_entropy).mean().backward()
    largest = max(weight.grad.abs().max().item() for weight in model.parameters())
    assert (largest > 0) == bool(free)


def opponents(count, far=1.0, walk=(0.0, 0.0)):
    """Ghosts straight ahead of robots that stand at 0, 0 and look along x."""
    them = ghost.Ghosts(count, "cpu")
    them.place[:] = torch.tensor([far, 0.0])
    them.speed[:], them.changes = torch.tensor(walk), 0
    return them


def test_an_opponent_appears_in_front_of_the_robot():
    torch.manual_seed(0)
    them, spot = ghost.Ghosts(2000, "cpu"), torch.tensor([[3.0, -1.0]]).expand(2000, 2)
    them.appear(torch.arange(2000), spot, torch.full((2000,), math.pi))  # they look the other way, along -x
    away = them.place - spot
    assert away.norm(dim=1).min() >= ghost.NEAR and away.norm(dim=1).max() <= ghost.FAR
    side = torch.atan2(-away[:, 1], -away[:, 0])
    assert side.abs().max() <= ghost.SIDE and side.min() < -0.9 * ghost.SIDE and side.max() > 0.9 * ghost.SIDE
    pace = them.speed.norm(dim=1)
    assert (pace == 0).float().mean().item() == pytest.approx(ghost.STANDS, abs=0.05) and pace.max() <= ghost.FASTEST


def test_an_opponent_walks_on_but_stays_in_the_ring():
    them, spot = opponents(1, walk=(0.5, 0.0)), torch.zeros(1, 2)
    for _ in range(50):
        them.walk(spot, STEP)
    assert them.place.tolist() == [pytest.approx([1.5, 0.0])]
    for _ in range(500):
        them.walk(spot, STEP)
    assert them.place.tolist() == [pytest.approx([ghost.RING, 0.0])]
    them.speed[:] = torch.tensor([-0.5, 0.0])
    for _ in range(500):
        them.walk(spot, STEP)
    assert them.place.tolist() == [pytest.approx([ghost.CLOSEST, 0.0])]  # it never walks through the robot


@pytest.mark.parametrize(
    "foot, speed, lands",
    [
        ((1.0, 0.0, 0.8), 3.0, True),  # in the middle of the trunk
        ((1.0, 0.0, 0.8), 1.5, False),  # too slow for a kick
        ((1.0, 0.0, 0.3), 3.0, False),  # against its legs, and those are not there
        ((1.0, 0.3, 0.8), 3.0, False),  # past it
        ((0.75, 0.0, 0.8), 3.0, True),  # the ankle is still in front of it, but the toes are in it
        ((1.0, 0.0, 1.22), 3.0, True),  # the head
        ((1.0, 0.0, 1.5), 3.0, False),  # above it
    ],
)
def test_a_kick_lands_if_a_fast_foot_is_in_the_trunk_or_the_head(foot, speed, lands):
    feet = torch.tensor([[[0.0, 0.0, 0.05], foot]])  # the left one stays on the floor
    straight = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(1, 2, 4)
    speeds = torch.tensor([[[0.0, 0.0, 0.0], [speed, 0.0, 0.0]]])
    assert opponents(1).hit_by(feet, straight, speeds).tolist() == [[False, lands]]


def turned_by(angle):
    return [0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)]


def two_moves(robots=1):
    """Two moves of 1 s for robots without a simulation: one goes 1 m ahead, the other turns to the left on the spot.
    Both begin at 5, 5 and look along y."""
    frames, up = 51, math.pi / 2
    place = torch.zeros(2 * frames, 1, 3)
    place[:, 0] = torch.tensor([5.0, 5.0, 0.7])
    place[:frames, 0, 1] += torch.linspace(0, 1, frames)
    angles = [up] * frames + [up + i / (frames - 1) * math.pi / 2 for i in range(frames)]
    moves = aim.Moves.__new__(aim.Moves)
    moves._env = SimpleNamespace(
        num_envs=robots, device="cpu", step_dt=STEP, scene=SimpleNamespace(env_origins=torch.zeros(robots, 3))
    )
    moves.motion = SimpleNamespace(
        body_pos_w=place,
        body_quat_w=torch.tensor([[turned_by(angle)] for angle in angles]),
        joint_vel=torch.ones(2 * frames, 29),
        motion_starts=torch.tensor([0, frames]),
        motion_ends=torch.tensor([frames, 2 * frames]),
        names=["ahead", "left"],
    )
    moves.time_steps, moves.motion_anchor_body_index = torch.zeros(robots, dtype=torch.long), 0
    moves.set_up()
    everyone = torch.arange(robots)
    moves.stand(everyone, torch.zeros(robots, 2), torch.zeros(robots))
    moves.ghosts.place[:] = 1.0
    return moves


def facing(quaternion):
    return 2 * math.atan2(quaternion[2], quaternion[3])


def test_a_robot_waits_in_its_guard_until_it_picks_a_move():
    moves = two_moves()
    for _ in range(100):
        moves._update_command()
    assert not moves.busy.any() and not moves.joint_vel.any()
    assert moves.body_pos_w[0, 0].tolist() == pytest.approx([0, 0, 0.7])
    assert facing(moves.body_quat_w[0, 0]) == pytest.approx(0, abs=1e-6)


def test_each_move_begins_where_the_last_one_ended():
    moves, robot = two_moves(), torch.tensor([0])
    moves.begin(robot, torch.tensor([1]), torch.tensor([0.0]))  # turns to the left on the spot
    assert moves.busy.all() and moves.joint_vel.all()
    for _ in range(50):
        moves._update_command()
    assert not moves.busy.any()
    moves.begin(robot, torch.tensor([0]), torch.tensor([0.0]))  # and then 1 m ahead, so to the left
    for _ in range(50):
        moves._update_command()
    assert moves.body_pos_w[0, 0].tolist() == pytest.approx([0, 1, 0.7], abs=1e-5)
    assert facing(moves.anchor_quat_w[0]) == pytest.approx(math.pi / 2, abs=1e-5)


def test_a_turn_comes_at_the_beginning_of_a_move_and_not_at_once():
    moves, robot = two_moves(), torch.tensor([0])
    moves.begin(robot, torch.tensor([0]), torch.tensor([math.radians(-30)]))
    way = []
    for _ in range(50):
        way.append(math.degrees(facing(moves.body_quat_w[0, 0])))
        moves._update_command()
    assert way[0] == pytest.approx(0, abs=0.01) and way[10] == pytest.approx(-15, abs=0.1)
    assert way[20:] == pytest.approx([-30] * 30, abs=0.01)
    ahead = [math.cos(math.radians(-30)), math.sin(math.radians(-30))]
    assert moves.anchor_pos_w[0, :2].tolist() == pytest.approx(ahead, abs=1e-5)


def test_robots_are_in_different_moves_at_the_same_time():
    moves = two_moves(3)
    moves.begin(torch.tensor([0, 2]), torch.tensor([0, 1]), torch.zeros(2))
    for _ in range(25):
        moves._update_command()
    assert moves.busy.tolist() == [True, False, True] and moves.steps_left.tolist() == [25, 0, 25]
    assert moves.pelvis.flatten().tolist() == pytest.approx([0.5, 0, 0, 0, 0, 0], abs=1e-5)
    assert moves.facing.tolist() == pytest.approx([0, 0, math.pi / 4], abs=1e-5)


def test_it_sees_the_opponent_from_where_the_robot_stands():
    moves = two_moves(2)
    robot, there = torch.tensor([0, 1]), torch.tensor([[0.0, 2.0], [0.0, 2.0]])  # 2 m to the left of where they face
    # the second one is turned towards it
    moves.stand(robot, torch.zeros(2, 2), torch.tensor([0.0, math.pi / 2 - aim.OPPONENT]))
    moves.ghosts.place[:], moves.ghosts.speed[:] = there, torch.tensor([0.0, 0.5])
    moves._env.command_manager = SimpleNamespace(get_term=lambda name: moves)
    free, ahead, left, far, forward, side, comes, goes, seconds, landed = aim.sees(moves._env)[1].tolist()
    assert (free, ahead, far, forward, comes) == pytest.approx((1, 2, 2, 1, 0.5), abs=1e-5)
    assert (left, side, goes, seconds, landed) == pytest.approx((0, 0, 0, 0, 0), abs=1e-5)
    turned = aim.sees(moves._env)[0]
    assert turned[1:3].norm().item() == pytest.approx(2) and turned[1].item() < 0  # behind its front, to the left
    moves.begin(torch.tensor([1]), torch.tensor([0]), torch.tensor([0.0]))
    moves.landed[1] = True
    assert aim.sees(moves._env)[1, [0, 8, 9]].tolist() == pytest.approx([0, 1, 1])  # busy, for one more second


def test_a_new_opponent_comes_after_a_move_that_has_landed_and_only_then():
    moves = two_moves(2)
    moves.begin(torch.tensor([0, 1]), torch.tensor([0, 0]), torch.zeros(2))
    moves.ghosts.speed[:] = 0
    moves.landed[0] = True
    for step in range(50):
        assert moves.ghosts.speed[1].any() or moves.ghosts.place[1].tolist() == [1, 1]
        assert step == 0 or moves.busy[0]
        moves._update_command()
    assert not moves.busy.any()
    assert (moves.ghosts.place[0] - moves.pelvis[0]).norm().item() >= 0.95 * ghost.NEAR


def a_kick_and_a_step():
    """A kick that is fastest 1 m in front of the robot, 0.5 s after it began, and a step of 0.5 m ahead in 1 s."""
    frames, front = 51, aim.OPPONENT  # the robot looks along x, so the opponent is to its right
    ahead = torch.tensor([math.cos(front), math.sin(front), 0.0])
    place, speed = torch.zeros(2 * frames, 3, 3), torch.zeros(2 * frames, 3, 3)
    reach = torch.linspace(-0.25, 0.25, 11)[:, None]
    place[20:31, 2] = (1 + reach) * ahead + torch.tensor([0.0, 0.0, 0.8])  # the right foot
    speed[20:31, 2] = 3 * ahead
    place[frames:] += torch.linspace(0, 0.5, frames)[:, None, None] * ahead
    moves = two_moves(4)
    moves.motion.body_pos_w, moves.motion.body_lin_vel_w = place, speed
    moves.motion.body_quat_w = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2 * frames, 3, 4)
    moves.motion.names = ["frontkick", "stepin"]
    moves.cfg = SimpleNamespace(body_names=["pelvis", *aim_score.FEET])
    return moves


def test_the_rule_kicks_if_a_kick_reaches_the_opponent_and_steps_closer_if_not():
    rule = aim_score.Rule(a_kick_and_a_step())
    assert rule.kicks == [0] and rule.spots[0].tolist() == pytest.approx([1, 0], abs=0.02)
    assert rule.steps == [1] and rule.goes[1].tolist() == pytest.approx([0.5, 0], abs=1e-5)
    left = math.radians(20)
    there = torch.tensor([[1.0, 0.0], [math.cos(left), math.sin(left)], [1.5, 0.0], [0.75, 0.0], [1.5, 0.0]])
    walks = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.5, 0.0], [0.0, 0.5]])  # the 4th gets there in time
    far = there.norm(dim=1, keepdim=True)
    looks = torch.cat([torch.ones(5, 1), there, far, there / far, walks, torch.zeros(5, 2)], dim=1)
    move, turn = rule({"chooser": looks}).long().T
    assert move.tolist() == [1, 1, 2, 1, 2]  # 0 would be to wait
    assert [round(math.degrees(aim.TURNS[i])) for i in turn] == [0, 20, 0, 0, 30]


class StandIn:
    """Has what aim_score.py needs from the simulation. Like Isaac Lab, it looks at the end of a reset and of a step.
    Robots 0 and 1 land a kick every second, but robot 1 falls after 0.3 s, so its kicks don't count."""

    def __init__(self, robots=500):
        self.moves, self.num_envs, self.device = two_moves(robots), robots, "cpu"
        self.task = self.moves._env
        self.task.command_manager = SimpleNamespace(get_term=lambda name: self.moves)
        self.task.observation_manager = SimpleNamespace(compute=lambda: {"chooser": aim.sees(self.task)})
        self.env = SimpleNamespace(reset=self.reset)

    def reset(self):
        self.moves.ghosts.appear(torch.arange(self.num_envs), self.moves.spot, self.moves.way + aim.OPPONENT)
        self.task.obs_buf, self.looks = self.task.observation_manager.compute(), 0

    def get_observations(self):
        return self.task.obs_buf

    def step(self, picked):
        for _ in range(aim_task.LOOK):
            self.moves._update_command()
        self.task.obs_buf = self.task.observation_manager.compute()
        nobody, self.looks = torch.zeros(self.num_envs, dtype=torch.bool), self.looks + 1
        points, over = nobody.float(), nobody.clone()
        points[:2], over[1] = float(self.looks % 10 == 0), self.looks == 3
        return self.task.obs_buf, points, over, {"time_outs": nobody}


def test_every_test_has_the_opponents_that_it_says():
    """In one simulation, one test after the other."""
    env, paces, seen = StandIn(), {}, {}

    def watch(sees):
        seen[name] = sees["chooser"]
        paces[name].append(sees["chooser"][:, 6:8].norm(dim=1))
        return torch.zeros(500, 2)

    for name, how in [*aim_score.OPPONENTS.items(), ("stands again", aim_score.OPPONENTS["stands"])]:
        paces[name] = []
        score = aim_score.run_tries(env, watch, **how)
        assert score.pop("landed_with") == {"ahead": 20}
        assert score == {"tries": 500, "in_10_s": 1, "in_20_s": 1, "median_s": 1.0, "kicks_landed": 0.04, "fell": 1}
    there, walks = seen["walks away"][:, 1:3], seen["walks away"][:, 6:8]
    assert (there * walks).sum(dim=1).min() > 0
    assert not torch.stack(paces["stands"]).any() and not torch.stack(paces["stands again"]).any()
    assert (paces["walks about"][-1] > 0).float().mean().item() == pytest.approx(1 - ghost.STANDS, abs=0.07)
    assert torch.stack(paces["walks away"]).flatten().tolist() == pytest.approx([0.25] * 200 * 500, abs=1e-4)


def test_the_score_has_the_first_kick_that_lands_and_how_many_do():
    first, fell = torch.tensor([2.0, 12.0, torch.inf, torch.inf]), torch.tensor([False, True, True, False])
    assert aim_score.summarize(first, torch.tensor([5, 1, 0, 0]), fell) == {
        "tries": 4, "in_10_s": 1, "in_20_s": 2, "median_s": 7.0, "kicks_landed": 1.5, "fell": 2
    }  # fmt: skip


def test_the_drawn_dummy_is_as_big_as_the_real_one():
    import aim_film

    assert (aim_film.TRUNK, aim_film.HEAD) == (ghost.TRUNK, ghost.HEAD)


def test_the_toes_point_where_the_foot_does():
    ankle, speed = torch.tensor([[[1.0, -0.25, 0.8]]]), torch.tensor([[[3.0, 0.0, 0.0]]])
    for angle, lands in ((0.0, False), (math.pi / 2, True)):
        assert opponents(1).hit_by(ankle, torch.tensor([[turned_by(angle)]]), speed).item() == lands


def test_opponents_walk_in_all_directions_and_not_all_at_full_speed():
    torch.manual_seed(0)
    them = opponents(5000)
    them.go_on(torch.arange(5000))
    pace = them.speed.norm(dim=1)
    assert them.speed.mean(dim=0).norm() < 0.02
    assert pace[pace > 0].mean().item() == pytest.approx(ghost.FASTEST / 2, abs=0.01)


def test_an_opponent_walks_and_the_next_one_appears_in_front_of_the_guard():
    torch.manual_seed(0)
    moves, everyone = two_moves(500), torch.arange(500)
    moves.ghosts.changes, moves.ghosts.speed[:] = 0, torch.tensor([0.5, 0.0])
    for _ in range(50):
        moves._update_command()
    assert moves.ghosts.place[0].tolist() == pytest.approx([1.5, 1.0])
    moves.begin(everyone, torch.zeros(500, dtype=torch.long), torch.zeros(500))
    moves.landed[:] = True
    for _ in range(50):
        moves._update_command()
    moves._env.command_manager = SimpleNamespace(get_term=lambda name: moves)
    ahead, left = aim.sees(moves._env)[:, 1:3].T
    assert torch.atan2(left, ahead).abs().max() < ghost.SIDE + 0.02


def test_a_move_earns_one_point_and_its_foot_gets_pushed_back():
    moves, both, pushes = two_moves(2), torch.tensor([0, 1]), []
    place, speed = torch.zeros(2, 2, 3), torch.zeros(2, 2, 3)
    place[0, 1], speed[0, 1] = torch.tensor([1.0, 1.0, 0.8]), torch.tensor([3.0, 0.0, 0.0])  # only one robot kicks
    parts = {"body_pos_w": place, "body_quat_w": torch.tensor(turned_by(0)).expand(2, 2, 4), "body_lin_vel_w": speed}
    data = SimpleNamespace(**{name: SimpleNamespace(torch=value) for name, value in parts.items()})
    blows = SimpleNamespace(targets=5, left=torch.zeros(2, 7), strike=lambda *push: pushes.append(push))
    moves._env.command_manager = SimpleNamespace(get_term=lambda name: moves)
    moves._env.event_manager = SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=blows))
    lands = aim.Lands.__new__(aim.Lands)
    lands.robot, lands.feet = SimpleNamespace(data=data), [0, 1]
    moves.begin(both, both, torch.zeros(2))
    assert lands(moves._env).tolist() == [1, 0] and lands(moves._env).tolist() == [0, 0]
    robot, part, way = pushes[0]
    assert (robot.tolist(), part.tolist(), way.tolist()) == ([0], [6], [[-3, 0, 0]]) and blows.left[0, 6] == 1
    moves.begin(both, both, torch.zeros(2))
    assert lands(moves._env).tolist() == [1, 0]  # the next move counts again


def test_a_look_is_five_steps_and_tells_what_happened_in_them():
    moves, steps, saw = two_moves(3), iter(range(5)), []

    def step(angles):
        """The first try ends in the second step because of the clock, and the next robot falls then. Both land a kick
        right after that, but in their next try."""
        now = next(steps)
        earned = {1: [0.0, -1.0, 0.0], 3: [1.0, 1.0, 0.0]}.get(now, [0.0, 0.0, 0.0])
        ended, late = torch.tensor([now == 1, now == 1, False]), torch.tensor([now == 1, False, False])
        return None, torch.tensor(earned), ended.long(), {"time_outs": late}

    def compute():
        return {"policy": moves.busy.clone(), "chooser": torch.zeros(3, 10)}

    look = aim_task.Decisions.__new__(aim_task.Decisions)
    look.task = SimpleNamespace(obs_buf=compute(), observation_manager=SimpleNamespace(compute=compute))
    look.env, look.moves, look.num_envs, look.device = SimpleNamespace(step=step), moves, 3, "cpu"
    look.turns, look.body, look.watch = aim.TURNS, saw.append, lambda: None
    _, points, over, extras = look.step(torch.tensor([[1.0, 12.0], [0.0, 3.0], [2.0, 0.0]]))
    assert moves.move[[0, 2]].tolist() == [0, 1] and saw[0].tolist() == [True, False, True]  # the second one waits
    assert [round(math.degrees(turn)) for turn in moves.turn] == [30, 0, -30]
    assert (points.tolist(), over.tolist()) == ([0, -1, 0], [1, 1, 0])
    assert extras["time_outs"].tolist() == [True, False, False]
    rewards = aim_task.RewardsCfg()
    assert (rewards.lands.weight * STEP, rewards.falls.weight * STEP) == pytest.approx((1, -1))


def kick_at_opponents(body):
    """In the simulation, 8 robots do one front kick each: at an opponent where it lands, and at one behind them."""
    import argparse

    import gymnasium as gym
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env
    from isaaclab_tasks.utils import resolve_task_config

    parser = argparse.ArgumentParser()
    add_launcher_args(parser)
    aim_task.register()
    cfg, agent = resolve_task_config(aim_task.TASK, "rsl_rl_cfg_entry_point", overrides=[f"agent.body={body}"])
    cfg.scene.num_envs, cfg.sim.device, agent.device, cfg.seed = 8, "cpu", "cpu", 1
    with launch_simulation(cfg, parser.parse_args(["--device", "cpu"])), torch.inference_mode():
        env = aim_task.Decisions(wrap_rsl_rl_env(gym.make(aim_task.TASK, cfg=cfg), agent), agent.body)
        rule, moves = aim_score.Rule(env.moves), env.moves
        kick = moves.motion.names.index("frontkick")
        spot = torch.nn.functional.pad(rule.spots[rule.kicks.index(kick)], (0, 1)).expand(8, 3)
        assert agent.actor.distribution_cfg.sizes == [len(moves.motion.names) + 1, len(aim.TURNS)]
        for where in (spot, -3 * spot):
            env.env.reset()
            ahead, left, far = aim.sees(env.task)[:, 1:4].T
            assert torch.atan2(left, ahead).abs().max() < ghost.SIDE + 0.02 and far.min() > ghost.NEAR - 0.02
            moves.ghosts.changes = 0
            moves.ghosts.speed[:] = 0
            front = aim.around(moves.facing + aim.OPPONENT)
            moves.ghosts.place[:] = moves.pelvis + aim.quat_apply(front, where)[:, :2]
            points = sum(env.step(torch.tensor([[kick + 1.0, 6.0]]).expand(8, 2))[1] for _ in range(36))
            print("LANDED", round(points.sum().item(), 1), "FELL", (points < 0).sum().item())
        env.env.close()


def in_the_simulation(code, *options):
    """Runs this code on the processor, in Isaac Lab's folder, and returns what it prints."""
    outside = {**os.environ, "PYTHONPATH": str(runs.HERE), "CUDA_VISIBLE_DEVICES": ""}
    command = [sys.executable, "-c", code, *map(str, options)]
    done = subprocess.run(command, cwd=runs.ISAACLAB, env=outside, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout[-1000:] + done.stderr[-2000:]
    return done.stdout


needs_a_policy = pytest.mark.skipif(
    not (runs.HERE / "results/attacker/run.json").exists(), reason="needs a trained policy"
)


@needs_a_policy
def test_in_the_simulation_a_kick_lands_only_if_the_opponent_is_there():
    body = runs.Run.load("attacker").last_checkpoint()
    said = in_the_simulation(f"import test_aim; test_aim.kick_at_opponents({body!r})").splitlines()
    assert [line for line in said if line.startswith("LANDED")] == ["LANDED 8.0 FELL 0", "LANDED 0.0 FELL 0"]


@needs_a_policy
def test_a_film_has_every_step_of_the_try(tmp_path):
    body = runs.Run.load("attacker").last_checkpoint()
    short = "import aim_score; aim_score.SECONDS = 0.4; aim_score.main()"
    in_the_simulation(short, "--body", body, "--device", "cpu", "--film", tmp_path / "try.npz")
    film = np.load(tmp_path / "try.npz")
    assert film["joint_pos"].shape == (20, 29) and film["opponent"].shape == (20, 2) and film["landed"].shape == (20,)
