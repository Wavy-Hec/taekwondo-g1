"""Who aims better, the trained network or a rule that a person can write down?

    cd ~/isaaclab-g1
    uv run python ~/taekwondo-g1/aim_score.py --body logs/rsl_rl/body/<run>/model_X.pt \\
        --checkpoint logs/rsl_rl/aim/<run>/model_399.pt  # without this, the rule picks the moves

    uv run python ~/taekwondo-g1/aim_score.py --body ... --checkpoint ... --film ~/taekwondo-g1/results/aim/try.npz

1,000 robots have 20 s each to land kicks. Their opponents (ghost.py) stand still, walk about as in the training, or
walk straight away at 0.25 m/s until the first kick lands. With --film, it is one calm try instead, for aim_film.py.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.utils.math import wrap_to_pi
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env
from isaaclab_tasks.utils import resolve_task_config

import aim_task
from aim import OPPONENT, TURNS, heading
from blows import KICK_SPEED
from ghost import CHANGES, STANDS, TRUNK, direction
from replay import calm_down, pose, save

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
STEPS = ("stepin", "stepinfast", "stepback", "stepleft", "stepright")
CLOSE_ENOUGH = 0.9 * TRUNK[0]  # m from the place where a kick lands best
PACE = 0.4  # m/s, how fast the steps get the robot somewhere, more or less
SECONDS = 20
OPPONENTS = {"stands": {"stands": 1.0}, "walks about": {}, "walks away": {"away": 0.25}}


def seen_after(places, angle):
    """These places on the floor, seen by somebody who has turned to the left by this angle."""
    c, s = angle.cos(), angle.sin()
    return torch.stack([c * places[..., 0] + s * places[..., 1], c * places[..., 1] - s * places[..., 0]], dim=-1)


class Rule:
    """Kick if the opponent will be where a kick lands. If not, take the step after which one will reach it soonest."""

    def __init__(self, moves):
        motion = moves.motion
        pelvis, feet = motion.body_pos_w[:, 0], [moves.cfg.body_names.index(name) for name in FEET]
        ways = heading(motion.body_quat_w[:, 0])
        self.kicks, self.spots, self.times = [], [], []  # where each kick lands, and when
        self.steps, self.goes, self.ends, self.seconds = [], {}, {}, {}  # where each step gets the robot, and when
        for i, name in enumerate(motion.names):
            first, last = motion.motion_starts[i].item(), motion.motion_ends[i].item() - 1
            front = ways[first] + OPPONENT
            if name in STEPS:
                self.steps.append(i)
                self.goes[i] = seen_after(pelvis[last, :2] - pelvis[first, :2], front)
                self.ends[i] = wrap_to_pi(ways[last] - ways[first])
                self.seconds[i] = (last - first) * moves._env.step_dt
            foot = motion.body_pos_w[first : last + 1, feet]
            speed = motion.body_lin_vel_w[first : last + 1, feet].norm(dim=-1)
            fast = (speed > KICK_SPEED) & (foot[..., 2] > TRUNK[1]) & (foot[..., 2] < TRUNK[2])
            if fast.any():
                places = seen_after(foot[fast][:, :2] - pelvis[first, :2], front)
                best = (places - places.mean(dim=0)).norm(dim=1).argmin()  # the middle of its way through the opponent
                self.kicks.append(i)
                self.spots.append(places[best])
                self.times.append(fast.nonzero()[best, 0].item() * moves._env.step_dt)
        self.turns = TURNS.to(pelvis.device)

    def misses(self, there, walks):
        """How far each kick would miss the opponent with its best turn, and that turn."""
        misses, turns = [], []
        for spot, seconds in zip(self.spots, self.times, strict=True):
            then = there + walks * seconds
            off = wrap_to_pi(torch.atan2(then[..., 1], then[..., 0]) - torch.atan2(spot[1], spot[0]))
            turn = (off[..., None] - self.turns).abs().argmin(dim=-1)
            misses.append((seen_after(then, self.turns[turn]) - spot).norm(dim=-1))
            turns.append(turn)
        return torch.stack(misses, dim=-1), torch.stack(turns, dim=-1)

    def __call__(self, sees):
        there, walks = sees["chooser"][:, 1:3], sees["chooser"][:, 6:8]
        misses, turns = self.misses(there, walks)
        miss, kick = misses.min(dim=1)
        # all plans, and the seconds until each one gets a kick to the opponent
        moves, turns = [torch.tensor(self.kicks, device=there.device)[kick]], [turns.gather(1, kick[:, None])[:, 0]]
        seconds = [torch.where(miss < CLOSE_ENOUGH, 0.0, torch.inf)]
        for step in self.steps:
            for i, angle in enumerate(self.turns):
                then = seen_after(there + walks * self.seconds[step], angle) - self.goes[step]
                left, _ = self.misses(seen_after(then, self.ends[step]), seen_after(walks, angle + self.ends[step]))
                moves.append(torch.full_like(kick, step))
                turns.append(torch.full_like(kick, i))
                seconds.append(self.seconds[step] + left.min(dim=1).values / PACE)
        best = torch.stack(seconds, dim=1).argmin(dim=1, keepdim=True)
        move, turn = torch.stack(moves, dim=1).gather(1, best), torch.stack(turns, dim=1).gather(1, best)
        return torch.cat([move + 1, turn], dim=1).float()  # 0 would be to wait


def summarize(first, kicks, fell):
    """`first` is the second in which each robot's first kick landed, or infinity. `kicks` is how many did."""
    landed = first[first.isfinite()]
    return {
        "tries": len(first),
        "in_10_s": int((first <= 10).sum()),
        "in_20_s": len(landed),
        "median_s": round(landed.quantile(0.5).item(), 1) if len(landed) else None,
        "kicks_landed": round(kicks.float().mean().item(), 2),
        "fell": int(fell.sum()),
    }


@torch.inference_mode()
def run_tries(env, picks, stands=STANDS, away=None):
    """All robots at once, for 20 s. A robot that falls is out."""
    moves = env.moves
    moves.ghosts.stands, moves.ghosts.changes = stands, CHANGES
    env.env.reset()
    if away is not None:
        moves.ghosts.changes = 0.0
        there = moves.ghosts.place - moves.pelvis
        moves.ghosts.speed[:] = away * direction(torch.atan2(there[:, 1], there[:, 0]))
        env.task.obs_buf = env.task.observation_manager.compute()  # the first look has to show that they walk
    first = torch.full((env.num_envs,), torch.inf, device=env.device)
    fell = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    kicks, landed_with = torch.zeros(env.num_envs, device=env.device), Counter()
    sees = env.get_observations()
    for look in range(1, round(SECONDS / (aim_task.LOOK * env.task.step_dt)) + 1):
        sees, points, over, extras = env.step(picks(sees))
        landed = (points > 0.5) & ~fell
        fell |= over.bool() & ~extras["time_outs"]
        kicks += landed
        first[landed & first.isinf()] = look * aim_task.LOOK * env.task.step_dt
        landed_with.update(moves.motion.names[move] for move in moves.move[landed].tolist())
    return {**summarize(first.cpu(), kicks.cpu(), fell.cpu()), "landed_with": dict(landed_with.most_common())}


@torch.inference_mode()
def film(env, picks, path):
    """One try, with the robot, its opponent and the landed kicks in every step."""
    moves, frames = env.moves, []
    env.watch = lambda: frames.append(
        (pose(moves.robot.data, env.task)[0], moves.ghosts.place[0].clone(), moves.landed[0].clone())
    )
    env.env.reset()
    sees = env.get_observations()
    for _ in range(round(SECONDS / (aim_task.LOOK * env.task.step_dt))):
        sees, _, over, _ = env.step(picks(sees))
        if over.any():
            print("The robot fell, so this is not the try for a film. Another --seed gives another one")
            return
    poses, opponent, landed = (torch.stack(part).cpu().numpy() for part in zip(*frames, strict=True))
    save(path, poses, moves, opponent=opponent, landed=landed)


def score(env, picks, args):
    scores = {"body": args.body, "checkpoint": args.checkpoint or "rule"}
    for name, how in OPPONENTS.items():
        scores[name] = run_tries(env, picks, **how)
        print(f"{name:<12}", json.dumps(scores[name]), flush=True)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(scores, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--body", required=True, help="the policy that knows the moves, a model_*.pt file")
    parser.add_argument("--checkpoint", help="the network that picks them. Without it, the rule does")
    parser.add_argument("--tries", type=int, default=1000, help="how many (%(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="for the random numbers (%(default)s)")
    parser.add_argument("--save", type=Path, help="also write the scores to this .json file")
    parser.add_argument("--film", type=Path, help="write one calm try to this .npz file, and no scores")
    add_launcher_args(parser)
    args = parser.parse_args()

    aim_task.register()
    cfg, agent = resolve_task_config(aim_task.TASK, "rsl_rl_cfg_entry_point", overrides=[f"agent.body={args.body}"])
    cfg.scene.num_envs = 1 if args.film else args.tries
    cfg.seed, cfg.episode_length_s = args.seed, SECONDS + 1.0
    cfg.events.push_robot.resample_interval_on_reset = True  # or the shoves would go on from one test to the next
    if args.film:
        calm_down(cfg)
    cfg.sim.device = agent.device = args.device or "cuda:0"
    with launch_simulation(cfg, args):
        env = wrap_rsl_rl_env(gym.make(aim_task.TASK, cfg=cfg), agent)
        runner = aim_task.Runner(env, agent.to_dict(), device=agent.device)
        if args.checkpoint:
            runner.load(args.checkpoint, map_location=agent.device)
        picks = runner.get_inference_policy() if args.checkpoint else Rule(runner.env.moves)
        if args.film:
            film(runner.env, picks, args.film)
        else:
            score(runner.env, picks, args)
        env.close()


if __name__ == "__main__":
    main()
