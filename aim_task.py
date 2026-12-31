"""Train a small network to pick the moves of aim.py.

    cd ~/isaaclab-g1
    PYTHONPATH=~/taekwondo-g1 uv run isaaclab train --rl_library rsl_rl --task Aim-G1 \\
        --external_callback aim_task.register --num_envs 8192 agent.body=logs/rsl_rl/body/<run>/model_X.pt

It looks at the opponent every 0.1 s. When the robot is free, it says which move comes next, and how far the robot turns
at its beginning. A move that lands earns a point, and a fall costs one.
"""

import gymnasium as gym
import torch
from isaaclab.envs.mdp import is_terminated
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg
from isaaclab.utils import configclass
from isaaclab_newton.envs.mdp import zero_reward_on_solver_fault
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from rsl_rl.runners import OnPolicyRunner
from tensordict import TensorDict

from aim import TURNS, Lands, Moves, sees
from blows import Blows
from moves import MOVES
from runs import HERE
from spar import load_policy
from tracking import PartnerPolicyCfg, protected_task

TASK = "Aim-G1"
LOOK = 5  # steps of 20 ms from one look at the opponent to the next


@configclass
class LooksCfg(ObservationGroupCfg):
    looks = ObservationTermCfg(func=sees)


@configclass
class RewardsCfg:
    """Isaac Lab multiplies each of them by the 0.02 s of a step, so 50 makes 1 point."""

    lands = RewardTermCfg(func=Lands, weight=50.0)
    falls = RewardTermCfg(func=is_terminated, weight=-50.0)
    solver_fault = RewardTermCfg(func=zero_reward_on_solver_fault, weight=1.0)  # this one has to be the last


def aim_task():
    cfg = protected_task()
    cfg.rewards = RewardsCfg()
    cfg.observations.policy = PartnerPolicyCfg(enable_corruption=True, concatenate_terms=True)
    cfg.observations.critic = None
    cfg.observations.chooser = LooksCfg(concatenate_terms=True)
    motion = cfg.commands.motion
    motion.class_type, motion.sampling_mode = Moves, "start"
    motion.motion_file, motion.csv.header = str(HERE / "moves"), True
    cfg.terminations.motion_end = cfg.terminations.ee_body_pos = None
    cfg.episode_length_s = 20.0
    # nobody hits the robot, but its own kicks get pushed back when they land
    calm = {"every": 1e9, "lands": 0.0}
    cfg.events.blows = EventTermCfg(
        func=Blows, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True, params=calm
    )
    return cfg


class Decisions:
    """The task as rsl_rl sees it. One step is one look at the opponent. Until the next one, the body does its work."""

    num_actions = 2  # which move, and how far to turn. Move 0 is to wait

    def __init__(self, env, body):
        self.env, self.task, self.device = env, env.unwrapped, env.device
        self.num_envs, self.max_episode_length, self.cfg = env.num_envs, env.max_episode_length, env.cfg
        self.moves = self.task.command_manager.get_term("motion")
        self.body, self.turns = load_policy(body, env.device), TURNS.to(env.device)
        self.watch = lambda: None  # aim_score.py makes a film with it

    @property
    def unwrapped(self):
        return self.task

    @property
    def episode_length_buf(self):
        return self.task.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, steps):
        self.task.episode_length_buf = steps

    def get_observations(self):
        return TensorDict({"chooser": self.task.obs_buf["chooser"]}, batch_size=[self.num_envs])

    def step(self, picked):
        move, turn = picked.long().T
        robots = (~self.moves.busy & (move > 0)).nonzero()[:, 0]
        self.moves.begin(robots, move[robots] - 1, self.turns[turn[robots]])
        self.task.obs_buf = self.task.observation_manager.compute()  # the body has to see the new move at once
        points = torch.zeros(self.num_envs, device=self.device)
        over = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        in_time = over.clone()  # these tries ended because of the clock
        for _ in range(LOOK):
            _, earned, dones, extras = self.env.step(self.body(self.task.obs_buf["policy"]))
            points += earned * ~over  # the next try begins at once, and its points don't belong to this one
            in_time |= extras["time_outs"].bool() & ~over
            over |= dones.bool()
            self.watch()
        return self.get_observations(), points, over.long(), {**extras, "time_outs": in_time}


class Runner(OnPolicyRunner):
    def __init__(self, env, train_cfg, *args, **kwargs):
        super().__init__(Decisions(env, train_cfg["body"]), train_cfg, *args, **kwargs)


@configclass
class NetworkCfg:
    class_name: str = "chooser:OnlyWhenFree"
    hidden_dims: list = [128, 128]
    activation: str = "elu"


@configclass
class ChooserCfg(RslRlMLPModelCfg):
    network_cfg: NetworkCfg = NetworkCfg()


@configclass
class ChoicesCfg(RslRlMLPModelCfg.DistributionCfg):
    class_name: str = "chooser:Choices"
    sizes: list = [len(MOVES) + 1, len(TURNS)]


@configclass
class AimRunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "aim_task:Runner"
    body: str = ""  # the policy that knows the moves, a model_*.pt file
    experiment_name = "aim"
    num_steps_per_env = 50  # looks at the opponent in each iteration, so 5 s
    max_iterations = 400
    save_interval = 50
    obs_groups = {"actor": ["chooser"], "critic": ["chooser"]}
    # Isaac Lab wants layers here too, but rsl_rl only looks at those in NetworkCfg
    actor = ChooserCfg(hidden_dims=[], activation="", distribution_cfg=ChoicesCfg())
    critic = RslRlMLPModelCfg(hidden_dims=[128, 128], activation="elu")
    # a step is 0.1 s here, so what it earns 10 s later still counts half. In most steps the robot is busy and there is
    # nothing to pick. That makes the average change of the choices small, so desired_kl is small too
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.005, num_learning_epochs=5,
        num_mini_batches=4, learning_rate=1e-3, schedule="adaptive", gamma=0.993, lam=0.98, desired_kl=0.002,
        max_grad_norm=1.0,
    )  # fmt: skip


def register():
    """Isaac Lab calls this before it trains (--external_callback)."""
    settings = {"env_cfg_entry_point": aim_task, "rsl_rl_cfg_entry_point": AimRunnerCfg}
    gym.register(id=TASK, entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True, kwargs=settings)
