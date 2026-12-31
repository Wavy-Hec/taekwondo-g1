"""Isaac Lab's motion tracking task, protected for train.py, and as a fair test for score.py and replay.py."""

import gymnasium as gym
import isaaclab_tasks  # noqa: F401  (registers the tasks)
import torch
from isaaclab.managers import EventTermCfg, ObservationTermCfg, RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply
from isaaclab.utils.noise import UniformNoiseCfg
from isaaclab_newton.envs.mdp import solver_fault, zero_reward_on_solver_fault
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg, create_rsl_rl_runner
from isaaclab_rl.entrypoints.common import resolve_published_checkpoint
from isaaclab_tasks.core.motion_tracking import mdp
from isaaclab_tasks.core.motion_tracking.config.g1.env_cfg import G1MotionTrackingEnvCfg
from isaaclab_tasks.core.motion_tracking.motion_tracking_env_cfg import EventCfg, ObservationsCfg
from isaaclab_tasks.utils import preset, resolve_task_config

from blows import Blows
from runs import TASK, TRAINERS

# The rules that end a try too early. The first two are Isaac Lab's own for this task, the others are added below
FAILURES = {
    "anchor_pos": "body too high or too low",
    "anchor_ori": "tilted differently than the motion",
    "head": "its head touched the floor",
    "hands": "a hand went through the floor",
    "solver_fault": "fell so badly that its simulation broke",
}
# Parts that must stay above the floor: the links they are on, and the point on each link, in m. The hands of Isaac Lab's
# robot aren't solid, so nothing else would stop them.
HEAD = (["torso_link"], (0.01, 0.0, 0.38))  # its middle. From there it reaches 10 cm up and down
HANDS = (["left_wrist_yaw_link", "right_wrist_yaw_link"], (0.17, 0.0, 0.0))  # the fingertips
LOWEST = {"head": (HEAD, 0.11), "hands": (HANDS, -0.05)}  # m above the floor, for the test
LOWEST_IN_TRAINING = {"head": (HEAD, 0.2), "hands": (HANDS, 0.0)}  # stricter, so the robot learns to keep clear
LIMBS = "ee_body_pos"  # a hand or foot too high or too low. That ends a try in training, but not here
# Settings that would make the test easier or harder, so it leaves them out and is the same for every run
TRAINING_ONLY = (
    "env.terminations.",
    "env.events.",
    "env.commands.motion.pose_range",
    "env.commands.motion.velocity_range",
    "env.commands.motion.joint_position_range",
    "env.observations.policy.enable_corruption",
)


@configclass
class PartnerPolicyCfg(ObservationsCfg.PolicyCfg):
    """What a policy sees in a drill with a partner: also how far it is from its place, ahead, to the left and up."""

    place = ObservationTermCfg(
        func=mdp.motion_anchor_pos_b,
        params={"command_name": "motion"},
        noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
    )


# it runs in every step, and decides itself when a blow comes
BLOWS = EventTermCfg(func=Blows, mode="interval", interval_range_s=(0.0, 0.0), is_global_time=True)


@configclass
class ChoiceOfEventsCfg(EventCfg):
    """What happens to the robots at random, with or without blows."""

    blows = preset(default=None, blows=BLOWS)


def task():
    """Isaac Lab's task. With presets=partner, the policy also sees its place. With presets=partner,blows, the robot
    gets hit now and then as well."""
    env_cfg = G1MotionTrackingEnvCfg()
    env_cfg.events = ChoiceOfEventsCfg()
    alone = env_cfg.observations.policy
    partner = PartnerPolicyCfg(enable_corruption=True, concatenate_terms=True)
    env_cfg.observations.policy = preset(default=alone, partner=partner)
    return env_cfg


def below(task, part, height, command_name="motion"):
    """Which robots have this part less than this many meters above the floor."""
    command, (links, point) = task.command_manager.get_term(command_name), part
    numbers = [command.cfg.body_names.index(link) for link in links]
    turned = command.robot_body_quat_w[:, numbers]
    point = torch.tensor(point, device=task.device).expand(*turned.shape[:2], 3)
    heights = command.robot_body_pos_w[:, numbers, 2] + quat_apply(turned, point)[..., 2]
    return (heights < height).any(dim=1)


def add_floor_rules(env_cfg, lowest, **options):
    for name, (part, height) in lowest.items():
        rule = TerminationTermCfg(func=below, params={"part": part, "height": height}, **options)
        setattr(env_cfg.terminations, name, rule)


def protected_task():
    """The task for training. If a robot's simulation breaks, its try ends, and that step earns nothing.

    Isaac Lab has these two rules but doesn't use them here. Without them, one broken robot ends the whole training.
    A try also ends if the head or a hand gets too low. Without that, the robot learns to flip over its head.
    """
    env_cfg = task()
    add_floor_rules(env_cfg, LOWEST_IN_TRAINING)
    env_cfg.terminations.solver_fault = TerminationTermCfg(func=solver_fault)
    env_cfg.rewards.solver_fault = RewardTermCfg(func=zero_reward_on_solver_fault, weight=1.0)
    return env_cfg


def protect():
    """Isaac Lab calls this before it trains (--external_callback)."""
    gym.registry[TASK].kwargs["env_cfg_entry_point"] = protected_task


def add_policy_args(parser):
    parser.add_argument("--checkpoint", required=True, help="a model_*.pt file, or 'pretrained': the ready-made jump")
    parser.add_argument("--motion", help="what it was trained on (the ready-made jump)")
    parser.add_argument("--trainer", choices=TRAINERS, default="ppo", help="how it was trained (%(default)s)")


def make_config(args, robots, settings, blows=False):
    """The task with every try running from the start of the motion to its end. Blows only come if the test wants them,
    and not because the policy trained with them."""
    trainer = TRAINERS[args.trainer]
    gym.registry[TASK].kwargs["env_cfg_entry_point"] = task
    # the policy may need the rest to load, like agent.actor.hidden_dims=[1024,512]
    kept = [setting for setting in settings if not setting.startswith(TRAINING_ONLY) and ".noise" not in setting]
    env_cfg, agent_cfg = resolve_task_config(TASK, trainer.agent, overrides=[*trainer.settings, *kept])
    # SuperMimic refuses rules it doesn't know, unless they are called a time_out
    add_floor_rules(env_cfg, LOWEST, time_out=True)
    env_cfg.terminations.solver_fault = TerminationTermCfg(func=solver_fault, time_out=True)
    env_cfg.events.blows = BLOWS if blows else None
    command = env_cfg.commands.motion
    command.sampling_mode = "start"
    if args.motion:
        command.motion_file = args.motion
        command.csv.header = not args.motion.endswith(".npz")  # match the joints by name
    env_cfg.scene.num_envs = robots
    env_cfg.episode_length_s = 3600.0  # the motion ends a try, not the clock
    if args.device:
        env_cfg.sim.device = agent_cfg.device = args.device
    configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
    return env_cfg, agent_cfg


def take_out(env_cfg, name):
    """Stop a rule from ending tries. Returns it for breaks()."""
    rule = getattr(env_cfg.terminations, name)
    setattr(env_cfg.terminations, name, None)
    return rule


def breaks(rule, task, command):
    """Which robots break a rule right now. Like Isaac Lab, it looks before the motion moves on to the next frame."""
    command.time_steps -= 1
    broken = rule.func(task, **rule.params)
    command.time_steps += 1
    return broken


def load_policy(checkpoint, env, agent_cfg):
    """Returns the policy and the number of iterations it was trained for."""
    if checkpoint == "pretrained":
        checkpoint = resolve_published_checkpoint("rsl_rl", TASK, env.unwrapped.cfg, TRAINERS["ppo"].agent)
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
    runner.load(checkpoint, map_location=agent_cfg.device)
    return runner.get_inference_policy(device=env.unwrapped.device), runner.current_learning_iteration
