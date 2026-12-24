"""Isaac Lab's motion tracking task, set up the same way for score.py and replay.py, and protected for train.py."""

import gymnasium as gym
import isaaclab_tasks  # noqa: F401  (registers the tasks)
from isaaclab.managers import RewardTermCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab_newton.envs.mdp import solver_fault, zero_reward_on_solver_fault
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg, create_rsl_rl_runner
from isaaclab_rl.entrypoints.common import resolve_published_checkpoint
from isaaclab_tasks.core.motion_tracking.config.g1.env_cfg import G1MotionTrackingEnvCfg
from isaaclab_tasks.utils import resolve_task_config

from train import TASK, TRAINERS

# Isaac Lab's rules for ending a try, from TerminationsCfg in motion_tracking_env_cfg.py. The last one is from another
# part of Isaac Lab, and make_config() adds it
ENDINGS = {
    "motion_end": "finished",
    "anchor_pos": "body too high or too low",
    "anchor_ori": "tilted differently than the motion",
    "solver_fault": "fell so badly that its simulation broke",
}
# The task's other rule: a hand or foot is too high or too low. In a fast kick that can happen to a robot that is only a
# moment late and doesn't fall. So here it doesn't end the try, but it is noted
LIMBS = "ee_body_pos"


@configclass
class ProtectedEnvCfg(G1MotionTrackingEnvCfg):
    """The task for training, in which a robot whose simulation breaks ends its try and gets no reward for that step.

    Isaac Lab has these two rules, but doesn't use them for this task. Without them, one broken robot among thousands
    ends the whole training with an error.
    """

    def __post_init__(self):
        super().__post_init__()
        self.terminations.solver_fault = TerminationTermCfg(func=solver_fault)
        self.rewards.solver_fault = RewardTermCfg(func=zero_reward_on_solver_fault, weight=1.0)


def protect():
    """Isaac Lab calls this before it trains, because train.py asks for it with --external_callback."""
    gym.registry[TASK].kwargs["env_cfg_entry_point"] = ProtectedEnvCfg


def add_policy_args(parser):
    parser.add_argument(
        "--motion", help="the .csv or .npz it was trained on; leave out for the ready-made jump"
    )
    parser.add_argument(
        "--trainer", choices=TRAINERS, default="ppo", help="what it was trained with (%(default)s)"
    )


def make_config(args, robots, settings):
    """The task with every try starting at the beginning of the motion and running to its end.

    settings are changes made for training, like agent.actor.hidden_dims=[1024,512,256]. The policy needs them
    to load. But everything that makes a try easy or hard goes back to Isaac Lab's own: the rules, the shoves,
    the robots' random weight and grip, the sensor noise and the starting positions. Otherwise a run trained
    with softer rules would also be tested with softer rules, and scores couldn't be compared.
    """
    trainer = TRAINERS[args.trainer]
    env_cfg, agent_cfg = resolve_task_config(TASK, trainer.agent, overrides=[*trainer.settings, *settings])
    standard, _ = resolve_task_config(TASK, trainer.agent, overrides=trainer.settings)
    env_cfg.terminations, env_cfg.events = standard.terminations, standard.events
    # a robot whose simulation breaks is nowhere (nan), and the other rules don't notice that. This one does. It is
    # called a time_out only because SuperMimic refuses all other kinds of rules that it doesn't know
    env_cfg.terminations.solver_fault = TerminationTermCfg(func=solver_fault, time_out=True)
    sensors, usual = env_cfg.observations.policy, standard.observations.policy
    sensors.enable_corruption = usual.enable_corruption  # the switch for all sensor noise
    for name, sensor in vars(usual).items():
        if hasattr(sensor, "noise") and getattr(sensors, name):  # unless it was trained without this sensor
            getattr(sensors, name).noise = sensor.noise
    for name in ("pose_range", "velocity_range", "joint_position_range"):
        setattr(env_cfg.commands.motion, name, getattr(standard.commands.motion, name))

    command = env_cfg.commands.motion
    command.sampling_mode = "start"  # training starts tries at random points
    if args.motion:
        command.motion_file = args.motion
        command.csv.header = args.motion.endswith(".csv")  # match the joints by name
    env_cfg.scene.num_envs = robots
    env_cfg.episode_length_s = 61.0  # let the motion end the try, not the clock. check.py allows 60 seconds
    if args.device:
        env_cfg.sim.device = agent_cfg.device = args.device
    configure_rsl_rl_env_cfg(env_cfg, agent_cfg, inference=True)
    return env_cfg, agent_cfg


def take_out(env_cfg, rules):
    """Stop these rules from ending a try. Returns them, to be checked with breaks()."""
    taken = {rule: getattr(env_cfg.terminations, rule) for rule in rules}
    for rule in rules:
        setattr(env_cfg.terminations, rule, None)
    return taken


def breaks(rule, task, command):
    """Which robots break a rule right now. Like Isaac Lab, it looks before the motion moves on to the next frame."""
    command.time_steps -= 1
    broken = rule.func(task, **rule.params)
    command.time_steps += 1
    return broken


def load_policy(checkpoint, env, agent_cfg):
    """The policy in a model_*.pt file ('pretrained' is the ready-made jump) and how many iterations it had."""
    if checkpoint == "pretrained":
        checkpoint = resolve_published_checkpoint("rsl_rl", TASK, env.unwrapped.cfg, TRAINERS["ppo"].agent)
    runner = create_rsl_rl_runner(env, agent_cfg, inference=True)
    runner.load(checkpoint, map_location=agent_cfg.device)
    return runner.get_inference_policy(device=env.unwrapped.device), runner.current_learning_iteration
