"""Isaac Lab's motion tracking task, protected for train.py, and as a fair test for score.py and replay.py."""

import gymnasium as gym
import isaaclab_tasks  # noqa: F401  (registers the tasks)
from isaaclab.managers import RewardTermCfg, TerminationTermCfg
from isaaclab_newton.envs.mdp import solver_fault, zero_reward_on_solver_fault
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg, create_rsl_rl_runner
from isaaclab_rl.entrypoints.common import resolve_published_checkpoint
from isaaclab_tasks.core.motion_tracking.config.g1.env_cfg import G1MotionTrackingEnvCfg
from isaaclab_tasks.utils import resolve_task_config

from runs import TASK, TRAINERS

# The rules that end a try too early. The first two are Isaac Lab's own for this task, the last one is added below
FAILURES = {
    "anchor_pos": "body too high or too low",
    "anchor_ori": "tilted differently than the motion",
    "solver_fault": "fell so badly that its simulation broke",
}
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


def protected_task():
    """The task for training. If a robot's simulation breaks, its try ends, and that step earns nothing.

    Isaac Lab has these two rules but doesn't use them here. Without them, one broken robot ends the whole training.
    """
    env_cfg = G1MotionTrackingEnvCfg()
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


def make_config(args, robots, settings):
    """The task with every try running from the start of the motion to its end."""
    trainer = TRAINERS[args.trainer]
    # the policy may need the rest to load, like agent.actor.hidden_dims=[1024,512]
    kept = [setting for setting in settings if not setting.startswith(TRAINING_ONLY) and ".noise" not in setting]
    env_cfg, agent_cfg = resolve_task_config(TASK, trainer.agent, overrides=[*trainer.settings, *kept])
    # SuperMimic refuses rules it doesn't know, unless they are called a time_out
    env_cfg.terminations.solver_fault = TerminationTermCfg(func=solver_fault, time_out=True)
    command = env_cfg.commands.motion
    command.sampling_mode = "start"
    if args.motion:
        command.motion_file = args.motion
        command.csv.header = args.motion.endswith(".csv")  # match the joints by name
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
