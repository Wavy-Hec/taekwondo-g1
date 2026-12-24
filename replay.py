"""Let checkpoints try the motion once and save what the robot did, so that render.py can draw it.

Run it from the Isaac Lab folder. Every checkpoint gets its own robot, and they all go at the same time:

    uv run python ~/taekwondo-g1/replay.py --motion ~/taekwondo-g1/g1_spinkick.npz \\
        --checkpoint logs/rsl_rl/spinkick/<run>/model_{0,1000,29999}.pt --save ~/taekwondo-g1/results/spinkick

This is a calm try, made for watching: no shoves, no sensor noise, a robot of normal weight on a floor with
average grip, starting exactly on the motion. score.py is the hard test. When a try goes wrong the robot isn't
put back at the start, as it is in training, so you can see what happens next.

Each file is laid out like Isaac Lab's own clips, so check.py --show can play it too.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env

from tracking import ENDINGS, TASK, add_policy_args, load_policy, make_config
from train import parse

RULES = [rule for rule in ENDINGS if rule != "motion_end"]
GRIP = 0.8  # the middle of training's 0.4 to 1.2


def calm_down(env_cfg):
    """Take out everything training adds to make the motion harder. Returns the rules for ending a try."""
    command = env_cfg.commands.motion
    command.pose_range = command.velocity_range = {}
    command.joint_position_range = (0.0, 0.0)
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.push_robot = env_cfg.events.base_mass = None
    grip = env_cfg.events.physics_material.params
    grip["static_friction_range"] = grip["dynamic_friction_range"] = (GRIP, GRIP)
    rules = {rule: getattr(env_cfg.terminations, rule) for rule in RULES}
    for rule in RULES:
        setattr(env_cfg.terminations, rule, None)
    return rules


def broken_rules(task, command, rules):
    """Which robots break which rule. Like Isaac Lab, it looks before the motion moves on to the next frame."""
    command.time_steps -= 1
    broken = {
        rule: term.func(task, **term.params).nonzero().flatten().tolist() for rule, term in rules.items()
    }
    command.time_steps += 1
    return broken


@torch.inference_mode()
def play(env, policies, rules):
    """Run every policy on its own robot and note each robot's pose, and when it first broke a rule."""
    task = env.unwrapped
    command = task.command_manager.get_term("motion")
    robot = command.robot.data
    env.reset()
    obs = env.get_observations()

    poses = []
    lost = [None] * len(policies)
    for frame in range(command.motion.time_step_total):
        if frame > 0:
            obs, *_ = env.step(torch.cat([policy(obs[i : i + 1]) for i, policy in enumerate(policies)]))
            for rule, robots in broken_rules(task, command, rules).items():
                for i in robots:
                    lost[i] = lost[i] or (frame * task.step_dt, ENDINGS[rule])
        if not (command.time_steps == frame).all():
            raise RuntimeError("the robots and the motion are not at the same frame")
        position = robot.root_link_pos_w.torch - task.scene.env_origins
        poses.append(torch.cat([position, robot.root_link_quat_w.torch, robot.joint_pos.torch], dim=1).cpu())
    return torch.stack(poses, dim=1).numpy(), lost


def save(path, poses, command, iteration, lost):
    """Write one robot's try, and the motion it was following, as Isaac Lab lays out its clips."""
    motion = command.motion
    lost_at, reason = lost or (-1.0, "")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        fps=motion.fps,
        joint_names=command.robot.joint_names,
        body_names=["pelvis"],
        joint_pos=poses[:, 7:],
        body_pos_w=poses[:, None, :3],
        body_quat_w=poses[:, None, [6, 3, 4, 5]],  # stored as w x y z
        motion_joint_pos=motion.joint_pos.cpu().numpy(),
        motion_body_pos_w=motion.body_pos_w[:, :1].cpu().numpy(),
        motion_body_quat_w=motion.body_quat_w[:, :1, [3, 0, 1, 2]].cpu().numpy(),
        iteration=iteration,
        lost_at=lost_at,  # seconds, -1 if it never broke a rule
        lost_because=reason,
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint",
        nargs="+",
        required=True,
        help="model_*.pt files, or 'pretrained' for the ready-made jump",
    )
    add_policy_args(parser)
    parser.add_argument("--save", type=Path, required=True, help="the folder for the results")
    add_launcher_args(parser)
    args, settings = parse(parser)

    env_cfg, agent_cfg = make_config(args, len(args.checkpoint), settings)
    rules = calm_down(env_cfg)
    with launch_simulation(env_cfg, args):
        env = wrap_rsl_rl_env(gym.make(TASK, cfg=env_cfg), agent_cfg)
        loaded = [load_policy(path, env, agent_cfg) for path in args.checkpoint]
        policies, iterations = zip(*loaded, strict=True)
        poses, lost = play(env, policies, rules)
        command = env.unwrapped.command_manager.get_term("motion")
        for i, checkpoint in enumerate(args.checkpoint):
            path = args.save / f"{Path(checkpoint).stem}.npz"
            save(path, poses[i], command, iterations[i], lost[i])
            result = "lost it at {:.1f} s: {}".format(*lost[i]) if lost[i] else "finished"
            print(f"{path}: {iterations[i]:,} iterations, {result}")
        env.close()


if __name__ == "__main__":
    main()
