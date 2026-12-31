"""Let a checkpoint try the motion once, and save what the robot did.

train.py does this for every GIF. By hand, run it from the Isaac Lab folder:

    uv run python ~/taekwondo-g1/replay.py --motion ~/taekwondo-g1/kick.csv \\
        --checkpoint logs/rsl_rl/kick/<run>/model_1000.pt \\
        --save ~/taekwondo-g1/results/kick/model_1000.npz

It's a calm try: exactly on the motion at the start, no shoves, no sensor noise,
normal weight and average grip. After a failure the robot carries on, so the GIF
from render.py shows what happens next.
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env

from runs import TASK, parse
from tracking import FAILURES, LIMBS, add_policy_args, breaks, load_policy, make_config, take_out

GRIP = 0.8  # the middle of training's 0.4 to 1.2


def calm_down(env_cfg):
    command, events = env_cfg.commands.motion, env_cfg.events
    command.pose_range = command.velocity_range = {}
    command.joint_position_range = (0.0, 0.0)
    env_cfg.observations.policy.enable_corruption = False
    events.push_robot = events.base_mass = None
    grip = events.physics_material.params
    grip["static_friction_range"] = grip["dynamic_friction_range"] = (GRIP, GRIP)


def pose(robot, task):
    """Where the robots are, their direction, and the angles of their joints."""
    place = robot.root_link_pos_w.torch - task.scene.env_origins
    return torch.cat([place, robot.root_link_quat_w.torch, robot.joint_pos.torch], dim=1)


@torch.inference_mode()
def play(env, policy, rules):
    """Returns the robot's pose in every frame, and the second in which it first broke each rule."""
    task = env.unwrapped
    command = task.command_manager.get_term("motion")
    robot = command.robot.data
    env.reset()
    obs = env.get_observations()
    poses, broken_at = [], {}
    for frame in range(command.motion.time_step_total):
        if frame > 0:
            obs, *_ = env.step(policy(obs))
            for name, rule in rules.items():
                if breaks(rule, task, command)[0]:
                    broken_at.setdefault(name, frame * task.step_dt)
        poses.append(pose(robot, task))
    return torch.cat(poses).cpu().numpy(), broken_at


def save(path, poses, command, **how_it_went):
    """Write the try and the motion it followed, laid out like Isaac Lab's own clips."""
    motion = command.motion
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        fps=motion.fps,
        joint_names=command.robot.joint_names,
        body_names=["pelvis"],
        joint_pos=poses[:, 7:],
        body_pos_w=poses[:, None, :3],
        body_quat_w=poses[:, None, [6, 3, 4, 5]],  # w x y z
        motion_joint_pos=motion.joint_pos.cpu().numpy(),
        motion_body_pos_w=motion.body_pos_w[:, :1].cpu().numpy(),
        motion_body_quat_w=motion.body_quat_w[:, :1, [3, 0, 1, 2]].cpu().numpy(),
        **how_it_went,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_policy_args(parser)
    parser.add_argument("--save", type=Path, required=True, help="the .npz file to write")
    add_launcher_args(parser)
    args, settings = parse(parser)

    env_cfg, agent_cfg = make_config(args, 1, settings)
    calm_down(env_cfg)
    rules = {name: take_out(env_cfg, name) for name in (*FAILURES, LIMBS)}
    with launch_simulation(env_cfg, args):
        env = wrap_rsl_rl_env(gym.make(TASK, cfg=env_cfg), agent_cfg)
        policy, iteration = load_policy(args.checkpoint, env, agent_cfg)
        poses, broken_at = play(env, policy, rules)

        off_at = broken_at.pop(LIMBS, -1.0)  # -1 if it never was
        result = "finished" if off_at < 0 else f"finished, with a hand or foot off at {off_at:.1f} s"
        lost_at = -1.0
        if broken_at:
            rule = min(broken_at, key=broken_at.get)  # the one it broke first
            lost_at = broken_at[rule]
            result = f"failed at {lost_at:.1f} s: {FAILURES[rule]}"
        command = env.unwrapped.command_manager.get_term("motion")
        save(args.save, poses, command, iteration=iteration, lost_at=lost_at, off_at=off_at)
        print(f"{args.save}: {iteration:,} iterations, {result}")
        env.close()


if __name__ == "__main__":
    main()
