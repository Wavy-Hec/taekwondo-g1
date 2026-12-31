"""Score a policy: 1,000 tries at the whole motion, with one shove in each.

train.py does this at the end. By hand, run it from the Isaac Lab folder:

    uv run python ~/taekwondo-g1/score.py --checkpoint pretrained
    uv run python ~/taekwondo-g1/score.py --motion ~/taekwondo-g1/kick.csv \\
        --checkpoint logs/rsl_rl/kick/<run>/model_29999.pt

'pretrained' is the jump that comes already trained. If the run was trained with
changed settings, add the same ones at the end. The test stays the same.
"""

import argparse
import json
import math
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env

from runs import TASK, parse, report
from tracking import FAILURES, LIMBS, add_policy_args, breaks, load_policy, make_config, take_out

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
ERRORS = ("error_body_pos", "error_anchor_pos", "error_anchor_rot")  # Isaac Lab measures these in every step


@torch.inference_mode()
def run_tries(env, policy, limb_rule):
    """Let every robot try the motion once, and write down how it goes."""
    task = env.unwrapped
    command = task.command_manager.get_term("motion")
    clips = list(zip(command.motion.motion_starts, command.motion.motion_ends, strict=True))
    lengths = [(end - start).item() * task.step_dt for start, end in clips]
    seconds = max(lengths)
    feet = torch.tensor([command.cfg.body_names.index(name) for name in FEET], device=task.device)
    peaks = torch.stack([command.motion.body_pos_w[start:end, feet, 2].amax(dim=0) for start, end in clips])
    robots = torch.arange(task.num_envs, device=task.device)
    # with many motions, every robot gets the next one. Of each, the foot counts that goes highest in it
    recorded, highest = peaks[robots % len(peaks)].max(dim=1)
    kicking = feet[highest]

    # the first shove comes at a random moment, and the second one would only come after the end
    shove = task.event_manager.get_term_cfg("push_robot")
    shove.interval_range_s = (0.0, min(lengths))
    env.reset()
    shove.interval_range_s = (seconds, seconds)
    obs = env.get_observations()

    running = torch.ones(task.num_envs, dtype=torch.bool, device=task.device)
    limb_off = torch.zeros_like(running)
    ended_by = {rule: torch.zeros_like(running) for rule in ("motion_end", *FAILURES)}
    good_steps = torch.zeros(task.num_envs, device=task.device)  # before anything goes wrong
    measured = []
    while running.any():
        obs, _, dones, _ = env.step(policy(obs))
        ended = running & dones.bool()
        for rule in ended_by:
            ended_by[rule] |= ended & task.termination_manager.get_term(rule)
        running &= ~ended  # these are already back at the start, so they don't count any more
        limb_off |= running & breaks(limb_rule, task, command)
        good_steps += running & ~limb_off
        foot = command.robot_body_pos_w[robots, kicking, 2]
        now = torch.stack([foot, *(command.metrics[name] for name in ERRORS)])
        measured.append(now.masked_fill(~running, torch.nan))  # some motions are over before others
    return {
        "seconds": seconds,
        "step": task.step_dt,
        "recorded_kicks": recorded,
        "ended_by": ended_by,
        "limb_off": limb_off,
        "good_steps": good_steps,
        "measured": measured,
    }


def summarize(tries):
    ended_by, limb_off = tries["ended_by"], tries["limb_off"]
    to_the_end = ended_by["motion_end"]
    finished = to_the_end & ~limb_off
    score = {
        "tries": len(finished),
        "seconds": round(tries["seconds"], 2),
        "finished": int(finished.sum()),
        "finished_roughly": int((to_the_end & limb_off).sum()),
        # a try can break two rules in the same step, so these can add up to more than the rest
        "ended_by": {reason: int((ended_by[rule] & ~to_the_end).sum()) for rule, reason in FAILURES.items()},
    }
    if to_the_end.any():
        # without the last step, in which all of these robots are already back at the start
        foot, pose, place, angle = torch.stack(tries["measured"][:-1], dim=1)[:, :, to_the_end]
        # of all tries in every step, so a bow that they skip stands out. 0 when no try runs anymore
        angle = angle.nanmean(dim=1).nan_to_num(0)
        score["kick_height_m"] = round(foot.nan_to_num(0).amax(dim=0).mean().item(), 3)
        score["body_error_cm"] = round(100 * pose.nanmean().item(), 1)
        score["place_error_cm"] = round(100 * place.nanmean().item(), 1)
        score["worst_angle_deg"] = round(math.degrees(angle.max().item()), 1)
        score["worst_angle_at_s"] = round(angle.argmax().item() * tries["step"], 1)
    same = to_the_end if to_the_end.any() else slice(None)
    score["recorded_kick_height_m"] = round(tries["recorded_kicks"][same].mean().item(), 3)
    if not finished.all():
        half_seconds = (tries["good_steps"][~finished] * tries["step"] * 2).long()
        score["most_go_wrong_at_s"] = torch.bincount(half_seconds).argmax().item() / 2
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_policy_args(parser)
    parser.add_argument("--tries", type=int, default=1000, help="how many (%(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="for the random numbers (%(default)s)")
    parser.add_argument("--save", type=Path, help="also write the score to this .json file")
    parser.add_argument("--blows", action="store_true", help="hit the robot now and then, as in blows.py")
    add_launcher_args(parser)
    args, settings = parse(parser)

    env_cfg, agent_cfg = make_config(args, args.tries, settings, args.blows)
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.events.push_robot.resample_interval_on_reset = True
    limb_rule = take_out(env_cfg, LIMBS)
    with launch_simulation(env_cfg, args):
        env = wrap_rsl_rl_env(gym.make(TASK, cfg=env_cfg), agent_cfg)
        policy, _ = load_policy(args.checkpoint, env, agent_cfg)
        score = summarize(run_tries(env, policy, limb_rule))
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps({"checkpoint": args.checkpoint, **score}, indent=2) + "\n")
        report(score)
        env.close()


if __name__ == "__main__":
    main()
