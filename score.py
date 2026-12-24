"""Score a trained policy: 1,000 tries at the whole motion, each with one shove at a random moment.

Run it from the Isaac Lab folder. Start with the jump that comes already trained:

    uv run python ~/taekwondo-g1/score.py --checkpoint pretrained

Then your own runs, each with the motion it was trained on:

    uv run python ~/taekwondo-g1/score.py --motion ~/taekwondo-g1/kick.csv \\
        --checkpoint logs/rsl_rl/kick/<run>/model_29999.pt --save results/kick.json

If the run was trained with changed settings, add the same ones at the end. The test stays the same.

A try counts as finished when it breaks none of Isaac Lab's rules, and those only look at heights and at tilt. A
robot that never turns in a spin kick can finish. So the score also says how far the robot is from where it should
be, and how far it is turned or tilted away. These and the kick's height are averages over the tries that finished.
The height is that of an ankle, of the foot that goes highest in the recording.

Isaac Lab's own `play --evaluate` also counts finished tries, but two things are missing from it. Training
shoves the robot every 10 to 15 seconds, and a try is shorter than that, so a first try is never shoved.
And it doesn't measure the kick.
"""

import argparse
import json
import math
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env

from tracking import ENDINGS, TASK, add_policy_args, load_policy, make_config
from train import parse

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# what Isaac Lab measures in every step (_update_metrics in commands.py), what the score calls it, and what turns
# it into cm or degrees
ERRORS = {
    "error_body_pos": ("body_error_cm", 100),  # after moving and turning the recording to where the robot is
    "error_anchor_pos": ("place_error_cm", 100),
    "error_anchor_rot": ("angle_error_deg", math.degrees(1)),
}


@torch.inference_mode()
def run_tries(env, policy):
    """Run every robot through its first try and note how it ended and what its feet did."""
    task = env.unwrapped
    command = task.command_manager.get_term("motion")
    feet = [command.cfg.body_names.index(name) for name in FEET]
    recording = command.motion.body_pos_w[:, feet, 2]
    seconds = command.motion.time_step_total * task.step_dt

    # one shove per try, as hard as in training, at a random moment of the motion
    shove = task.event_manager.get_term_cfg("push_robot")
    shove.interval_range_s = (0.0, seconds)
    env.reset()
    shove.interval_range_s = (seconds, seconds)  # a second one would only come after the motion has ended
    obs = env.get_observations()

    running = torch.ones(task.num_envs, dtype=torch.bool, device=task.device)
    peak = torch.zeros(task.num_envs, len(FEET), device=task.device)
    errors = {name: torch.zeros(task.num_envs, device=task.device) for name in ERRORS}
    steps, ended_at = (torch.zeros(task.num_envs, device=task.device) for _ in range(2))
    endings = {rule: torch.zeros_like(running) for rule in ENDINGS}
    for step in range(command.motion.time_step_total + 1):
        obs, _, dones, _ = env.step(policy(obs))
        ended = running & dones.bool()
        for rule in ENDINGS:
            endings[rule] |= ended & task.termination_manager.get_term(rule)
        ended_at[ended] = step * task.step_dt
        running &= ~ended
        # a robot whose try just ended is already back at the start, so it is not measured any more
        heights = command.robot_body_pos_w[:, feet, 2]
        peak[running] = torch.maximum(peak[running], heights[running])
        for name, total in errors.items():
            total[running] += command.metrics[name][running]
        steps[running] += 1
        if not running.any():
            break

    kicking = recording.max(dim=0).values.argmax()  # the foot that goes highest in the recording
    return {
        "seconds": seconds,
        "endings": endings,
        "ended_at": ended_at,
        "kick": peak[:, kicking],
        "recorded_kick": recording[:, kicking].max().item(),
        "errors": {name: total / steps.clamp(min=1) for name, total in errors.items()},
    }


def summarize(tries):
    finished = tries["endings"]["motion_end"]
    count = len(finished)
    summary = {"tries": count, "seconds": round(tries["seconds"], 2), "finished": int(finished.sum())}
    # a try can break two rules in the same step, so these can add up to more than the tries that failed
    summary["ended_by"] = {
        reason: int((tries["endings"][rule] & ~finished).sum())
        for rule, reason in ENDINGS.items()
        if rule != "motion_end"
    }
    if finished.any():
        summary["kick_height_m"] = round(tries["kick"][finished].mean().item(), 3)
        for name, (result, scale) in ERRORS.items():
            summary[result] = round(scale * tries["errors"][name][finished].mean().item(), 1)
    summary["recorded_kick_height_m"] = round(tries["recorded_kick"], 3)
    if not finished.all():
        half_seconds = (tries["ended_at"][~finished] * 2).long()
        summary["most_fail_at_s"] = torch.bincount(half_seconds).argmax().item() / 2
    return summary


def report(summary):
    count = summary["tries"]
    print(f"\n{count} tries at a {summary['seconds']:.1f} s motion, each with one shove\n")
    print(f"  {summary['finished']:>5}  {100 * summary['finished'] / count:5.1f}%  finished")
    for reason, number in summary["ended_by"].items():
        print(f"  {number:>5}  {100 * number / count:5.1f}%  {reason}")
    if summary["finished"]:
        kick, recorded = summary["kick_height_m"], summary["recorded_kick_height_m"]
        place, angle = summary["place_error_cm"], summary["angle_error_deg"]
        print("\n  in the tries that finished, on average")
        print(f"  highest foot  {kick:.2f} m, {recorded:.2f} m in the recording")
        print(f"  pose          {summary['body_error_cm']:.1f} cm off")
        print(f"  whole robot   {place:.1f} cm from its place, {angle:.0f}° turned or tilted away")
    if "most_fail_at_s" in summary:
        start = summary["most_fail_at_s"]
        print(f"  most fail     between {start:.1f} and {start + 0.5:.1f} s")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint", required=True, help="a model_*.pt file, or 'pretrained' for the ready-made jump"
    )
    add_policy_args(parser)
    parser.add_argument("--tries", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save", type=Path, help="also write the score to this .json file")
    add_launcher_args(parser)
    args, settings = parse(parser)

    env_cfg, agent_cfg = make_config(args, args.tries, settings)
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.events.push_robot.resample_interval_on_reset = True
    with launch_simulation(env_cfg, args):
        env = wrap_rsl_rl_env(gym.make(TASK, cfg=env_cfg), agent_cfg)
        policy, _ = load_policy(args.checkpoint, env, agent_cfg)
        summary = summarize(run_tries(env, policy))
        report(summary)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps({"checkpoint": str(args.checkpoint), **summary}, indent=2) + "\n")
        env.close()


if __name__ == "__main__":
    main()
