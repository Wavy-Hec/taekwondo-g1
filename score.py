"""Score a trained policy: 1,000 tries at the whole motion, each with one shove at a random moment.

Run it from the Isaac Lab folder. Start with the jump that comes already trained:

    uv run python ~/taekwondo-g1/score.py --checkpoint pretrained

Then your own runs, each with the motion it was trained on:

    uv run python ~/taekwondo-g1/score.py --motion ~/taekwondo-g1/kick.csv \\
        --checkpoint logs/rsl_rl/kick/<run>/model_29999.pt --save results/kick.json

If the run was trained with changed settings, add the same ones at the end. The test stays the same.

A try is finished when it gets to the end of the motion and breaks none of Isaac Lab's rules. It is finished roughly
when it gets there too, but a hand or foot was more than 25 cm too high or too low on the way. In a fast kick, being
a moment late is enough for that. Any other try ends early, because the body was more than 25 cm too high or too low, or
tilted very differently than the motion: by 78° if the motion stands upright. A fall can even be so violent that the
robot's simulation breaks. That has its own line.

These rules only look at heights and at tilt, so a robot that never turns in a spin kick can finish, and so can one that
skips a bow. That's why the score also says how far the robot is from where it should be, and when it is turned or
tilted away the most. These and the kick's height are averages over all tries that got to the end. The height is that of
an ankle, of the foot that goes highest in the recording.

Isaac Lab's own `play --evaluate` also counts finished tries, but some things are missing from it. Training shoves
the robot every 10 to 15 seconds, and a try is shorter than that, so a first try is never shoved. It ends every try
in which a hand or foot is off. And it doesn't measure the kick.
"""

import argparse
import json
import math
from pathlib import Path

import gymnasium as gym
import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import wrap_rsl_rl_env

from tracking import ENDINGS, LIMBS, TASK, add_policy_args, breaks, load_policy, make_config, take_out
from train import parse

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# distances that Isaac Lab measures in every step (_update_metrics in commands.py), and what the score calls them
ERRORS = {
    "error_body_pos": "body_error_cm",  # after moving and turning the recording to where the robot is
    "error_anchor_pos": "place_error_cm",
}


@torch.inference_mode()
def run_tries(env, policy, limbs):
    """Run every robot through its first try and note how it ended and what its feet did.

    limbs is the rule about hands and feet, which doesn't end a try here.
    """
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
    angles = torch.zeros(command.motion.time_step_total + 1, task.num_envs, device=task.device)
    steps, wrong_at = (torch.zeros(task.num_envs, device=task.device) for _ in range(2))
    endings = {rule: torch.zeros_like(running) for rule in ENDINGS}
    off = torch.zeros_like(running)  # whether a hand or foot was too high or too low at any moment
    for step in range(command.motion.time_step_total + 1):
        obs, _, dones, _ = env.step(policy(obs))
        ended = running & dones.bool()
        for rule in ENDINGS:
            endings[rule] |= ended & task.termination_manager.get_term(rule)
        running &= ~ended
        # a robot whose try just ended is already back at the start, so it is not measured any more
        off_now = running & breaks(limbs, task, command)
        wrong_at[(ended | off_now) & ~off] = step * task.step_dt  # the first thing that went wrong
        off |= off_now
        heights = command.robot_body_pos_w[:, feet, 2]
        peak[running] = torch.maximum(peak[running], heights[running])
        for name, total in errors.items():
            total[running] += command.metrics[name][running]
        angles[step, running] = command.metrics["error_anchor_rot"][running]
        steps[running] += 1
        if not running.any():
            break

    kicking = recording.max(dim=0).values.argmax()  # the foot that goes highest in the recording
    return {
        "seconds": seconds,
        "endings": endings,
        "off": off,
        "wrong_at": wrong_at,
        "kick": peak[:, kicking],
        "recorded_kick": recording[:, kicking].max().item(),
        "errors": {name: total / steps.clamp(min=1) for name, total in errors.items()},
        "angles": angles,  # how far each robot is turned or tilted away, in every step
    }


def summarize(tries):
    to_the_end = tries["endings"]["motion_end"]
    finished = to_the_end & ~tries["off"]
    summary = {"tries": len(finished), "seconds": round(tries["seconds"], 2)}
    summary["finished"] = int(finished.sum())
    summary["finished_roughly"] = int((to_the_end & tries["off"]).sum())
    # a try can break two rules in the same step, so these can add up to more than the tries that failed
    summary["ended_by"] = {
        reason: int((tries["endings"][rule] & ~to_the_end).sum())
        for rule, reason in ENDINGS.items()
        if rule != "motion_end"
    }
    if to_the_end.any():
        summary["kick_height_m"] = round(tries["kick"][to_the_end].mean().item(), 3)
        for name, result in ERRORS.items():
            summary[result] = round(100 * tries["errors"][name][to_the_end].mean().item(), 1)
        # the average of all tries in every step. An average over the steps would hide a bow that all of them skip
        angles = tries["angles"][:, to_the_end].mean(dim=1)
        summary["worst_angle_deg"] = round(math.degrees(angles.max().item()), 1)
        summary["worst_angle_at_s"] = round(tries["seconds"] * angles.argmax().item() / (len(angles) - 1), 1)
    summary["recorded_kick_height_m"] = round(tries["recorded_kick"], 3)
    if not finished.all():
        half_seconds = (tries["wrong_at"][~finished] * 2).long()
        summary["most_go_wrong_at_s"] = torch.bincount(half_seconds).argmax().item() / 2
    return summary


def report(summary):
    count = summary["tries"]
    print(f"\n{count} tries at a {summary['seconds']:.1f} s motion, each with one shove\n")
    results = {
        "finished": summary["finished"],
        "finished roughly: a hand or foot was too high or too low on the way": summary["finished_roughly"],
        **summary["ended_by"],
    }
    for result, number in results.items():
        print(f"  {number:>5}  {100 * number / count:5.1f}%  {result}")
    if "kick_height_m" in summary:
        kick, recorded = summary["kick_height_m"], summary["recorded_kick_height_m"]
        print("\n  in the tries that got to the end, on average")
        print(f"  highest foot  {kick:.2f} m, {recorded:.2f} m in the recording")
        print(f"  pose          {summary['body_error_cm']:.1f} cm off")
        print(f"  whole robot   {summary['place_error_cm']:.1f} cm from its place")
        angle, moment = summary["worst_angle_deg"], summary["worst_angle_at_s"]
        print(f"  direction     turned or tilted away by up to {angle:.0f}°, at {moment:.1f} s")
    if "most_go_wrong_at_s" in summary:
        start = summary["most_go_wrong_at_s"]
        print(f"\n  most go wrong between {start:.1f} and {start + 0.5:.1f} s")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint", required=True, help="a model_*.pt file, or 'pretrained' for the ready-made jump"
    )
    add_policy_args(parser)
    parser.add_argument("--tries", type=int, default=1000, help="%(default)s")
    parser.add_argument("--seed", type=int, default=42, help="the random numbers to start with (%(default)s)")
    parser.add_argument("--save", type=Path, help="also write the score to this .json file")
    add_launcher_args(parser)
    args, settings = parse(parser)

    env_cfg, agent_cfg = make_config(args, args.tries, settings)
    env_cfg.seed = agent_cfg.seed = args.seed
    env_cfg.events.push_robot.resample_interval_on_reset = True
    limbs = take_out(env_cfg, [LIMBS])[LIMBS]
    with launch_simulation(env_cfg, args):
        env = wrap_rsl_rl_env(gym.make(TASK, cfg=env_cfg), agent_cfg)
        policy, _ = load_policy(args.checkpoint, env, agent_cfg)
        summary = summarize(run_tries(env, policy, limbs))
        report(summary)
        if args.save:
            args.save.parent.mkdir(parents=True, exist_ok=True)
            args.save.write_text(json.dumps({"checkpoint": str(args.checkpoint), **summary}, indent=2) + "\n")
        env.close()


if __name__ == "__main__":
    main()
