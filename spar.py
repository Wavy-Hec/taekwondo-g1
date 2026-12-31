"""Let two trained policies do a drill together, in one simulation: the attacker and the defender.

It runs in Isaac Lab's folder. With one try, it's a calm one like in replay.py, and it saves attacker.npz and
defender.npz for film.py:

    uv run python ~/taekwondo-g1/spar.py --save ~/taekwondo-g1/results/sparring --device cpu \\
        --attacker logs/rsl_rl/attacker/<run>/model_X.pt --defender logs/rsl_rl/defender/<run>/model_X.pt

With --tries 1000, every try has another start, another floor and a shove for both, like in score.py. It counts who
falls, and what the feet touch.
"""

import argparse
import json
from pathlib import Path

import torch
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg
from isaaclab_newton.envs.mdp import solver_fault
from isaaclab_tasks.core.motion_tracking.motion_tracking_env_cfg import TerminationsCfg

from replay import pose, save
from ring import ROLES, make_config, place
from runs import HERE
from tracking import LOWEST, below, breaks

SIZES = (157, 512, 256, 128, 29)  # of the policy's layers, from what it sees to where its joints should go
PARTS = {"trunk": ("pelvis", "torso"), "arms": ("shoulder", "elbow", "wrist"), "legs": ("hip", "knee", "ankle")}
TOUCH = 1.0  # N


def load_policy(checkpoint, device):
    saved, layers = torch.load(checkpoint, map_location=device)["actor_state_dict"], []
    for before, after in zip(SIZES, SIZES[1:], strict=False):
        layers += [torch.nn.Linear(before, after), torch.nn.ELU()]
    network = torch.nn.Sequential(*layers[:-1]).to(device)
    network.load_state_dict({name.removeprefix("mlp."): saved[name] for name in saved if name.startswith("mlp.")})
    return network


def fall_rules(role):
    """The same rules as in score.py. Whoever breaks one has fallen."""
    rules = TerminationsCfg()
    rules.anchor_pos.params["command_name"] = role
    rules.anchor_ori.params.update(command_name=role, asset_cfg=SceneEntityCfg(role))
    floor = [
        TerminationTermCfg(func=below, params={"part": part, "height": height, "command_name": role})
        for part, height in LOWEST.values()
    ]
    return [rules.anchor_pos, rules.anchor_ori, *floor]


def feet_on(task):
    """For each role, and each part of the other robot: in which tries one of its feet touches it right now."""
    sensor = task.scene.sensors["touches"]
    force = sensor.data.force_matrix_w_history.torch.norm(dim=-1).amax(dim=1) > TOUCH  # tries x attacker x defender
    names = [[name.split("/")[-1] for name in side] for side in (sensor.sensor_names, sensor.filter_object_names)]
    touched = {}
    for role, table, (own, other) in zip(ROLES, (force, force.mT), (names, names[::-1]), strict=True):
        feet = [i for i, name in enumerate(own) if "ankle_roll" in name]
        for part, words in PARTS.items():
            links = [i for i, name in enumerate(other) if any(word in name for word in words)]
            touched[role, part] = table[:, feet][:, :, links].flatten(1).any(dim=1)
    return touched


def start(task, seconds):
    """Everything back to the start. Each robot gets one shove at a random moment, if it gets any."""
    shoves = [task.event_manager.get_term_cfg(name) for name in task.event_manager.active_terms.get("interval", [])]
    for shove in shoves:
        shove.interval_range_s = (0.0, seconds)
    sees, _ = task.reset()
    for shove in shoves:
        shove.interval_range_s = (seconds, seconds)
    return sees


@torch.inference_mode()
def run_drill(task, policies):
    """Both do the whole drill once. Returns the poses of the first try, and for every try: when each robot fell, what
    the feet touched, and how far the two were from the distance they should have."""
    commands = [task.command_manager.get_term(role) for role in ROLES]
    rules = [fall_rules(role) for role in ROLES]
    sees = start(task, commands[0].motion.time_step_total * task.step_dt)
    poses = [[pose(command.robot.data, task)[0]] for command in commands]
    fell_at = torch.full((len(ROLES), task.num_envs), torch.inf, device=task.device)
    touched, off = {}, []
    for frame in range(1, commands[0].motion.time_step_total):
        steps = [policy(sees[role]) for policy, role in zip(policies, ROLES, strict=True)]
        sees, *_ = task.step(torch.cat(steps, dim=1))
        for robot, command in enumerate(commands):
            fallen = solver_fault(task) | torch.stack([breaks(rule, task, command) for rule in rules[robot]]).any(dim=0)
            fell_at[robot, fallen & fell_at[robot].isinf()] = frame * task.step_dt
            poses[robot].append(pose(command.robot.data, task)[0])
        standing = fell_at.isinf().all(dim=0)  # after a fall, nothing counts any more
        for key, now in feet_on(task).items():
            touched[key] = touched.get(key, False) | (now & standing)
        off.append(place(task, ROLES[0])[standing, :2].norm(dim=1))
    return [torch.stack(robot).cpu().numpy() for robot in poses], fell_at, touched, torch.cat(off)


def summarize(fell_at, touched, off):
    """Counts the tries. If both fall, it's the first one that counts, because it often takes the other one along."""
    score = {"tries": fell_at.shape[1], "both_finished": int(fell_at.isinf().all(dim=0).sum())}
    for robot, role in enumerate(ROLES):
        score[f"{role}_fell_first"] = int((fell_at[robot] < fell_at[1 - robot]).sum())
    score["fell_at_once"] = int(((fell_at[0] == fell_at[1]) & fell_at[0].isfinite()).sum())
    for role in ROLES:
        score[f"{role}s_foot_touched"] = {part: int(touched[role, part].sum()) for part in PARTS}
    score["distance_error_cm"] = round(100 * off.mean().item(), 1)
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for role in ROLES:
        parser.add_argument(f"--{role}", required=True, help="its model_*.pt file")
        parser.add_argument(f"--{role}-motion", type=Path, default=HERE / f"{role}.csv", help="what it follows")
    parser.add_argument("--tries", type=int, default=1, help="how many (%(default)s)")
    parser.add_argument("--seed", type=int, default=42, help="for the random numbers (%(default)s)")
    parser.add_argument("--save", type=Path, required=True, help="the folder for the results")
    add_launcher_args(parser)
    args = parser.parse_args()
    args.save.mkdir(parents=True, exist_ok=True)
    cfg = make_config((args.attacker_motion, args.defender_motion), args.tries, args.seed, args.device or "cuda:0")
    with launch_simulation(cfg, args):
        task = ManagerBasedRLEnv(cfg=cfg)
        policies = [load_policy(checkpoint, task.device) for checkpoint in (args.attacker, args.defender)]
        poses, *results = run_drill(task, policies)
        score = summarize(*results)
        print(json.dumps(score, indent=2))
        if args.tries > 1:
            (args.save / "score.json").write_text(json.dumps(score, indent=2) + "\n")
        else:
            for role, robot in zip(ROLES, poses, strict=True):
                save(args.save / f"{role}.npz", robot, task.command_manager.get_term(role))
        task.close()


if __name__ == "__main__":
    main()
