"""Aiming, the second step on the way to free sparring: a robot that sees an opponent and does one move after the other.

aim_task.py trains a small network to pick these moves. The policy that has learned them (moves.py) stays as it is, and
the opponent is a ghost (ghost.py).
"""

import math

import torch
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import euler_xyz_from_quat, quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul
from isaaclab_tasks.core.motion_tracking.mdp.commands import MotionCommand

from blows import FEET
from ghost import Ghosts
from moves import MOST, TURN
from routine import ease

TURNS = torch.linspace(-math.radians(MOST), math.radians(MOST), 13)  # what a robot can pick, from right to left
OPPONENT = math.radians(-65)  # in the guard, the opponent is this far to the right of where the pelvis faces


def heading(quaternion):
    return euler_xyz_from_quat(quaternion)[2]


def around(angle):
    """A turn around the vertical."""
    return quat_from_euler_xyz(0 * angle, 0 * angle, angle)


def flat(places):
    """The same places on the floor, with a height of 0."""
    return torch.nn.functional.pad(places, (0, 1))


class Moves(MotionCommand):
    """The moves, as something that the body follows. A robot waits in its guard until it gets the next one. Then that
    move is turned and shifted, so that it begins where the robot's last one ended."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.metrics = {"error_anchor_pos": self.metrics["error_anchor_pos"]}
        self.set_up()

    def set_up(self):
        zeros = torch.zeros(self.num_envs, device=self.device)
        self.move, self.busy = zeros.long(), zeros.bool()
        self.spot, self.way = zeros[:, None].repeat(1, 2), zeros.clone()  # where the move began, and facing which way
        self.turn = zeros.clone()  # how far the robot turns at its beginning
        self.landed = zeros.bool()  # if this move has already hit the opponent
        self.ghosts = Ghosts(self.num_envs, self.device)

    def stand(self, robots, spot, way):
        """Wait here in the guard. That is the first pose of every move."""
        self.spot[robots], self.way[robots], self.turn[robots] = spot, way, 0
        self.busy[robots] = False
        self.time_steps[robots] = self.motion.motion_starts[self.move[robots]]

    def begin(self, robots, move, turn):
        self.move[robots], self.turn[robots] = move, turn
        self.busy[robots], self.landed[robots] = True, False
        self.time_steps[robots] = self.motion.motion_starts[move]

    @property
    def steps_left(self):
        return (self.motion.motion_ends[self.move] - 1 - self.time_steps) * self.busy

    @property
    def angle(self):
        """How far each robot's move is turned right now, against the recording."""
        first = self.motion.motion_starts[self.move]
        part = ((self.time_steps - first) * self._env.step_dt / TURN).clamp(max=1)
        return self.way + self.turn * ease(part) - heading(self.motion.body_quat_w[first, 0])

    def turned(self, vectors):
        """Of each robot's bodies."""
        return quat_apply(around(self.angle)[:, None].expand(*vectors.shape[:2], 4), vectors)

    @property
    def body_pos_w(self):
        first = self.motion.motion_starts[self.move]
        began = flat(self.motion.body_pos_w[first, 0, :2])  # where the pelvis was then in the recording
        since_then = self.motion.body_pos_w[self.time_steps] - began[:, None]
        spot = flat(self.spot) + self._env.scene.env_origins
        return spot[:, None] + self.turned(since_then)

    @property
    def body_quat_w(self):
        recorded = self.motion.body_quat_w[self.time_steps]
        return quat_mul(around(self.angle)[:, None].expand_as(recorded), recorded)

    @property
    def anchor_pos_w(self):
        return self.body_pos_w[:, self.motion_anchor_body_index]

    @property
    def anchor_quat_w(self):
        return self.body_quat_w[:, self.motion_anchor_body_index]

    @property
    def joint_vel(self):
        return self.motion.joint_vel[self.time_steps] * self.busy[:, None]  # nothing moves while it waits

    @property
    def pelvis(self):
        return (self.body_pos_w[:, 0] - self._env.scene.env_origins)[:, :2]

    @property
    def facing(self):
        return heading(self.body_quat_w[:, 0])

    def _update_metrics(self):
        self.metrics["error_anchor_pos"] = (self.anchor_pos_w - self.robot_anchor_pos_w).norm(dim=-1)

    def _resample_command(self, env_ids):
        """A new try."""
        super()._resample_command(env_ids)  # puts the robot at the beginning of a move, so into its guard
        robots = torch.arange(self.num_envs, device=self.device)[env_ids]
        first = self.time_steps[robots]
        self.move[robots], self.landed[robots] = robots % len(self.motion.motion_starts), False
        self.stand(robots, self.motion.body_pos_w[first, 0, :2], heading(self.motion.body_quat_w[first, 0]))
        self.ghosts.appear(robots, self.spot[robots], self.way[robots] + OPPONENT)

    def _update_command(self):
        self.time_steps += self.busy
        over = (self.busy & (self.steps_left <= 0)).nonzero()[:, 0]
        self.stand(over, self.pelvis[over], self.facing[over])
        hit = over[self.landed[over]]  # the next opponent, please
        self.ghosts.appear(hit, self.spot[hit], self.way[hit] + OPPONENT)
        self.ghosts.walk(self.pelvis, self._env.step_dt)


class Lands(ManagerTermBase):
    """The reward: 1 for a move that lands. The foot gets pushed back, as if there was somebody."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.feet = self.robot.find_bodies(FEET)[0]

    def __call__(self, env):
        moves, blows = env.command_manager.get_term("motion"), env.event_manager.get_term_cfg("blows").func
        body = self.robot.data
        ankles = body.body_pos_w.torch[:, self.feet] - env.scene.env_origins[:, None]
        turned, speeds = body.body_quat_w.torch[:, self.feet], body.body_lin_vel_w.torch[:, self.feet]
        hits = moves.ghosts.hit_by(ankles, turned, speeds) & ~moves.landed[:, None]
        moves.landed |= hits.any(dim=1)
        robots, foot = hits.nonzero(as_tuple=True)
        blows.strike(robots, blows.targets + foot, -speeds[robots, foot])
        blows.left[robots, blows.targets + foot] += 1  # Blows takes one off before the first push
        return hits.any(dim=1).float()


def sees(env):
    """What the network gets: is the robot free, and where is the opponent, from where the robot stands in its guard?"""
    moves = env.command_manager.get_term("motion")
    front = around(moves.facing + OPPONENT)
    there = quat_apply_inverse(front, flat(moves.ghosts.place - moves.pelvis))[:, :2]
    walks = quat_apply_inverse(front, flat(moves.ghosts.speed))[:, :2]
    far = there.norm(dim=1, keepdim=True)
    seconds = moves.steps_left[:, None] * env.step_dt
    return torch.cat(
        [~moves.busy[:, None], there, far, there / far, walks, seconds, moves.landed[:, None]], dim=1
    ).float()
