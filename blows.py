"""Blows for the training: as if somebody hit the robot, and as if its own kicks landed.

With two robots in one simulation, a landed kick pushed the foot straight back with 4 to 20 Ns, for 40 to 100 ms. The
one who gets kicked feels the same. Training with a second robot would take about four times as long, so here
something invisible pushes instead. tracking.py adds this with presets=blows.
"""

import torch
from isaaclab.managers import ManagerTermBase

IMPULSE = (4.0, 20.0)  # Ns
STEPS = (2, 5)  # how long a blow lasts, in steps of 20 ms
UPWARDS = 0.3  # a blow comes from the side, and at most this much from above or below
KICK_HEIGHT, KICK_SPEED = 0.45, 2.0  # m and m/s. A foot that is higher and faster is kicking
TARGETS = ["pelvis", "torso_link", ".*_shoulder_roll_link", ".*_elbow_link", ".*_knee_link"]
FEET = [".*_ankle_roll_link"]


class Blows(ManagerTermBase):
    """Isaac Lab calls it in every step."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        targets, self.feet = (self.robot.find_bodies(words)[0] for words in (TARGETS, FEET))
        self.targets, self.parts = len(targets), [*targets, *self.feet]
        self.force = torch.zeros(env.num_envs, len(self.parts), 3, device=env.device)  # N, on each part
        self.left = torch.zeros(env.num_envs, len(self.parts), dtype=torch.long, device=env.device)  # steps
        self.kicking = torch.zeros(env.num_envs, len(self.feet), dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        env_ids = slice(None) if env_ids is None else env_ids
        self.force[env_ids], self.left[env_ids], self.kicking[env_ids] = 0, 0, False

    def __call__(self, env, env_ids, every=3.0, lands=0.5):
        """Somebody hits the robot every few seconds, and this share of its kicks land."""
        self.left -= 1
        self.force[self.left <= 0] = 0

        # somebody hits one of its parts
        now = torch.rand(env.num_envs, device=env.device) < env.step_dt / every
        part = torch.randint(self.targets, (env.num_envs,), device=env.device)
        way = torch.randn(env.num_envs, 3, device=env.device)
        way[:, 2] = way[:, :2].norm(dim=1) * UPWARDS * (2 * torch.rand(env.num_envs, device=env.device) - 1)
        self.strike(now.nonzero()[:, 0], part[now], way[now])

        # its own kick lands. Each kick has one chance, when it begins. It is over when the foot comes down, and not
        # when it slows down at the top
        height = self.robot.data.body_pos_w.torch[:, self.feet, 2]
        speed = self.robot.data.body_lin_vel_w.torch[:, self.feet]
        kicking = (height > KICK_HEIGHT) & (speed.norm(dim=-1) > KICK_SPEED)
        landed = kicking & ~self.kicking & (torch.rand_like(height) < lands)
        self.kicking = (height > KICK_HEIGHT) & (self.kicking | kicking)
        robots, foot = landed.nonzero(as_tuple=True)
        self.strike(robots, self.targets + foot, -speed[robots, foot])

        self.robot.permanent_wrench_composer.set_forces_and_torques_index(
            forces=self.force, body_ids=self.parts, is_global=True
        )

    def strike(self, robots, part, way):
        """Start a blow: a constant force on this part of each robot, for some steps."""
        steps = torch.randint(STEPS[0], STEPS[1] + 1, (len(robots),), device=way.device)
        impulse = torch.empty(len(robots), device=way.device).uniform_(*IMPULSE)
        strength = impulse / (steps * self._env.step_dt)
        self.force[robots, part] = way / way.norm(dim=1, keepdim=True) * strength[:, None]
        self.left[robots, part] = steps
