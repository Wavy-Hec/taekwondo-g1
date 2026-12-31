"""An opponent without a body, for aim.py: a trunk and a head at some place in front of each robot.

It has the height of a G1. It stands there or walks about, but it never hits back.
"""

import math

import torch
from isaaclab.utils.math import quat_apply

from blows import KICK_SPEED

NEAR, FAR = 1.0, 2.5  # m, how far away it appears
SIDE = math.radians(60)  # how far to the side at most
STANDS = 0.3  # this share stands still, and the others walk
FASTEST = 0.5  # m/s
CHANGES = 0.5  # how often it goes on in another way, on average, in times per second
CLOSEST, RING = 0.6, 3.0  # m, it doesn't come closer and doesn't go further away
TRUNK, HEAD = (0.16, 0.65, 1.1), (0.10, 1.2)  # m: radius, from and to which height, and radius and height of the middle
TOES = (0.12, 0.0, -0.02)  # m from the ankle


def direction(angle):
    return torch.stack([angle.cos(), angle.sin()], dim=1)


class Ghosts:
    """One for each robot. All places are in m from the middle of the robot's own field."""

    def __init__(self, robots, device):
        self.place = torch.zeros(robots, 2, device=device)
        self.speed = torch.zeros(robots, 2, device=device)  # m/s
        self.stands, self.changes = STANDS, CHANGES  # the test has other opponents

    def appear(self, robots, spot, facing):
        """In front of these robots, which stand at this spot and look that way."""
        far, side = torch.rand(2, len(robots), device=spot.device)
        angle = facing + SIDE * (2 * side - 1)
        self.place[robots] = spot + (NEAR + (FAR - NEAR) * far)[:, None] * direction(angle)
        self.go_on(robots)

    def go_on(self, robots):
        """In a new direction, or not at all."""
        stands, angle, pace = torch.rand(3, len(robots), device=self.place.device)
        self.speed[robots] = direction(2 * math.pi * angle) * (FASTEST * pace * (stands >= self.stands))[:, None]

    def walk(self, spot, seconds):
        self.go_on((torch.rand(len(spot), device=spot.device) < self.changes * seconds).nonzero()[:, 0])
        away = self.place + self.speed * seconds - spot
        far = away.norm(dim=1, keepdim=True)
        self.place[:] = spot + away / far * far.clamp(CLOSEST, RING)

    def hit_by(self, ankles, turned, speeds):
        """Which feet are in it and fast enough for a kick. Of each foot, the ankle and the toes count."""
        toes = ankles + quat_apply(turned, torch.tensor(TOES, device=ankles.device).expand_as(ankles))
        points = torch.stack([ankles, toes], dim=2)  # robots x feet x points x 3
        beside, height = (points[..., :2] - self.place[:, None, None]).norm(dim=-1), points[..., 2]
        trunk = (beside < TRUNK[0]) & (height > TRUNK[1]) & (height < TRUNK[2])
        head = beside**2 + (height - HEAD[1]) ** 2 < HEAD[0] ** 2
        return (trunk | head).any(dim=-1) & (speeds.norm(dim=-1) > KICK_SPEED)
