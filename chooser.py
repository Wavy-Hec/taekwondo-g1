"""The small network that picks the next move, for aim_task.py.

rsl_rl, which does the training, only knows actions that are numbers, such as the angle a joint should go to. Here an
action is a choice out of a list: which move, and how far to turn at its beginning. rsl_rl finds both classes by name.
"""

import torch
from rsl_rl.modules import MLP
from rsl_rl.modules.distribution import Distribution
from torch.distributions import Categorical, kl_divergence


class Choices(Distribution):
    """One or more questions, each with a list of possible answers. The network gives every answer a number, and the
    higher it is, the more often that answer gets picked."""

    def __init__(self, output_dim, sizes):
        super().__init__(output_dim)
        self.sizes = list(sizes)  # how many answers each question has

    @property
    def input_dim(self):
        return sum(self.sizes)

    def questions(self, numbers):
        return [Categorical(logits=part) for part in numbers.split(self.sizes, dim=-1)]

    def update(self, numbers):
        self.numbers = numbers

    def sample(self):
        return torch.stack([question.sample() for question in self.questions(self.numbers)], dim=-1).float()

    def deterministic_output(self, numbers):
        return torch.stack([part.argmax(dim=-1) for part in numbers.split(self.sizes, dim=-1)], dim=-1).float()

    def log_prob(self, picked):
        questions = self.questions(self.numbers)
        return sum(question.log_prob(picked[..., i]) for i, question in enumerate(questions))

    @property
    def entropy(self):
        return sum(question.entropy() for question in self.questions(self.numbers))

    def kl_divergence(self, old, new):
        """How much the choices have changed. rsl_rl learns more slowly if that is a lot."""
        return sum(map(kl_divergence, self.questions(old[0]), self.questions(new[0])))

    @property
    def params(self):
        return (self.numbers,)

    @property
    def mean(self):
        return self.deterministic_output(self.numbers)

    @property
    def std(self):  # rsl_rl writes it into its log
        return self.entropy


class OnlyWhenFree(torch.nn.Module):
    """The first number it sees is 1 if the robot is free, and 0 while it is busy with a move. Then all answers get the
    same number, whatever the network says. So it learns nothing from moments in which it had no choice."""

    def __init__(self, inputs, outputs, hidden_dims, activation):
        super().__init__()
        self.layers = MLP(inputs, outputs, hidden_dims, activation)

    def forward(self, sees):
        return self.layers(sees) * sees[..., :1]
