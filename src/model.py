
import torch
from torch import nn


class FunctionApproximator(nn.Module):
    def __init__(self, hidden_units=32):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(1, hidden_units),
            nn.Tanh(),
            nn.Linear(hidden_units, 1)
        )

    def forward(self, x):
        return self.network(x)


