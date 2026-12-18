
"""Learnable covariance components for a two-basis mixed-effects model."""

import math

import torch
from torch import nn


class LearnableCovariance(nn.Module):
    def __init__(self, init_D_diag=0.5, init_sigma2=1.0):
        super().__init__()

        if init_D_diag <= 0 or init_sigma2 <= 0:
            raise ValueError("Initial variances must be positive.")

        self.log_l00 = nn.Parameter(
            torch.tensor(0.5 * math.log(init_D_diag))
        )
        self.l10 = nn.Parameter(torch.tensor(0.0))
        self.log_l11 = nn.Parameter(
            torch.tensor(0.5 * math.log(init_D_diag))
        )

        self.log_sigma2 = nn.Parameter(
            torch.tensor(math.log(init_sigma2))
        )

    def forward(self):
        l00 = torch.exp(self.log_l00)
        l11 = torch.exp(self.log_l11)

        zero = torch.zeros_like(l00)

        L = torch.stack([
            torch.stack([l00, zero]),
            torch.stack([self.l10, l11]),
        ])

        D = L @ L.T
        sigma2 = torch.exp(self.log_sigma2)

        return D, sigma2
