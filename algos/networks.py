from __future__ import annotations

"""Basic network definitions for PAPD on NASim.

- ActorMLP: maps flattened observation to logits over discrete actions.
- CriticMLP: maps flattened observation to (V_r, V_c) value estimates.
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActorMLP(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes=(256, 256)) -> None:
        super().__init__()
        layers = []
        last_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        self.body = nn.Sequential(*layers)
        self.logits_head = nn.Linear(last_dim, n_actions)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = self.body(obs)
        logits = self.logits_head(x)
        return logits


class CriticMLP(nn.Module):
    def __init__(self, obs_dim: int, hidden_sizes=(256, 256)) -> None:
        super().__init__()
        layers = []
        last_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(last_dim, h))
            layers.append(nn.ReLU())
            last_dim = h
        self.body = nn.Sequential(*layers)
        self.vr_head = nn.Linear(last_dim, 1)
        self.vc_head = nn.Linear(last_dim, 1)

    def forward(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.body(obs)
        v_r = self.vr_head(x).squeeze(-1)
        v_c = self.vc_head(x).squeeze(-1)
        return v_r, v_c
