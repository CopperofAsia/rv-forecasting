"""Small MLP for realized-volatility regression (proposal 4.2/4.3).

Two knobs added for the diagnostic phase, both default to the old behavior:
  * output:       "softplus" (old) | "linear"
  * target_space: "raw" (old) | "log"
With output="linear" and target_space="log", forward() returns log-sigma and
predict_sigma() exponentiates back. With defaults, behaves exactly as before.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class VolMLP(nn.Module):
    def __init__(self, n_features: int, hidden: tuple[int, ...] = (64, 32),
                 dropout: float = 0.0,
                 output: str = "softplus",
                 target_space: str = "raw",
                 log_sigma_min: float = -9.5,
                 log_sigma_max: float = -4.0) -> None:
        super().__init__()
        if output not in ("softplus", "linear"):
            raise ValueError(f"output must be 'softplus' or 'linear', got {output!r}")
        if target_space not in ("raw", "log"):
            raise ValueError(f"target_space must be 'raw' or 'log', got {target_space!r}")
        layers: list[nn.Module] = []
        dim = n_features
        for h in hidden:
            layers += [nn.Linear(dim, h), nn.ReLU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            dim = h
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(dim, 1)
        self.softplus = nn.Softplus()
        self.output = output
        self.target_space = target_space
        self.log_sigma_min = log_sigma_min
        self.log_sigma_max = log_sigma_max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.head(self.body(x)).squeeze(-1)
        if self.output == "softplus":
            return self.softplus(z)
        return z

    def predict_sigma(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)
        if self.target_space == "log":
            return torch.exp(out.clamp(min=self.log_sigma_min, max=self.log_sigma_max))
        if self.output == "linear":
            return torch.clamp(out, min=0.0)
        return out

    def output_only_params(self):
        return self.head.parameters()

    def freeze_body(self) -> None:
        for p in self.body.parameters():
            p.requires_grad_(False)

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)
