"""Compact multi-task PyTorch neural router network."""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn

ActivationChoice = Literal["relu", "gelu"]


def _make_activation(name: ActivationChoice) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


class MultiTaskRouterNet(nn.Module):
    """Candidate-conditioned MLP predicting quality logit, log latency, and private RAM."""

    def __init__(
        self,
        input_dim: int,
        proj_dim: int = 64,
        hidden1: int = 64,
        hidden2: int = 32,
        dropout: float = 0.1,
        activation: ActivationChoice = "gelu",
        use_layernorm: bool = True,
        use_fc2: bool = True,
        lat_offset: float = 0.0,
        lat_scale: float = 1.0,
        mem_offset: float = 0.0,
        mem_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.config = {
            "input_dim": int(input_dim),
            "proj_dim": int(proj_dim),
            "hidden1": int(hidden1),
            "hidden2": int(hidden2),
            "dropout": float(dropout),
            "activation": activation,
            "use_layernorm": bool(use_layernorm),
            "use_fc2": bool(use_fc2),
            "lat_offset": float(lat_offset),
            "lat_scale": float(lat_scale),
            "mem_offset": float(mem_offset),
            "mem_scale": float(mem_scale),
        }
        self.lat_offset = float(lat_offset)
        self.lat_scale = float(lat_scale)
        self.mem_offset = float(mem_offset)
        self.mem_scale = float(mem_scale)
        self.proj = nn.Linear(input_dim, proj_dim)
        self.ln_proj = nn.LayerNorm(proj_dim) if use_layernorm else None
        self.act1 = _make_activation(activation)
        self.drop1 = nn.Dropout(dropout)

        self.fc1 = nn.Linear(proj_dim, hidden1)
        self.act2 = _make_activation(activation)
        self.drop2 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(hidden1, hidden2) if use_fc2 else None
        self.act3 = _make_activation(activation) if use_fc2 else None
        self.drop3 = nn.Dropout(dropout) if use_fc2 else None

        last_dim = hidden2 if use_fc2 else hidden1
        self.head_quality = nn.Linear(last_dim, 1)
        self.head_latency = nn.Linear(last_dim, 1)
        self.head_memory = nn.Linear(last_dim, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.proj(x)
        if self.ln_proj is not None:
            h = self.ln_proj(h)
        h = self.drop1(self.act1(h))

        h = self.drop2(self.act2(self.fc1(h)))
        if self.fc2 is not None and self.act3 is not None and self.drop3 is not None:
            h = self.drop3(self.act3(self.fc2(h)))

        q_logit = self.head_quality(h).squeeze(-1)
        log_lat = self.head_latency(h).squeeze(-1) * self.lat_scale + self.lat_offset
        mem_mb = self.head_memory(h).squeeze(-1) * self.mem_scale + self.mem_offset
        return q_logit, log_lat, mem_mb

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": int(total), "trainable_parameters": int(trainable)}

    def export_numpy_weights(self) -> dict[str, np.ndarray]:
        """Extract weight tensors with regression affine scales folded into head weights."""
        raw = {
            name: tensor.detach().cpu().numpy().astype(np.float32)
            for name, tensor in self.state_dict().items()
        }
        raw["head_latency.weight"] = raw["head_latency.weight"] * np.float32(self.lat_scale)
        raw["head_latency.bias"] = raw["head_latency.bias"] * np.float32(self.lat_scale) + np.float32(self.lat_offset)
        raw["head_memory.weight"] = raw["head_memory.weight"] * np.float32(self.mem_scale)
        raw["head_memory.bias"] = raw["head_memory.bias"] * np.float32(self.mem_scale) + np.float32(self.mem_offset)
        return raw
