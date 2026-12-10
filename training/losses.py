"""Masked multi-task loss function handling missing telemetry cleanly."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MultiTaskLossWeights:
    quality: float = 1.0
    latency: float = 0.5
    memory: float = 0.5
    latency_offset: float = 0.0
    latency_scale: float = 1.0
    memory_offset_mb: float = 0.0
    memory_scale_mb: float = 500.0
    huber_beta_latency: float = 0.5
    huber_beta_memory_scaled: float = 0.5


class MaskedMultiTaskLoss(nn.Module):
    """Combines BCE-with-logits (quality) and masked Huber losses (log latency & memory)."""

    def __init__(self, weights: MultiTaskLossWeights | None = None) -> None:
        super().__init__()
        self.weights = weights or MultiTaskLossWeights()

    def forward(
        self,
        q_logit: torch.Tensor,
        pred_log_lat: torch.Tensor,
        pred_mem_mb: torch.Tensor,
        y_quality: torch.Tensor,
        quality_mask: torch.Tensor,
        y_log_lat: torch.Tensor,
        latency_mask: torch.Tensor,
        y_mem_mb: torch.Tensor,
        memory_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = q_logit.device
        zero = torch.tensor(0.0, device=device, dtype=torch.float32)

        # Quality head
        if torch.any(quality_mask):
            q_target = y_quality[quality_mask]
            q_pred = q_logit[quality_mask]
            l_quality = F.binary_cross_entropy_with_logits(q_pred, q_target)
        else:
            l_quality = zero

        # Log-latency head (normalized by training-only mean/std when configured)
        if torch.any(latency_mask):
            l_scale = max(1e-4, float(self.weights.latency_scale))
            l_off = float(self.weights.latency_offset)
            lat_target = (y_log_lat[latency_mask] - l_off) / l_scale
            lat_pred = (pred_log_lat[latency_mask] - l_off) / l_scale
            l_latency = F.smooth_l1_loss(
                lat_pred,
                lat_target,
                beta=self.weights.huber_beta_latency,
            )
        else:
            l_latency = zero

        # Process-tree private memory head (normalized by training-only mean/std)
        if torch.any(memory_mask):
            m_scale = max(1.0, float(self.weights.memory_scale_mb))
            m_off = float(self.weights.memory_offset_mb)
            mem_target_scaled = (y_mem_mb[memory_mask] - m_off) / m_scale
            mem_pred_scaled = (pred_mem_mb[memory_mask] - m_off) / m_scale
            l_memory = F.smooth_l1_loss(
                mem_pred_scaled,
                mem_target_scaled,
                beta=self.weights.huber_beta_memory_scaled,
            )
        else:
            l_memory = zero

        total = (
            self.weights.quality * l_quality
            + self.weights.latency * l_latency
            + self.weights.memory * l_memory
        )
        breakdown = {
            "loss_total": float(total.detach().cpu().item()),
            "loss_quality": float(l_quality.detach().cpu().item()),
            "loss_latency": float(l_latency.detach().cpu().item()),
            "loss_memory": float(l_memory.detach().cpu().item()),
        }
        return total, breakdown
