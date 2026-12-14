"""Focal loss for imbalanced classification.

Focal loss down-weights easy examples (high confidence predictions) and focuses
training on hard examples (low confidence). This is useful for imbalanced datasets
where the minority class is hard to learn.

FL(p_t) = -(1 - p_t)^gamma * log(p_t)

where gamma is the focusing parameter (typically 2). Higher gamma means more
focus on hard examples.

Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FocalLoss(nn.Module):
    """Multiclass focal loss with optional class weights.

    Args:
        gamma: Focusing parameter. Higher values focus more on hard examples.
            Typical values: 0 (standard CE), 0.5, 1, 2, 5. Default: 2.
        weight: Optional class weights (one per class). If None, uses uniform weights.
        reduction: Reduction method ('mean', 'sum', 'none'). Default: 'mean'.
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: list[float] | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        self.gamma = gamma
        self.reduction = reduction
        if weight is not None:
            self.register_buffer("weight", torch.as_tensor(weight, dtype=torch.float32))
        else:
            self.weight = None

    def forward(self, logits: Tensor, target: Tensor) -> Tensor:
        """Compute focal loss.

        Args:
            logits: (B, C) class logits.
            target: (B,) class indices in 0..C-1.

        Returns:
            Scalar loss (or per-sample loss if reduction='none').
        """
        if logits.ndim != 2:
            raise ValueError(f"expected logits of shape (B, C), got {tuple(logits.shape)}")

        # Compute cross-entropy loss
        ce_loss = torch.nn.functional.cross_entropy(
            logits, target, weight=self.weight, reduction="none"
        )

        # Get probabilities for the true class
        p = torch.exp(-ce_loss)  # p_t = probability of true class
        focal_term = (1.0 - p) ** self.gamma  # (1 - p_t)^gamma

        # Focal loss
        loss = focal_term * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:  # 'none'
            return loss


def focal_loss(gamma: float = 2.0, weight: list[float] | None = None) -> FocalLoss:
    """Factory for Hydra config instantiation.

    Args:
        gamma: Focusing parameter (default: 2.0).
        weight: Optional class weights.

    Returns:
        FocalLoss instance.
    """
    return FocalLoss(gamma=gamma, weight=weight)


__all__ = ["FocalLoss", "focal_loss"]
