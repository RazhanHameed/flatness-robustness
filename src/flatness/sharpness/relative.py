"""Relative sharpness computation (Equation 4 from the paper)."""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from flatness.models.base import ScalableModel


def relative_sharpness(
    model: ScalableModel,
    x: Tensor,
    y: Tensor | None = None,
) -> Tensor:
    """
    Compute relative sharpness κ_Tr(w) per sample.

    From Equation 4:
        κ_Tr(w) = ||w||² × Σⱼ ŷⱼ(1 - ŷⱼ) × Σᵢ φᵢ²

    Where:
        - w is the final layer weight matrix
        - ŷⱼ are softmax probabilities
        - φᵢ are penultimate layer features

    Args:
        model: Model with get_features and fc layer
        x: Input batch [B, C, H, W]
        y: Labels [B] (unused, kept for API compatibility)

    Returns:
        Per-sample relative sharpness [B]
    """
    model.eval()
    with torch.no_grad():
        # Get penultimate layer features
        features = model.get_features(x)  # [B, D]

        # Get logits and probabilities
        logits = model.fc(features)  # [B, K]
        probs = F.softmax(logits, dim=-1)  # [B, K]

        # Weight norm: ||w||²
        w_norm_sq = model.fc.weight.norm() ** 2

        # Confidence term: Σⱼ ŷⱼ(1 - ŷⱼ)
        # This approaches 0 when model is confident (one prob → 1)
        confidence = (probs * (1 - probs)).sum(dim=-1)  # [B]

        # Feature scale: Σᵢ φᵢ²
        feature_scale = (features**2).sum(dim=-1)  # [B]

        # Relative sharpness
        sharpness = w_norm_sq * confidence * feature_scale

    return sharpness


def relative_sharpness_batch(
    model: ScalableModel,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    max_samples: int | None = None,
) -> tuple[Tensor, Tensor]:
    """
    Compute relative sharpness over a dataset.

    Args:
        model: Model to evaluate
        dataloader: Data loader
        device: Device to use
        max_samples: Maximum number of samples to process (None = all)

    Returns:
        all_sharpness: Sharpness values for each sample
        mean_sharpness: Mean sharpness over all samples
    """
    model.eval()
    all_sharpness = []
    total_samples = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            sharpness = relative_sharpness(model, x, y)
            all_sharpness.append(sharpness.cpu())

            total_samples += x.size(0)
            if max_samples is not None and total_samples >= max_samples:
                break

    all_sharpness = torch.cat(all_sharpness)
    if max_samples is not None:
        all_sharpness = all_sharpness[:max_samples]

    return all_sharpness, all_sharpness.mean()
