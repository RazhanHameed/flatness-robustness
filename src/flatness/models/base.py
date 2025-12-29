"""Base class for models with penultimate layer scaling support."""

from abc import ABC, abstractmethod
from copy import deepcopy

import torch
import torch.nn as nn
from torch import Tensor


class ScalableModel(nn.Module, ABC):
    """
    Abstract base class for models that support penultimate layer scaling.

    All models must implement:
    - get_features(x): Extract penultimate layer features
    - forward_with_features(x): Return (logits, features) tuple
    - fc: The final linear layer (property)
    """

    @property
    @abstractmethod
    def fc(self) -> nn.Linear:
        """Return the final linear layer."""
        ...

    @abstractmethod
    def get_features(self, x: Tensor) -> Tensor:
        """
        Extract penultimate layer features.

        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            Features tensor [B, D] where D is feature dimension
        """
        ...

    @abstractmethod
    def forward_with_features(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """
        Forward pass returning both logits and features.

        Args:
            x: Input tensor [B, C, H, W]

        Returns:
            logits: Output logits [B, num_classes]
            features: Penultimate layer features [B, D]
        """
        ...

    def scale_penultimate(self, s: float) -> None:
        """
        Scale the final linear layer weights by factor s.

        This modifies the model in-place. For the scaling experiments,
        larger s produces a flatter loss landscape.

        Args:
            s: Scaling factor
        """
        with torch.no_grad():
            self.fc.weight.mul_(s)
            if self.fc.bias is not None:
                self.fc.bias.mul_(s)

    def get_scaled_copy(self, s: float) -> "ScalableModel":
        """
        Return a copy of the model with scaled penultimate layer.

        Args:
            s: Scaling factor

        Returns:
            New model with scaled weights
        """
        model_copy = deepcopy(self)
        model_copy.scale_penultimate(s)
        return model_copy

    def reset_scaling(self, original_weight: Tensor, original_bias: Tensor | None) -> None:
        """Reset the final layer to original weights."""
        with torch.no_grad():
            self.fc.weight.copy_(original_weight)
            if original_bias is not None and self.fc.bias is not None:
                self.fc.bias.copy_(original_bias)
