"""Neural network architectures with penultimate layer scaling support."""

from flatness.models.base import ScalableModel
from flatness.models.densenet import DenseNet121
from flatness.models.resnet import ResNet18
from flatness.models.vgg import VGG11BN
from flatness.models.wideresnet import WideResNet284

__all__ = [
    "ScalableModel",
    "ResNet18",
    "WideResNet284",
    "DenseNet121",
    "VGG11BN",
]


def get_model(name: str, num_classes: int = 10) -> ScalableModel:
    """Factory function to create models by name."""
    models = {
        "resnet18": ResNet18,
        "wideresnet28_4": WideResNet284,
        "densenet121": DenseNet121,
        "vgg11bn": VGG11BN,
    }
    if name.lower() not in models:
        raise ValueError(f"Unknown model: {name}. Available: {list(models.keys())}")
    return models[name.lower()](num_classes=num_classes)
