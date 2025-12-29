"""Configuration dataclasses."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class ModelConfig:
    """Model configuration."""

    name: Literal["resnet18", "wideresnet28_4", "densenet121", "vgg11bn"] = "resnet18"
    num_classes: int = 10


@dataclass
class TrainingConfig:
    """Training configuration."""

    epochs: int = 100
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    scheduler: Literal["cosine", "step", "none"] = "cosine"
    step_size: int = 30
    gamma: float = 0.1
    num_workers: int = 4
    adversarial: bool = False
    adv_eps: float = 8 / 255
    adv_alpha: float = 2 / 255
    adv_steps: int = 10


@dataclass
class AttackConfig:
    """Attack configuration."""

    eps: float = 8 / 255
    alpha: float = 2 / 255
    steps: int = 10
    norm: Literal["l2", "linf"] = "linf"
    random_start: bool = True


@dataclass
class ExperimentConfig:
    """Full experiment configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)

    dataset: Literal["cifar10", "cifar100"] = "cifar10"
    data_root: str = "./data"
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./outputs/checkpoints"
    seed: int = 42
    device_ids: list[int] = field(default_factory=lambda: [0, 1])
    use_wandb: bool = True
    wandb_project: str = "flatness-robustness"
