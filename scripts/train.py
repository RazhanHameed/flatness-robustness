#!/usr/bin/env python
"""Train models for flatness experiments."""

import logging
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from flatness.data import get_dataloaders
from flatness.models import get_model
from flatness.training.trainer import Trainer
from flatness.utils.logging import setup_logging

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Train a model."""
    setup_logging()
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    torch.manual_seed(cfg.seed)

    train_loader, test_loader, num_classes = get_dataloaders(
        dataset=cfg.dataset.name,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        root=cfg.dataset.data_dir,
    )

    model = get_model(cfg.model.name, num_classes=num_classes)
    logger.info(
        f"Model: {cfg.model.name} with {sum(p.numel() for p in model.parameters()):,} parameters"
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=test_loader,
        epochs=cfg.training.epochs,
        lr=cfg.training.lr,
        momentum=cfg.training.momentum,
        weight_decay=cfg.training.weight_decay,
        scheduler=cfg.training.scheduler,
        device_ids=list(cfg.device_ids),
        adversarial=cfg.training.adversarial,
        adv_eps=cfg.attack.eps if cfg.training.adversarial else 8 / 255,
        adv_alpha=cfg.attack.alpha if cfg.training.adversarial else 2 / 255,
        adv_steps=cfg.attack.steps if cfg.training.adversarial else 10,
        checkpoint_dir=cfg.logging.checkpoint_dir,
        use_wandb=cfg.logging.use_wandb,
        model_name=cfg.model.name,
        dataset_name=cfg.dataset.name,
    )

    trainer.train()
    logger.info("Training complete!")


if __name__ == "__main__":
    main()
