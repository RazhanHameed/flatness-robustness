#!/usr/bin/env python
"""Evaluate model robustness."""

import logging
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from flatness.attacks.pgd import evaluate_robustness
from flatness.data import get_dataloaders
from flatness.models import get_model
from flatness.sharpness.relative import relative_sharpness_batch
from flatness.utils.logging import setup_logging

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Evaluate a model's robustness."""
    setup_logging()
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    num_classes = 10 if cfg.dataset.name == "cifar10" else 100
    _, test_loader, _ = get_dataloaders(
        dataset_name=cfg.dataset.name,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        data_dir=cfg.dataset.data_dir,
    )

    model = get_model(cfg.model.name, num_classes=num_classes)

    checkpoint_path = (
        Path(cfg.logging.checkpoint_dir) / f"{cfg.model.name}_{cfg.dataset.name}_best.pt"
    )
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Loaded checkpoint from {checkpoint_path}")
    else:
        logger.warning(f"No checkpoint found at {checkpoint_path}")

    model = model.to(device)
    model.eval()

    logger.info("Computing relative sharpness...")
    _, mean_sharpness = relative_sharpness_batch(model, test_loader, device, max_samples=1000)
    logger.info(f"Mean relative sharpness: {mean_sharpness:.4f}")

    logger.info("Evaluating robustness...")
    clean_acc, robust_acc = evaluate_robustness(
        model=model,
        dataloader=test_loader,
        eps=cfg.attack.eps,
        alpha=cfg.attack.alpha,
        steps=cfg.attack.steps,
        norm=cfg.attack.norm,
        device=device,
    )

    logger.info(f"Clean accuracy: {clean_acc:.4f}")
    logger.info(f"Robust accuracy: {robust_acc:.4f}")


if __name__ == "__main__":
    main()
