#!/usr/bin/env python
"""Run flatness experiments to reproduce paper figures."""

import logging
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from flatness.data import get_dataloaders
from flatness.experiments.basin_analysis import run_basin_analysis
from flatness.experiments.scaling_experiment import run_scaling_experiment, verify_transfer_attack
from flatness.experiments.uncanny_valley import run_uncanny_valley_analysis
from flatness.models import get_model
from flatness.utils.logging import setup_logging

logger = logging.getLogger(__name__)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Run experiments based on config."""
    setup_logging()
    logger.info(f"Config:\n{OmegaConf.to_yaml(cfg)}")

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")

    num_classes = 10 if cfg.dataset.name == "cifar10" else 100
    _, test_loader, _ = get_dataloaders(
        dataset=cfg.dataset.name,
        batch_size=cfg.dataset.batch_size,
        num_workers=cfg.dataset.num_workers,
        root=cfg.dataset.data_dir,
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
        logger.warning(f"No checkpoint found at {checkpoint_path}, using untrained model")

    save_dir = Path(cfg.logging.figure_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if cfg.experiment.name == "basin_analysis":
        logger.info("Running Basin Width Analysis (Figure 2)...")
        run_basin_analysis(
            model=model,
            dataloader=test_loader,
            scaling_factors=list(cfg.experiment.scaling_factors),
            attack_steps=cfg.experiment.attack_steps,
            eps=cfg.experiment.eps,
            alpha=cfg.experiment.alpha,
            device=device,
            max_samples=cfg.experiment.max_samples,
            save_dir=save_dir,
        )
        logger.info("Basin analysis complete!")

    elif cfg.experiment.name == "uncanny_valley":
        logger.info("Running Uncanny Valley Analysis (Figure 3)...")
        run_uncanny_valley_analysis(
            model=model,
            dataloader=test_loader,
            attack_steps=cfg.experiment.attack_steps,
            eps=cfg.experiment.eps,
            alpha=cfg.experiment.alpha,
            device=device,
            max_samples=cfg.experiment.max_samples,
            save_dir=save_dir,
        )
        logger.info("Uncanny Valley analysis complete!")

    elif cfg.experiment.name == "scaling":
        logger.info("Running Scaling Experiment (Figure 13)...")
        run_scaling_experiment(
            model=model,
            dataloader=test_loader,
            scaling_factors=list(cfg.experiment.scaling_factors),
            attack_steps=cfg.experiment.attack_steps,
            eps=cfg.experiment.eps,
            alpha=cfg.experiment.alpha,
            device=device,
            save_dir=save_dir,
        )

        logger.info("Verifying transfer attacks...")
        transfer_rates = verify_transfer_attack(
            model=model,
            dataloader=test_loader,
            source_scaling=1.0,
            target_scalings=[1, 10, 50, 100],
            eps=cfg.experiment.eps,
            alpha=cfg.experiment.alpha,
            steps=cfg.experiment.attack_steps,
            device=device,
        )
        logger.info(f"Transfer attack success rates: {transfer_rates}")

    else:
        logger.error(f"Unknown experiment: {cfg.experiment.name}")
        return

    logger.info(f"Figures saved to {save_dir}")


if __name__ == "__main__":
    main()
