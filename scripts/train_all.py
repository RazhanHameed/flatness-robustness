#!/usr/bin/env python
"""Train all models on all datasets."""

import logging
import subprocess
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODELS = ["resnet18", "wideresnet", "densenet", "vgg"]
DATASETS = ["cifar10", "cifar100"]


def main() -> None:
    """Train all model/dataset combinations."""
    scripts_dir = Path(__file__).parent

    for dataset in DATASETS:
        for model in MODELS:
            logger.info(f"Training {model} on {dataset}...")

            cmd = [
                "uv",
                "run",
                "python",
                str(scripts_dir / "train.py"),
                f"model={model}",
                f"dataset.name={dataset}",
            ]

            if dataset == "cifar100":
                cmd.append("model.num_classes=100")

            logger.info(f"Running: {' '.join(cmd)}")

            result = subprocess.run(cmd, cwd=scripts_dir.parent)

            if result.returncode != 0:
                logger.error(f"Training failed for {model} on {dataset}")
            else:
                logger.info(f"Completed training {model} on {dataset}")

    logger.info("All training complete!")


if __name__ == "__main__":
    main()
