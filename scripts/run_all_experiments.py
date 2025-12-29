#!/usr/bin/env python
"""Run all experiments on all trained models."""

import logging
import subprocess
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODELS = ["resnet18", "wideresnet", "densenet", "vgg"]
EXPERIMENTS = ["basin_analysis", "uncanny_valley", "scaling"]


def main() -> None:
    """Run all experiments."""
    scripts_dir = Path(__file__).parent

    for model in MODELS:
        for experiment in EXPERIMENTS:
            logger.info(f"Running {experiment} on {model}...")

            cmd = [
                "uv",
                "run",
                "python",
                str(scripts_dir / "run_experiments.py"),
                f"model={model}",
                f"experiment={experiment}",
            ]

            logger.info(f"Running: {' '.join(cmd)}")

            result = subprocess.run(cmd, cwd=scripts_dir.parent)

            if result.returncode != 0:
                logger.error(f"Experiment {experiment} failed for {model}")
            else:
                logger.info(f"Completed {experiment} on {model}")

    logger.info("All experiments complete!")


if __name__ == "__main__":
    main()
