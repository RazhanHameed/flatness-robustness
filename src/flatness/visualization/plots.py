"""Visualization utilities for reproducing paper figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.figure import Figure
from torch import Tensor

# Set style
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("colorblind")


def plot_loss_increase_histogram(
    loss_increases: dict[float, Tensor | np.ndarray],
    save_path: str | Path | None = None,
    title: str = "Loss Increase Distribution",
) -> Figure:
    """
    Plot histogram of loss increases for different scaling factors.

    Reproduces Figure 2a from the paper.

    Args:
        loss_increases: Dict mapping scaling factor to loss increase values
        save_path: Path to save figure
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = plt.cm.viridis(np.linspace(0, 1, len(loss_increases)))

    for (scale, losses), color in zip(loss_increases.items(), colors):
        if isinstance(losses, Tensor):
            losses = losses.numpy()
        ax.hist(losses, bins=50, alpha=0.6, label=f"s = {scale}", color=color, density=True)

    ax.set_xlabel("Loss Increase", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_normalized_loss_trajectory(
    loss_trajectories: dict[float, list[Tensor | np.ndarray]],
    sample_idx: int = 0,
    save_path: str | Path | None = None,
    title: str = "Normalized Loss Along Attack Trajectory",
) -> Figure:
    """
    Plot normalized loss trajectory for different scaling factors.

    Reproduces Figure 2b from the paper.

    Args:
        loss_trajectories: Dict mapping scaling factor to list of loss values per step
        sample_idx: Index of sample to plot
        save_path: Path to save figure
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for scale, losses in loss_trajectories.items():
        # Extract loss for specific sample and normalize
        sample_losses = np.array(
            [
                loss[sample_idx].item() if isinstance(loss, Tensor) else loss[sample_idx]
                for loss in losses
            ]
        )
        normalized = (sample_losses - sample_losses.min()) / (
            sample_losses.max() - sample_losses.min() + 1e-8
        )
        ax.plot(range(len(losses)), normalized, label=f"s = {scale}", linewidth=2)

    ax.set_xlabel("Attack Iteration", fontsize=12)
    ax.set_ylabel("Normalized Loss", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_basin_width_samples(
    loss_trajectories: list[np.ndarray | Tensor],
    save_path: str | Path | None = None,
    title: str = "Per-Sample Basin Widths",
    num_samples: int = 10,
) -> Figure:
    """
    Plot loss trajectories for multiple samples showing different basin widths.

    Reproduces Figure 2c from the paper.

    Args:
        loss_trajectories: List of loss values per step per sample [num_steps, num_samples]
        save_path: Path to save figure
        title: Plot title
        num_samples: Number of samples to plot

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    if isinstance(loss_trajectories[0], Tensor):
        loss_trajectories = [loss.numpy() for loss in loss_trajectories]

    loss_array = np.stack(loss_trajectories, axis=0)  # [num_steps, num_samples]

    # Select diverse samples based on basin width
    final_losses = loss_array[-1]
    indices = np.argsort(final_losses)
    selected = indices[:: len(indices) // num_samples][:num_samples]

    for idx in selected:
        ax.plot(range(loss_array.shape[0]), loss_array[:, idx], alpha=0.7)

    ax.set_xlabel("Attack Iteration", fontsize=12)
    ax.set_ylabel("Loss", fontsize=12)
    ax.set_title(title, fontsize=14)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_sharpness_vs_basin_width(
    sharpness: Tensor | np.ndarray,
    basin_widths: Tensor | np.ndarray,
    save_path: str | Path | None = None,
    title: str = "Relative Sharpness vs Basin Width",
) -> Figure:
    """
    Plot correlation between sharpness at clean input and basin width.

    Reproduces Figure 2d from the paper.

    Args:
        sharpness: Sharpness values per sample
        basin_widths: Basin width per sample
        save_path: Path to save figure
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    if isinstance(sharpness, Tensor):
        sharpness = sharpness.numpy()
    if isinstance(basin_widths, Tensor):
        basin_widths = basin_widths.numpy()

    ax.scatter(sharpness, basin_widths, alpha=0.5, s=10)

    ax.set_xlabel("Relative Sharpness @ Clean", fontsize=12)
    ax.set_ylabel("Basin Width", fontsize=12)
    ax.set_title(title, fontsize=14)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_basin_analysis(
    loss_increases: dict[float, Tensor | np.ndarray],
    loss_trajectories: dict[float, list[Tensor | np.ndarray]],
    all_trajectories: list[np.ndarray | Tensor],
    sharpness: Tensor | np.ndarray,
    basin_widths: Tensor | np.ndarray,
    save_path: str | Path | None = None,
) -> Figure:
    """
    Create Figure 2 from the paper with 4 subplots.

    Args:
        loss_increases: Dict of loss increases per scaling factor
        loss_trajectories: Dict of loss trajectories per scaling factor
        all_trajectories: All per-sample trajectories
        sharpness: Sharpness values
        basin_widths: Basin widths
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    # (a) Loss increase histogram
    ax = axes[0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(loss_increases)))
    for (scale, losses), color in zip(loss_increases.items(), colors):
        if isinstance(losses, Tensor):
            losses = losses.numpy()
        ax.hist(losses, bins=30, alpha=0.6, label=f"s = {scale}", color=color, density=True)
    ax.set_xlabel("Loss Increase")
    ax.set_ylabel("Frequency")
    ax.set_title("(a)")
    ax.legend(fontsize=8)

    # (b) Normalized loss trajectory
    ax = axes[1]
    for scale, losses in loss_trajectories.items():
        sample_losses = np.array(
            [loss[0].item() if isinstance(loss, Tensor) else loss[0] for loss in losses]
        )
        normalized = (sample_losses - sample_losses.min()) / (
            sample_losses.max() - sample_losses.min() + 1e-8
        )
        ax.plot(range(len(losses)), normalized, label=f"s = {scale}", linewidth=2)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Normalized Loss")
    ax.set_title("(b)")
    ax.legend(fontsize=8)

    # (c) Per-sample basins
    ax = axes[2]
    if isinstance(all_trajectories[0], Tensor):
        all_trajectories = [traj.numpy() for traj in all_trajectories]
    loss_array = np.stack(all_trajectories, axis=0)
    for i in range(min(10, loss_array.shape[1])):
        ax.plot(range(loss_array.shape[0]), loss_array[:, i], alpha=0.5)
    ax.set_xlabel("Iterations")
    ax.set_ylabel("Loss")
    ax.set_title("(c)")

    # (d) Sharpness vs basin width
    ax = axes[3]
    if isinstance(sharpness, Tensor):
        sharpness = sharpness.numpy()
    if isinstance(basin_widths, Tensor):
        basin_widths = basin_widths.numpy()
    ax.scatter(sharpness, basin_widths, alpha=0.5, s=10)
    ax.set_xlabel("Relative Sharpness @ 0")
    ax.set_ylabel("Basin Width")
    ax.set_title("(d)")

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_uncanny_valley(
    sharpness_trajectory: list[float] | np.ndarray | Tensor,
    loss_trajectory: list[float] | np.ndarray | Tensor,
    save_path: str | Path | None = None,
    title: str = "Uncanny Valley",
) -> Figure:
    """
    Plot sharpness and loss along attack trajectory.

    Reproduces Figure 3 from the paper showing that adversarial examples
    settle in flat, high-confidence regions.

    Args:
        sharpness_trajectory: Sharpness at each attack step
        loss_trajectory: Loss at each attack step
        save_path: Path to save figure
        title: Plot title

    Returns:
        Matplotlib figure
    """
    fig, ax1 = plt.subplots(figsize=(8, 6))

    if isinstance(sharpness_trajectory, Tensor):
        sharpness_trajectory = sharpness_trajectory.numpy()
    if isinstance(loss_trajectory, Tensor):
        loss_trajectory = loss_trajectory.numpy()

    steps = range(1, len(sharpness_trajectory) + 1)

    # Normalize sharpness to [0, 1] for plotting
    sharpness_norm = (sharpness_trajectory - sharpness_trajectory.min()) / (
        sharpness_trajectory.max() - sharpness_trajectory.min() + 1e-8
    )

    color1 = "tab:blue"
    ax1.set_xlabel("Attack Iteration", fontsize=12)
    ax1.set_ylabel("Relative Sharpness", color=color1, fontsize=12)
    ax1.plot(steps, sharpness_norm, color=color1, linewidth=2, marker="o", markersize=4)
    ax1.tick_params(axis="y", labelcolor=color1)

    ax2 = ax1.twinx()
    color2 = "tab:red"
    ax2.set_ylabel("Loss", color=color2, fontsize=12)
    ax2.plot(steps, loss_trajectory, color=color2, linewidth=2, marker="s", markersize=4)
    ax2.tick_params(axis="y", labelcolor=color2)

    ax1.set_title(title, fontsize=14)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig


def plot_scaling_robustness(
    scaling_factors: list[float],
    robust_accuracies: list[float],
    clean_accuracies: list[float],
    sharpness_values: list[float],
    save_path: str | Path | None = None,
) -> Figure:
    """
    Plot robust accuracy vs scaling factor.

    Reproduces Figure 13 from the paper showing gradient masking at high scaling.

    Args:
        scaling_factors: List of scaling factors
        robust_accuracies: Robust accuracy at each scaling
        clean_accuracies: Clean accuracy at each scaling
        sharpness_values: Sharpness at each scaling
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # (a) Sharpness vs scaling
    ax = axes[0]
    ax.plot(scaling_factors, sharpness_values, marker="o", linewidth=2)
    ax.set_xlabel("Scaling s")
    ax.set_ylabel("Relative Sharpness")
    ax.set_title("(a)")

    # (b) Accuracy vs scaling
    ax = axes[1]
    ax.plot(scaling_factors, robust_accuracies, marker="o", linewidth=2, label="Adv")
    ax.plot(scaling_factors, clean_accuracies, "--", linewidth=2, label="Clean")
    ax.set_xlabel("Scaling s")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("(b)")
    ax.legend()

    # (c) Sharpness vs accuracy
    ax = axes[2]
    ax.plot(sharpness_values, robust_accuracies, marker="o", linewidth=2, label="Adv")
    ax.plot(sharpness_values, clean_accuracies, "--", linewidth=2, label="Clean")
    ax.set_xlabel("Relative Sharpness")
    ax.set_ylabel("Test Accuracy")
    ax.set_title("(c)")
    ax.legend()
    ax.invert_xaxis()

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
