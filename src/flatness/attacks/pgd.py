"""Projected Gradient Descent (PGD) adversarial attacks."""

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch import Tensor


def project_perturbation(
    delta: Tensor,
    eps: float,
    norm: Literal["l2", "linf"],
) -> Tensor:
    """Project perturbation onto epsilon ball."""
    if norm == "linf":
        delta = torch.clamp(delta, -eps, eps)
    elif norm == "l2":
        delta_norms = delta.flatten(1).norm(p=2, dim=1, keepdim=True)
        delta_norms = delta_norms.view(-1, 1, 1, 1)
        factor = eps / (delta_norms + 1e-12)
        factor = torch.min(factor, torch.ones_like(factor))
        delta = delta * factor
    return delta


def pgd_attack(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    eps: float,
    alpha: float,
    steps: int,
    norm: Literal["l2", "linf"] = "linf",
    random_start: bool = True,
) -> Tensor:
    """
    PGD adversarial attack.

    Args:
        model: Target model
        x: Clean inputs [B, C, H, W]
        y: True labels [B]
        eps: Maximum perturbation radius
        alpha: Step size
        steps: Number of iterations
        norm: "l2" or "linf"
        random_start: Whether to start from random perturbation

    Returns:
        Adversarial examples [B, C, H, W]
    """
    model.eval()
    x_adv = x.clone().detach()

    if random_start:
        if norm == "linf":
            delta = torch.empty_like(x).uniform_(-eps, eps)
        else:
            delta = torch.randn_like(x)
            delta = delta / delta.flatten(1).norm(p=2, dim=1, keepdim=True).view(-1, 1, 1, 1)
            delta = delta * eps * torch.rand(x.size(0), 1, 1, 1, device=x.device)
        x_adv = torch.clamp(x + delta, 0, 1)

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]

        with torch.no_grad():
            if norm == "linf":
                x_adv = x_adv + alpha * grad.sign()
            elif norm == "l2":
                grad_norm = grad.flatten(1).norm(p=2, dim=1, keepdim=True).view(-1, 1, 1, 1)
                grad_normalized = grad / (grad_norm + 1e-12)
                x_adv = x_adv + alpha * grad_normalized

            # Project back to epsilon ball
            delta = x_adv - x
            delta = project_perturbation(delta, eps, norm)
            x_adv = torch.clamp(x + delta, 0, 1)

    return x_adv.detach()


def pgd_attack_with_trajectory(
    model: nn.Module,
    x: Tensor,
    y: Tensor,
    eps: float,
    alpha: float,
    steps: int,
    norm: Literal["l2", "linf"] = "linf",
    random_start: bool = True,
) -> tuple[Tensor, list[Tensor], list[Tensor]]:
    """
    PGD attack returning the full trajectory.

    Args:
        model: Target model
        x: Clean inputs [B, C, H, W]
        y: True labels [B]
        eps: Maximum perturbation radius
        alpha: Step size
        steps: Number of iterations
        norm: "l2" or "linf"
        random_start: Whether to start from random perturbation

    Returns:
        x_adv: Final adversarial examples [B, C, H, W]
        trajectory: List of adversarial examples at each step
        losses: List of loss values at each step
    """
    model.eval()
    x_adv = x.clone().detach()
    trajectory = [x_adv.clone()]
    losses = []

    # Compute initial loss
    with torch.no_grad():
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y, reduction="none")
        losses.append(loss.cpu())

    if random_start:
        if norm == "linf":
            delta = torch.empty_like(x).uniform_(-eps, eps)
        else:
            delta = torch.randn_like(x)
            delta = delta / delta.flatten(1).norm(p=2, dim=1, keepdim=True).view(-1, 1, 1, 1)
            delta = delta * eps * torch.rand(x.size(0), 1, 1, 1, device=x.device)
        x_adv = torch.clamp(x + delta, 0, 1)
        trajectory.append(x_adv.clone())

        with torch.no_grad():
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y, reduction="none")
            losses.append(loss.cpu())

    for _ in range(steps):
        x_adv.requires_grad_(True)
        logits = model(x_adv)
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]

        with torch.no_grad():
            if norm == "linf":
                x_adv = x_adv + alpha * grad.sign()
            elif norm == "l2":
                grad_norm = grad.flatten(1).norm(p=2, dim=1, keepdim=True).view(-1, 1, 1, 1)
                grad_normalized = grad / (grad_norm + 1e-12)
                x_adv = x_adv + alpha * grad_normalized

            # Project back to epsilon ball
            delta = x_adv - x
            delta = project_perturbation(delta, eps, norm)
            x_adv = torch.clamp(x + delta, 0, 1)

            trajectory.append(x_adv.clone())

            # Compute loss at this step
            logits = model(x_adv)
            loss = F.cross_entropy(logits, y, reduction="none")
            losses.append(loss.cpu())

    return x_adv.detach(), trajectory, losses


def evaluate_robustness(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    eps: float,
    alpha: float,
    steps: int,
    norm: Literal["l2", "linf"] = "linf",
    device: torch.device = torch.device("cuda"),
) -> tuple[float, float]:
    """
    Evaluate model robustness under PGD attack.

    Args:
        model: Model to evaluate
        dataloader: Test data loader
        eps: Attack epsilon
        alpha: Attack step size
        steps: Attack steps
        norm: Attack norm
        device: Device

    Returns:
        clean_acc: Clean accuracy
        robust_acc: Robust accuracy under attack
    """
    model.eval()
    clean_correct = 0
    robust_correct = 0
    total = 0

    for x, y in dataloader:
        x, y = x.to(device), y.to(device)

        # Clean accuracy
        with torch.no_grad():
            clean_pred = model(x).argmax(dim=1)
            clean_correct += (clean_pred == y).sum().item()

        # Robust accuracy
        x_adv = pgd_attack(model, x, y, eps, alpha, steps, norm)
        with torch.no_grad():
            adv_pred = model(x_adv).argmax(dim=1)
            robust_correct += (adv_pred == y).sum().item()

        total += y.size(0)

    return clean_correct / total, robust_correct / total
