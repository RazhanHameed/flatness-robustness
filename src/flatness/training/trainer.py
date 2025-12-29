"""Training utilities with full GPU optimizations for A100."""

import logging
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812
from torch.cuda.amp import GradScaler, autocast
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from flatness.attacks.pgd import pgd_attack
from flatness.models.base import ScalableModel

logger = logging.getLogger(__name__)


def setup_torch_optimizations() -> None:
    """Enable all PyTorch optimizations for A100 GPUs."""
    # cuDNN optimizations
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False

    # TensorFloat-32 for A100 (significant speedup for matmul)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Set float32 matmul precision to high for better Tensor Core usage
    torch.set_float32_matmul_precision("high")


class Trainer:
    """Trainer with full GPU optimizations: AMP, torch.compile, TF32, channels-last."""

    def __init__(
        self,
        model: ScalableModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        lr: float = 0.1,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        scheduler: str = "cosine",
        step_size: int = 30,
        gamma: float = 0.1,
        device_ids: list[int] | None = None,
        adversarial: bool = False,
        adv_eps: float = 8 / 255,
        adv_alpha: float = 2 / 255,
        adv_steps: int = 10,
        checkpoint_dir: str | Path = "./outputs/checkpoints",
        use_wandb: bool = True,
        use_amp: bool = True,
        use_compile: bool = True,
        model_name: str = "model",
        dataset_name: str = "cifar10",
    ) -> None:
        self.epochs = epochs
        self.adversarial = adversarial
        self.adv_eps = adv_eps
        self.adv_alpha = adv_alpha
        self.adv_steps = adv_steps
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.use_amp = use_amp and torch.cuda.is_available()
        self.use_compile = use_compile and torch.cuda.is_available()
        self.model_name = model_name
        self.dataset_name = dataset_name

        # Enable all torch optimizations
        setup_torch_optimizations()

        if device_ids is None:
            device_ids = [0]
        self.device = torch.device(f"cuda:{device_ids[0]}" if torch.cuda.is_available() else "cpu")
        self.device_ids = device_ids

        # Convert model to channels-last memory format for better Tensor Core usage
        self.model: nn.Module = model.to(self.device).to(memory_format=torch.channels_last)

        # Compile model with torch.compile for faster execution
        if self.use_compile:
            logger.info("Compiling model with torch.compile (mode=max-autotune)...")
            self.model = torch.compile(self.model, mode="max-autotune")

        if len(device_ids) > 1 and torch.cuda.is_available():
            logger.info(f"Using DataParallel on GPUs: {device_ids}")
            self.model = nn.DataParallel(self.model, device_ids=device_ids)  # type: ignore[arg-type]
        self.is_parallel = isinstance(
            self.model,
            nn.DataParallel | torch._dynamo.eval_frame.OptimizedModule,
        )

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.optimizer = SGD(
            self.model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
            fused=True if torch.cuda.is_available() else False,  # Fused optimizer for CUDA
        )

        if scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs)
        elif scheduler == "step":
            self.scheduler = StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        else:
            self.scheduler = None

        self.scaler = GradScaler() if self.use_amp else None

        self.current_epoch = 0
        self.best_acc = 0.0

        logger.info("Training optimizations enabled:")
        logger.info(f"  - Mixed precision (AMP): {self.use_amp}")
        logger.info(f"  - torch.compile: {self.use_compile}")
        logger.info(f"  - TensorFloat-32: {torch.backends.cuda.matmul.allow_tf32}")
        logger.info(f"  - cuDNN benchmark: {torch.backends.cudnn.benchmark}")
        logger.info("  - Channels-last memory format: True")
        logger.info(f"  - Fused optimizer: {torch.cuda.is_available()}")

    def get_base_model(self) -> ScalableModel:
        """Get the underlying model (unwrap DataParallel/compiled if needed)."""
        model = self.model
        if isinstance(model, nn.DataParallel):
            model = model.module
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        return model  # type: ignore

    def train_epoch(self) -> dict[str, float]:
        """Train for one epoch with full optimizations."""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        for x, y in pbar:
            # Convert to channels-last and move to device
            x = x.to(self.device, memory_format=torch.channels_last, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            if self.adversarial:
                self.model.eval()
                x_adv = pgd_attack(
                    self.model,  # type: ignore[arg-type]
                    x,
                    y,
                    eps=self.adv_eps,
                    alpha=self.adv_alpha,
                    steps=self.adv_steps,
                    norm="linf",
                )
                self.model.train()
                x = x_adv

            self.optimizer.zero_grad(set_to_none=True)

            if self.use_amp:
                with autocast():
                    logits = self.model(x)
                    loss = F.cross_entropy(logits, y)
                self.scaler.scale(loss).backward()  # type: ignore
                self.scaler.step(self.optimizer)  # type: ignore
                self.scaler.update()  # type: ignore
            else:
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)
                loss.backward()
                self.optimizer.step()

            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "acc": f"{correct / total:.4f}"})

        return {
            "train_loss": total_loss / total,
            "train_acc": correct / total,
        }

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Validate on the validation set."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in self.val_loader:
            x = x.to(self.device, memory_format=torch.channels_last, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            if self.use_amp:
                with autocast():
                    logits = self.model(x)
                    loss = F.cross_entropy(logits, y)
            else:
                logits = self.model(x)
                loss = F.cross_entropy(logits, y)

            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)

        return {
            "val_loss": total_loss / total,
            "val_acc": correct / total,
        }

    def train(self) -> ScalableModel:
        """Full training loop."""
        logger.info(f"Starting training for {self.epochs} epochs")
        logger.info(f"Model: {self.model_name}, Dataset: {self.dataset_name}")
        logger.info(f"Adversarial training: {self.adversarial}")

        for epoch in range(self.epochs):
            self.current_epoch = epoch

            train_metrics = self.train_epoch()
            val_metrics = self.validate()

            if self.scheduler is not None:
                self.scheduler.step()

            metrics = {**train_metrics, **val_metrics, "lr": self.optimizer.param_groups[0]["lr"]}
            logger.info(
                f"Epoch {epoch + 1}/{self.epochs} - "
                f"Train Loss: {train_metrics['train_loss']:.4f}, "
                f"Train Acc: {train_metrics['train_acc']:.4f}, "
                f"Val Acc: {val_metrics['val_acc']:.4f}"
            )

            if self.use_wandb:
                wandb.log(metrics, step=epoch)

            if val_metrics["val_acc"] > self.best_acc:
                self.best_acc = val_metrics["val_acc"]
                self.save_checkpoint("best")

        self.save_checkpoint("final")
        logger.info(f"Training complete. Best accuracy: {self.best_acc:.4f}")

        return self.get_base_model()

    def _checkpoint_filename(self, suffix: str) -> str:
        """Generate checkpoint filename from model and dataset names."""
        return f"{self.model_name}_{self.dataset_name}_{suffix}.pt"

    def save_checkpoint(self, suffix: str) -> None:
        """Save model checkpoint with proper naming."""
        checkpoint = {
            "epoch": self.current_epoch,
            "model_state_dict": self.get_base_model().state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "best_acc": self.best_acc,
            "model_name": self.model_name,
            "dataset_name": self.dataset_name,
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        if self.scaler is not None:
            checkpoint["scaler_state_dict"] = self.scaler.state_dict()

        filename = self._checkpoint_filename(suffix)
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path: str | Path) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.get_base_model().load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.best_acc = checkpoint["best_acc"]
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if self.scaler is not None and "scaler_state_dict" in checkpoint:
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        logger.info(f"Loaded checkpoint from {path}")
