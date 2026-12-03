from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import torchvision.models as models
from torchmetrics.classification import MulticlassF1Score
from src.utils.metrics import PerfectMatchAccuracy


# The four features of a Set card, in the same order used by LABEL_MAPS
# in set_card_data_pipeline.py. Defined at module level so other modules
# (metrics, inference, tests) can import this single source of truth.
FEATURE_NAMES = ('color', 'shape', 'number', 'shading')

# Every feature has exactly 3 possible values (red/green/purple, etc.)
NUM_CLASSES = 3

# Default multi-task loss weights: up-weight lighting-sensitive & GAP-hard attributes
DEFAULT_TASK_WEIGHTS = {
    'color': 1.5,
    'shading': 1.5,
    'number': 1.5,
    'shape': 1.0,
}


class MultiHeadResNet(pl.LightningModule):
    """Multi-task CNN that classifies all four Set card features simultaneously.

    Uses a shared ResNet18 backbone (pre-trained on ImageNet) with dropout and four
    independent linear classification heads — one per card feature.

    Key training safeguards for lighting robustness:
    - Keeps frozen backbone ``BatchNorm2d`` layers in ``eval()`` mode during
      ``freeze_epochs`` so ImageNet running statistics are not corrupted while
      convolutional weights are frozen.
    - Uses differential learning rates (``backbone_lr = lr * backbone_lr_factor``,
      ``heads_lr = lr``) with a linear warmup + cosine annealing schedule so
      unfreezing the backbone does not shock pretrained weights.
    - Applies head dropout, label smoothing, and task-weighted cross-entropy
      (up-weighting lighting-sensitive ``color`` and ``shading`` heads).
    """

    def __init__(
        self,
        freeze_epochs: int = 5,
        lr: float = 3e-4,
        weight_decay: float = 1e-2,
        dropout: float = 0.2,
        label_smoothing: float = 0.05,
        backbone_lr_factor: float = 0.5,
        task_weights: Optional[dict[str, float]] = None,
    ):
        super().__init__()

        resolved_task_weights = dict(DEFAULT_TASK_WEIGHTS)
        if task_weights is not None:
            resolved_task_weights.update(task_weights)
        self.task_weights = resolved_task_weights

        # Save all hyperparameters (including resolved task_weights) to checkpoint
        self.save_hyperparameters({
            'freeze_epochs': freeze_epochs,
            'lr': lr,
            'weight_decay': weight_decay,
            'dropout': dropout,
            'label_smoothing': label_smoothing,
            'backbone_lr_factor': backbone_lr_factor,
            'task_weights': resolved_task_weights,
        })

        self.freeze_epochs = freeze_epochs

        # --- Backbone ---
        backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        backbone.fc = nn.Identity()
        self.backbone = backbone

        # --- Regularization & four classification heads ---
        self.dropout = nn.Dropout(p=dropout)
        self.heads = nn.ModuleDict({
            name: nn.Linear(512, NUM_CLASSES)
            for name in FEATURE_NAMES
        })

        # --- Validation metrics ---
        self.val_f1 = nn.ModuleDict({
            name: MulticlassF1Score(num_classes=NUM_CLASSES, average='macro')
            for name in FEATURE_NAMES
        })
        self.val_pma = PerfectMatchAccuracy()

        if self.freeze_epochs > 0:
            self._freeze_backbone()

    # ------------------------------------------------------------------
    # Freeze / unfreeze helpers
    # ------------------------------------------------------------------

    def _freeze_backbone(self):
        """Freezes all backbone parameters and switches backbone BatchNorm to eval mode."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def _unfreeze_backbone(self):
        """Unfreezes all backbone parameters and restores training mode."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        self.backbone.train()

    def on_train_epoch_start(self):
        """Enforces frozen BatchNorm eval() during warm-up and unfreezes at freeze_epochs."""
        if self.freeze_epochs > 0 and self.current_epoch < self.freeze_epochs:
            # Lightning calls model.train() at the start of every epoch; re-pin
            # the frozen backbone to eval() so BatchNorm running stats do not drift.
            self.backbone.eval()
        elif self.freeze_epochs > 0 and self.current_epoch == self.freeze_epochs:
            self._unfreeze_backbone()
            self.print(
                f'Epoch {self.current_epoch}: backbone unfrozen for end-to-end fine-tuning.'
            )

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Runs the shared backbone, dropout, and each classification head."""
        features = self.dropout(self.backbone(x))
        return {name: head(features) for name, head in self.heads.items()}

    # ------------------------------------------------------------------
    # Training and validation steps
    # ------------------------------------------------------------------

    def training_step(self, batch, batch_idx):
        """Computes task-weighted, label-smoothed cross-entropy loss across all four heads."""
        images, labels = batch
        logits = self(images)

        losses = {
            name: F.cross_entropy(
                logits[name],
                labels[name],
                label_smoothing=self.hparams.label_smoothing,
            )
            for name in FEATURE_NAMES
        }
        total_loss = sum(self.task_weights[name] * losses[name] for name in FEATURE_NAMES)

        self.log('train_loss', total_loss, on_step=True, on_epoch=True, prog_bar=True)
        for name, loss in losses.items():
            self.log(f'train_loss_{name}', loss, on_epoch=True)

        return total_loss

    def validation_step(self, batch, batch_idx):
        """Computes clean unweighted validation loss, per-feature F1, and PMA."""
        images, labels = batch
        logits = self(images)

        # Clean unweighted CE loss without label smoothing for comparable monitoring
        losses = {
            name: F.cross_entropy(logits[name], labels[name])
            for name in FEATURE_NAMES
        }
        total_loss = sum(losses.values())
        self.log('val_loss', total_loss, on_epoch=True, prog_bar=True)
        for name, loss in losses.items():
            self.log(f'val_loss_{name}', loss, on_epoch=True)

        preds = {name: logits[name].argmax(dim=1) for name in FEATURE_NAMES}

        for name in FEATURE_NAMES:
            self.val_f1[name].update(preds[name], labels[name])
            self.log(f'val_f1_{name}', self.val_f1[name], on_epoch=True)

        self.val_pma.update(preds, labels)
        self.log('val_pma', self.val_pma, on_epoch=True, prog_bar=True)

    # ------------------------------------------------------------------
    # Optimizer and scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        """Configures AdamW with differential backbone/head LRs and warmup + cosine decay."""
        optimizer = torch.optim.AdamW(
            [
                {
                    'params': self.backbone.parameters(),
                    'lr': self.hparams.lr * self.hparams.backbone_lr_factor,
                },
                {
                    'params': self.heads.parameters(),
                    'lr': self.hparams.lr,
                },
            ],
            weight_decay=self.hparams.weight_decay,
        )

        total_steps = max(2, int(self.trainer.estimated_stepping_batches))
        warmup_steps = max(1, int(0.1 * total_steps))
        cosine_steps = max(1, total_steps - warmup_steps)

        warmup = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cosine_steps, eta_min=1e-6
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps]
        )
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'step'},
        }
