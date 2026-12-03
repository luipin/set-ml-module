"""Command-Line Interface (CLI) script to train the Multi-Task Set Card Classifier.

Performs training, logs metrics, evaluates the best checkpoint, and exports to TorchScript.
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path
import pandas as pd
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger

# Ensure project root is in the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.set_card_data_pipeline import SetCardDataModule, discover_images
from src.models.multi_head_resnet import MultiHeadResNet, FEATURE_NAMES
from src.models.export import export_model
from src.utils.augmentations import DEFAULT_IMG_SIZE


class DelayedEarlyStopping(EarlyStopping):
    """EarlyStopping that delays stopping checks until ``min_epoch`` has elapsed.

    Prevents premature halting during backbone freeze warm-up or immediately after
    backbone unfreezing before the fine-tuned network has had time to converge.
    """

    def __init__(self, min_epoch: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.min_epoch = min_epoch

    def on_validation_end(self, trainer, pl_module):
        if trainer.current_epoch < self.min_epoch:
            return
        super().on_validation_end(trainer, pl_module)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Train the Multi-Task Set Card Classifier model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Data paths & parameters
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to dataset directory. If omitted, auto-detects raw or augmented directories."
    )
    parser.add_argument(
        "--val-dir", type=str, default=None,
        help="Optional path to a held-out real-world multi-lighting validation directory."
    )
    parser.add_argument(
        "--bg-dir", type=str, default=None,
        help="Optional path to directory of real tabletop background images."
    )
    parser.add_argument(
        "--val-augment", action="store_true",
        help="Apply multi-lighting stress transforms to validation images when --val-dir is not set."
    )
    parser.add_argument(
        "--img-size", type=int, default=DEFAULT_IMG_SIZE,
        help="Target square resolution after aspect-preserving resize + pad."
    )
    parser.add_argument(
        "--no-white-balance", action="store_true",
        help="Disable deterministic CardWhiteBalance preprocessing."
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Number of images per batch."
    )
    parser.add_argument(
        "--num-workers", type=int, default=None,
        help="Number of CPU worker threads for data loading. If omitted, sets automatically."
    )
    parser.add_argument(
        "--dynamic-multiplier", type=int, default=None,
        help="Repeat train set N times per epoch. Auto-detected (300 for raw, 1 for augmented)."
    )

    # Model hyperparameters
    parser.add_argument(
        "--epochs", type=int, default=30,
        help="Maximum training epochs."
    )
    parser.add_argument(
        "--lr", type=float, default=5e-4,
        help="Peak learning rate for AdamW (classification heads; backbone uses lr * backbone_lr_factor)."
    )
    parser.add_argument(
        "--backbone-lr-factor", type=float, default=0.5,
        help="Multiplier applied to --lr for pretrained backbone parameters."
    )
    parser.add_argument(
        "--weight-decay", type=float, default=1e-2,
        help="L2 weight decay regularization."
    )
    parser.add_argument(
        "--dropout", type=float, default=0.2,
        help="Dropout probability before the 4 classification heads."
    )
    parser.add_argument(
        "--label-smoothing", type=float, default=0.05,
        help="Label smoothing factor for training cross-entropy loss."
    )
    parser.add_argument(
        "--freeze-epochs", type=int, default=2,
        help="Number of initial epochs to keep the ResNet backbone frozen."
    )

    # Runtime options
    parser.add_argument(
        "--patience", type=int, default=7,
        help="Early stopping patience (epochs with no val_loss improvement after min_epoch)."
    )
    parser.add_argument(
        "--log-dir", type=str, default="logs",
        help="Directory where CSV logs are saved."
    )
    parser.add_argument(
        "--checkpoints-dir", type=str, default="checkpoints",
        help="Directory where model checkpoints are saved."
    )

    return parser.parse_args()


def auto_detect_dataset(args):
    """Dynamically resolves directories and repeats count depending on files availability."""
    augmented_path = PROJECT_ROOT / "data/augmented"
    raw_path = PROJECT_ROOT / "data/raw"

    if args.data_dir:
        data_path = Path(args.data_dir).resolve()
        if not data_path.exists():
            raise FileNotFoundError(f"Data directory '{args.data_dir}' does not exist.")
        default_mult = 300 if "raw" in data_path.name.lower() else 1
        multiplier = args.dynamic_multiplier if args.dynamic_multiplier is not None else default_mult
        data_mode = "manual"
    elif raw_path.exists() and len(discover_images(str(raw_path))) == 81:
        # Prefer online augmentation from raw seeds so every epoch sees fresh lighting/shadows
        data_path = raw_path
        multiplier = args.dynamic_multiplier if args.dynamic_multiplier is not None else 300
        data_mode = "online-augmented (on-the-fly)"
    elif augmented_path.exists() and len(discover_images(str(augmented_path))) > 81:
        data_path = augmented_path
        multiplier = args.dynamic_multiplier if args.dynamic_multiplier is not None else 1
        data_mode = "offline-augmented"
    else:
        raise FileNotFoundError(
            "Could not auto-detect dataset. Ensure you have either:\n"
            "  1. Exactly 81 seed images in 'data/raw/' (naming format: red_diamond_1_solid.jpg)\n"
            "  2. Bootstrapped/augmented images in 'data/augmented/'\n"
            "  Or pass --data-dir explicitly."
        )

    return data_path, multiplier, data_mode


def main():
    args = parse_arguments()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

    # 1. Resolve dataset configurations
    try:
        data_dir, multiplier, data_mode = auto_detect_dataset(args)
    except FileNotFoundError as e:
        print(f"\nConfiguration Error: {e}", file=sys.stderr)
        sys.exit(1)

    num_workers = args.num_workers
    if num_workers is None:
        num_workers = 0 if sys.platform == "darwin" else min(8, os.cpu_count() or 4)

    use_white_balance = not args.no_white_balance

    print("==================================================")
    print("     SET CARD CLASSIFIER CLI TRAINING SUITE       ")
    print("==================================================")
    print(f"Data Mode:      {data_mode}")
    print(f"Data Folder:    {data_dir}")
    if args.val_dir:
        print(f"Val Folder:     {args.val_dir}")
    if args.bg_dir:
        print(f"BG Folder:      {args.bg_dir}")
    print(f"Image Size:     {args.img_size}x{args.img_size} (white_balance={use_white_balance})")
    print(f"Multiplier:     {multiplier}x per epoch")
    print(f"Batch Size:     {args.batch_size}")
    print(f"CPU Workers:    {num_workers} threads")

    if torch.backends.mps.is_available():
        accelerator = "mps"
        device_name = "Apple Silicon GPU (MPS)"
    elif torch.cuda.is_available():
        accelerator = "gpu"
        device_name = "Nvidia CUDA GPU"
    else:
        accelerator = "cpu"
        device_name = "Standard CPU (No hardware acceleration)"

    print(f"Hardware Dev:   {device_name}")
    print(f"Learning Rate:  {args.lr} (backbone={args.lr * args.backbone_lr_factor:.2e})")
    print(f"Freeze Epochs:  {args.freeze_epochs}")
    print("--------------------------------------------------")

    checkpoints_path = PROJECT_ROOT / args.checkpoints_dir
    checkpoints_path.mkdir(parents=True, exist_ok=True)

    # 2. Instantiate Data Pipeline
    logging.info("Initializing Data Module...")
    is_preaugmented = True if data_mode == "offline-augmented" else None
    dm = SetCardDataModule(
        data_dir=str(data_dir),
        batch_size=args.batch_size,
        num_workers=num_workers,
        dynamic_multiplier=multiplier,
        val_dir=args.val_dir,
        bg_dir=args.bg_dir,
        is_preaugmented=is_preaugmented,
        val_augment=args.val_augment,
        img_size=args.img_size,
        use_white_balance=use_white_balance,
    )

    # 3. Instantiate Multi-Task Model
    logging.info("Instantiating MultiHeadResNet Model...")
    model = MultiHeadResNet(
        freeze_epochs=args.freeze_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        label_smoothing=args.label_smoothing,
        backbone_lr_factor=args.backbone_lr_factor,
    )

    # 4. Configure Callbacks and Loggers
    # Monitor continuous val_loss (not quantized val_pma) and delay early stopping
    # until after freeze_epochs + 5 so the unfrozen backbone always fine-tunes.
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(checkpoints_path),
        filename="best-{epoch:02d}-{val_loss:.4f}-{val_pma:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )

    early_stop_callback = DelayedEarlyStopping(
        min_epoch=args.freeze_epochs + 5,
        monitor="val_loss",
        patience=args.patience,
        mode="min",
    )

    logger = CSVLogger(save_dir=args.log_dir, name="set_card_classifier")

    # 5. Instantiate Trainer and Start Training Loop
    logging.info("Starting Training Loop...")
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=accelerator,
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=logger,
        gradient_clip_val=1.0,
        enable_progress_bar=True,
    )

    start_time = time.time()
    trainer.fit(model, dm)
    end_time = time.time()

    elapsed_time = end_time - start_time
    logging.info("Training complete.")

    # 6. Retrieve best model checkpoint and export to TorchScript
    best_model_path = checkpoint_callback.best_model_path
    if not best_model_path:
        best_model_path = str(checkpoints_path / "last.ckpt")

    logging.info(f"Loading best checkpoint from '{best_model_path}' for export...")
    try:
        best_model = MultiHeadResNet.load_from_checkpoint(best_model_path)
    except Exception as e:
        logging.error(f"Failed to load best checkpoint: {e}. Falling back to last model state.")
        best_model = model

    export_path = checkpoints_path / "model.pt"
    logging.info(f"Tracing and exporting best model to TorchScript: '{export_path}'")
    try:
        export_model(best_model, output_path=str(export_path), img_size=args.img_size)
    except Exception as e:
        logging.error(f"Failed to export TorchScript model: {e}")

    # 7. Print Performance Summary
    metrics_csv = Path(logger.log_dir) / "metrics.csv"
    best_pma = 0.0
    final_train_loss = 0.0
    epochs_run = 0
    f1_scores = {}

    if metrics_csv.exists():
        try:
            df = pd.read_csv(metrics_csv)
            epochs_run = int(df["epoch"].max()) + 1

            if "val_pma" in df.columns:
                best_pma = df["val_pma"].max()

            if "train_loss_epoch" in df.columns:
                final_train_loss = df["train_loss_epoch"].dropna().iloc[-1]

            for feature in FEATURE_NAMES:
                col = f"val_f1_{feature}"
                if col in df.columns:
                    f1_scores[feature] = df[col].dropna().iloc[-1]
        except Exception as e:
            logging.warning(f"Could not parse training logs from metrics.csv: {e}")

    mins, secs = divmod(int(elapsed_time), 60)

    print("\n==================================================")
    print("              TRAINING RUN SUMMARY                ")
    print("==================================================")
    print(f"Total Epochs Run:   {epochs_run}")
    print(f"Execution Duration: {mins:02d}m {secs:02d}s")
    if epochs_run > 0:
        print(f"Average Epoch Time: {elapsed_time / epochs_run:.2f}s")
    print(f"Final Train Loss:   {final_train_loss:.4f}")
    print(f"Best Val PMA:       {best_pma:.2%} (Perfect Match Accuracy)")
    print("--------------------------------------------------")
    print("Final Feature-level F1 Validation Scores:")
    for feature in FEATURE_NAMES:
        score = f1_scores.get(feature, 0.0)
        print(f"  * {feature.capitalize():<8}: {score:.2%}")
    print("--------------------------------------------------")
    print(f"Saved Checkpoint:   {best_model_path}")
    print(f"Exported Model:     {export_path.resolve()}")
    print("==================================================")


if __name__ == "__main__":
    main()
