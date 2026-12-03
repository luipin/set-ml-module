import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

from src.utils.augmentations import (
    DEFAULT_IMG_SIZE,
    get_train_transforms,
    get_val_transforms,
    get_val_stress_transforms,
)

# Label mappings (Feature -> Value -> Integer)
LABEL_MAPS = {
    'color': {'red': 0, 'green': 1, 'purple': 2},
    'shape': {'diamond': 0, 'squiggle': 1, 'oval': 2},
    'number': {'1': 0, '2': 1, '3': 2},
    'shading': {'solid': 0, 'striped': 1, 'open': 2}
}

# Filename aliases: some seed images use alternative spellings that map to a
# canonical label. e.g. 'empty' and 'open' refer to the same Set card shading.
_LABEL_ALIASES = {
    'shading': {'empty': 'open'},
}

_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def discover_images(directory: str) -> list[str]:
    """Case-insensitively discovers image files (.jpg, .jpeg, .png) in deterministic sorted order."""
    dir_path = Path(directory)
    if not dir_path.is_dir():
        return []
    paths = [
        str(p)
        for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    return sorted(paths)


def extract_card_key(image_path: str) -> str:
    """Extracts the canonical card identity ``{color}_{shape}_{number}_{shading}`` from a filename.

    Used to group offline-augmented copies of the same base card so they never split
    across train and validation sets (preventing data leakage).
    """
    filename = os.path.basename(image_path)
    parts = filename.split('_')
    if len(parts) < 4:
        return os.path.splitext(filename)[0].lower()
    color_str = parts[0].lower()
    shape_str = parts[1].lower()
    number_str = parts[2].lower()
    shading_str = parts[3].split('.')[0].lower()
    shading_str = _LABEL_ALIASES['shading'].get(shading_str, shading_str)
    return f"{color_str}_{shape_str}_{number_str}_{shading_str}"


def _grouped_stratified_split(
    all_images: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[str], list[str]]:
    """Splits images into train/val grouped by canonical card identity, stratified when feasible."""
    groups: dict[str, list[str]] = defaultdict(list)
    for path in all_images:
        groups[extract_card_key(path)].append(path)

    card_keys = sorted(groups.keys())
    if len(card_keys) < 2:
        raise ValueError(
            f"Need at least 2 distinct cards to split train/val, found {len(card_keys)}."
        )

    # Attempt stratification on (color, shading) when every stratum has >= 2 cards
    # and the validation split is large enough to hold at least 1 sample per stratum.
    strat_labels = []
    for k in card_keys:
        parts = k.split('_')
        strat_labels.append(f"{parts[0]}_{parts[3]}" if len(parts) >= 4 else "other")

    n_val = max(1, int(round(len(card_keys) * test_size)))
    label_counts = defaultdict(int)
    for lbl in strat_labels:
        label_counts[lbl] += 1
    can_stratify = (
        min(label_counts.values()) >= 2
        and n_val >= len(label_counts)
        and (len(card_keys) - n_val) >= len(label_counts)
    )

    train_keys, val_keys = train_test_split(
        card_keys,
        test_size=test_size,
        random_state=random_state,
        stratify=strat_labels if can_stratify else None,
    )

    train_paths = [p for k in sorted(train_keys) for p in groups[k]]
    val_paths = [p for k in sorted(val_keys) for p in groups[k]]
    return train_paths, val_paths


def worker_init_fn(worker_id: int) -> None:
    """Seeds NumPy, Python stdlib random, and PyTorch uniquely per DataLoader worker."""
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


class SetCardDataset(Dataset):
    """
    Custom PyTorch Dataset for Set Cards.

    Parses labels from filenames: {color}_{shape}_{number}_{shading}[_optional_suffix].jpg
    """
    def __init__(self, image_paths, transform=None):
        """
        Initializes the dataset with image paths and transformations.

        Args:
            image_paths (list): List of paths to the images.
            transform (callable, optional): Albumentations transform pipeline.
        """
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        """Returns the total number of samples."""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """
        Loads an image, parses labels from the filename, and applies transforms.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            tuple: (image_tensor, labels_dict) where labels_dict contains 4 tensors.

        Raises:
            ValueError: If the image cannot be read or the filename is malformed.
            KeyError: If a parsed label is not found in LABEL_MAPS.
        """
        img_path = self.image_paths[idx]

        # Read image using OpenCV (returns BGR, so we convert to RGB)
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Failed to read image at {img_path}. File might be missing or corrupted.")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Parse filename for labels (e.g., 'red_diamond_1_solid_aug_001.jpg')
        filename = os.path.basename(img_path)
        parts = filename.split('_')

        if len(parts) < 4:
            raise ValueError(
                f"Filename '{filename}' does not match expected format: "
                "{color}_{shape}_{number}_{shading}[_...].jpg"
            )

        try:
            color_str   = parts[0].lower()
            shape_str   = parts[1].lower()
            number_str  = parts[2].lower()
            shading_str = parts[3].split('.')[0].lower()  # Drop extension or suffix
            # Normalise any filename alias to the canonical label name
            shading_str = _LABEL_ALIASES['shading'].get(shading_str, shading_str)

            labels = {
                'color': torch.tensor(LABEL_MAPS['color'][color_str], dtype=torch.long),
                'shape': torch.tensor(LABEL_MAPS['shape'][shape_str], dtype=torch.long),
                'number': torch.tensor(LABEL_MAPS['number'][number_str], dtype=torch.long),
                'shading': torch.tensor(LABEL_MAPS['shading'][shading_str], dtype=torch.long)
            }
        except KeyError as e:
            raise KeyError(
                f"Invalid label '{e.args[0]}' found in filename '{filename}'. "
                f"Expected values from {list(LABEL_MAPS.keys())}"
            )

        # Apply Albumentations Transforms
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        return image, labels


class SetCardDataModule(pl.LightningDataModule):
    """
    LightningDataModule handling data loading, leakage-free splitting, and augmentation.
    """
    def __init__(
        self,
        data_dir: str,
        batch_size: int = 32,
        num_workers: int = 4,
        dynamic_multiplier: int = 1,
        val_dir: Optional[str] = None,
        bg_dir: Optional[str] = None,
        is_preaugmented: Optional[bool] = None,
        val_augment: bool = False,
        img_size: int = DEFAULT_IMG_SIZE,
        use_white_balance: bool = True,
    ):
        """
        Initializes the DataModule.

        Args:
            data_dir: Path to directory containing training images (raw or pre-augmented).
            batch_size: DataLoader batch size.
            num_workers: Number of workers for DataLoaders.
            dynamic_multiplier: Artificially repeat the training set N times per epoch.
            val_dir: Optional path to a separate held-out validation directory (e.g. real
                multi-lighting photos). When provided, all images in ``data_dir`` are used
                for training and none are dropped.
            bg_dir: Optional directory of real tabletop background textures for
                ``AddRandomBackground``.
            is_preaugmented: If True, skips online spatial/color augmentation on training
                images to prevent double-augmentation. If None (default), auto-detects True
                when ``data_dir`` contains multiple files per card identity.
            val_augment: If True and ``val_dir`` is None, applies multi-lighting stress
                transforms to validation images so validation measures lighting robustness.
            img_size: Target square resolution after aspect-preserving resize + pad.
            use_white_balance: Whether to apply ``CardWhiteBalance`` before normalization.
        """
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.dynamic_multiplier = dynamic_multiplier
        self.val_dir = val_dir
        self.bg_dir = bg_dir
        self.is_preaugmented = is_preaugmented
        self.val_augment = val_augment
        self.img_size = img_size
        self.use_white_balance = use_white_balance
        self.train_dataset = None
        self.val_dataset = None

    def setup(self, stage=None):
        """
        Prepares training and validation datasets without card-identity leakage or
        silent double-augmentation.
        """
        all_images = discover_images(self.data_dir)
        if len(all_images) == 0:
            raise FileNotFoundError(
                f"No images found in {self.data_dir}. Ensure the directory exists "
                "and contains .jpg, .jpeg, or .png files with valid naming conventions."
            )

        # Auto-detect pre-augmented offline datasets (multiple files per canonical card)
        unique_cards = {extract_card_key(p) for p in all_images}
        preaugmented = (
            self.is_preaugmented
            if self.is_preaugmented is not None
            else (len(all_images) > len(unique_cards))
        )

        if self.val_dir is not None:
            val_paths = discover_images(self.val_dir)
            if len(val_paths) == 0:
                raise FileNotFoundError(
                    f"No validation images found in val_dir='{self.val_dir}'."
                )
            train_paths = all_images * self.dynamic_multiplier
        else:
            train_paths, val_paths = _grouped_stratified_split(
                all_images, test_size=0.2, random_state=42
            )
            train_paths = train_paths * self.dynamic_multiplier

        # Prevent silent double-augmentation when training on offline pre-augmented data
        if preaugmented:
            train_transform = get_val_transforms(
                img_size=self.img_size, use_white_balance=self.use_white_balance
            )
        else:
            train_transform = get_train_transforms(
                bg_dir=self.bg_dir,
                img_size=self.img_size,
                use_white_balance=self.use_white_balance,
            )

        if self.val_augment and self.val_dir is None and not preaugmented:
            val_transform = get_val_stress_transforms(
                bg_dir=self.bg_dir,
                img_size=self.img_size,
                use_white_balance=self.use_white_balance,
            )
        else:
            val_transform = get_val_transforms(
                img_size=self.img_size, use_white_balance=self.use_white_balance
            )

        self.train_dataset = SetCardDataset(train_paths, transform=train_transform)
        self.val_dataset = SetCardDataset(val_paths, transform=val_transform)

    def train_dataloader(self):
        """Returns the training DataLoader with deterministic per-worker seeding."""
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            worker_init_fn=worker_init_fn if self.num_workers > 0 else None,
            pin_memory=torch.cuda.is_available(),
        )

    def val_dataloader(self):
        """Returns the validation DataLoader."""
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            worker_init_fn=worker_init_fn if self.num_workers > 0 else None,
            pin_memory=torch.cuda.is_available(),
        )
