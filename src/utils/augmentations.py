import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Default square canvas size after aspect-ratio-preserving resize + pad.
# 256px (with INTER_AREA downsampling) preserves thin ~2-3px stripes on
# 'striped' Set cards much better than squashing 1:1.56 portrait cards to 224x224.
DEFAULT_IMG_SIZE = 256

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def _discover_bg_images(bg_dir: Optional[str]) -> list[str]:
    """Case-insensitively discovers background image files in deterministic order."""
    if not bg_dir or not os.path.isdir(bg_dir):
        return []
    paths = [
        str(p)
        for p in Path(bg_dir).iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    ]
    return sorted(paths)


class AddRandomBackground(A.ImageOnlyTransform):
    """Replaces exterior black/dark border padding and rounded card corners with realistic tabletops.

    Uses border-connected flood-fill from image edges (not a global grayscale threshold) so dark
    interior card pixels (dark purple symbols, cast shadows) are never overwritten. Supports:
    - Real tabletop photographs from ``bg_dir`` (70% probability when available)
    - Dark, neutral, and colored matte tabletops (explicitly including dark surfaces < 50)
    - Smooth linear/radial tabletop lighting gradients
    - Low-frequency wood/cloth-like textured tabletops (never raw RGB static noise)
    """

    def __init__(self, bg_dir: Optional[str] = None, dark_threshold: int = 30, p: float = 1.0):
        super().__init__(p=p)
        self.bg_dir = bg_dir
        self.dark_threshold = dark_threshold
        self.bg_images = _discover_bg_images(bg_dir)

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("bg_dir", "dark_threshold")

    def _compute_border_mask(self, img: np.ndarray) -> np.ndarray:
        """Flood-fills only dark regions connected to the outer boundary of the image."""
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        dark = (gray < self.dark_threshold).astype(np.uint8) * 255
        flood = dark.copy()
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)

        # Seed from all dark pixels along the 4 image edges (corners + perimeter).
        # This captures both rounded corners and affine/perspective exterior padding
        # without ever touching interior dark symbols or cast shadows.
        edge_coords = []
        # Top and bottom edges (stride 2 for speed, plus exact corners)
        for x in range(0, w, 2):
            if flood[0, x] == 255:
                edge_coords.append((x, 0))
            if flood[h - 1, x] == 255:
                edge_coords.append((x, h - 1))
        for y in range(0, h, 2):
            if flood[y, 0] == 255:
                edge_coords.append((0, y))
            if flood[y, w - 1] == 255:
                edge_coords.append((w - 1, y))
        for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
            edge_coords.append(seed)

        for sx, sy in edge_coords:
            if flood[sy, sx] == 255:
                cv2.floodFill(flood, ff_mask, (sx, sy), 128)

        return flood == 128

    def _generate_synthetic_tabletop(self, h: int, w: int) -> np.ndarray:
        """Generates a realistic dark/matte solid, smooth gradient, or low-freq textured tabletop."""
        choice = np.random.random()

        if choice < 0.35:
            # Solid matte tabletop (50% dark surfaces 10-75, 50% mid/light surfaces 75-245)
            if np.random.random() < 0.5:
                color = np.random.randint(10, 76, size=3, dtype=np.uint8)
            else:
                color = np.random.randint(75, 246, size=3, dtype=np.uint8)
            bg = np.empty((h, w, 3), dtype=np.uint8)
            bg[:] = color
            # Subtle sensor grain
            grain = np.random.normal(0.0, 3.0, size=(h, w, 3))
            return np.clip(bg.astype(np.float32) + grain, 0, 255).astype(np.uint8)

        elif choice < 0.80:
            # Smooth directional linear gradient (e.g. table under lamp falloff)
            c1 = np.random.randint(12, 235, size=3).astype(np.float32)
            delta = np.random.uniform(-60, 60, size=3).astype(np.float32)
            c2 = np.clip(c1 + delta, 8, 248)
            angle = np.random.uniform(0, 2 * np.pi)
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            t = (xx / max(w - 1, 1) - 0.5) * np.cos(angle) + (yy / max(h - 1, 1) - 0.5) * np.sin(angle)
            t = np.clip(t + 0.5, 0.0, 1.0)[:, :, None]
            bg = c1 * (1.0 - t) + c2 * t
            return np.clip(bg, 0, 255).astype(np.uint8)

        else:
            # Low-frequency wood/cloth-like texture via upsampled coarse noise
            base = np.random.randint(20, 210, size=3).astype(np.float32)
            coarse_h = max(4, h // 16)
            coarse_w = max(4, w // 16)
            if np.random.random() < 0.5:
                # Wood-grain directional streaks
                coarse = np.random.normal(0.0, 22.0, size=(coarse_h, max(2, coarse_w // 4), 1)).astype(np.float32)
            else:
                # Soft mottled cloth/granite
                coarse = np.random.normal(0.0, 20.0, size=(coarse_h, coarse_w, 3)).astype(np.float32)
            tex = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
            if tex.ndim == 2:
                tex = tex[:, :, None]
            bg = base + tex
            return np.clip(bg, 0, 255).astype(np.uint8)

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        mask = self._compute_border_mask(img)
        if not np.any(mask):
            return img

        h, w = img.shape[:2]
        bg = None

        if self.bg_images and np.random.random() < 0.7:
            bg_path = self.bg_images[int(np.random.randint(0, len(self.bg_images)))]
            bg_img = cv2.imread(bg_path)
            if bg_img is not None:
                bg_img = cv2.cvtColor(bg_img, cv2.COLOR_BGR2RGB)
                bg = cv2.resize(bg_img, (w, h), interpolation=cv2.INTER_AREA)

        if bg is None:
            bg = self._generate_synthetic_tabletop(h, w)

        return np.where(mask[:, :, None], bg, img)


class RandomColorTemperature(A.ImageOnlyTransform):
    """Simulates ambient illuminant color-temperature / white-balance shifts (2500K–8000K).

    Applies physically plausible multiplicative per-channel RGB gains rather than large
    HSV hue rotations, preserving Set color class identity while teaching invariance to
    warm tungsten lamps, cool LEDs, and daylight shade.
    """

    def __init__(
        self,
        r_gain_range: tuple[float, float] = (0.74, 1.26),
        g_gain_range: tuple[float, float] = (0.88, 1.12),
        b_gain_range: tuple[float, float] = (0.68, 1.30),
        p: float = 0.8,
    ):
        super().__init__(p=p)
        self.r_gain_range = r_gain_range
        self.g_gain_range = g_gain_range
        self.b_gain_range = b_gain_range

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("r_gain_range", "g_gain_range", "b_gain_range")

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        # Sample along a warm <-> cool axis with small independent green-magenta tint jitter
        temp = np.random.uniform(-1.0, 1.0)  # +1 = warm tungsten, -1 = cool LED/shade
        if temp >= 0:
            r_gain = 1.0 + temp * (self.r_gain_range[1] - 1.0)
            b_gain = 1.0 - temp * (1.0 - self.b_gain_range[0])
        else:
            r_gain = 1.0 + temp * (1.0 - self.r_gain_range[0])
            b_gain = 1.0 - temp * (self.b_gain_range[1] - 1.0)
        g_gain = np.random.uniform(self.g_gain_range[0], self.g_gain_range[1])

        gains = np.array([r_gain, g_gain, b_gain], dtype=np.float32)
        out = img.astype(np.float32) * gains[None, None, :]
        return np.clip(out, 0, 255).astype(np.uint8)


class RandomIlluminationGradient(A.ImageOnlyTransform):
    """Simulates spatially non-uniform directional lighting and overhead specular glare."""

    def __init__(
        self,
        ramp_strength: tuple[float, float] = (0.15, 0.40),
        glare_prob: float = 0.45,
        glare_alpha_range: tuple[float, float] = (0.20, 0.55),
        p: float = 0.6,
    ):
        super().__init__(p=p)
        self.ramp_strength = ramp_strength
        self.glare_prob = glare_prob
        self.glare_alpha_range = glare_alpha_range

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("ramp_strength", "glare_prob", "glare_alpha_range")

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        angle = np.random.uniform(0, 2 * np.pi)
        grad = (xx / max(w - 1, 1) - 0.5) * np.cos(angle) + (yy / max(h - 1, 1) - 0.5) * np.sin(angle)
        strength = np.random.uniform(self.ramp_strength[0], self.ramp_strength[1])
        ramp = 1.0 + strength * 2.0 * grad  # spans ~[1 - strength, 1 + strength]
        out = img.astype(np.float32) * ramp[:, :, None]

        if np.random.random() < self.glare_prob:
            cx = np.random.uniform(0.15, 0.85) * w
            cy = np.random.uniform(0.15, 0.85) * h
            sx = np.random.uniform(0.15, 0.35) * w
            sy = np.random.uniform(0.15, 0.35) * h
            blob = np.exp(-(((xx - cx) ** 2) / (2.0 * sx ** 2) + ((yy - cy) ** 2) / (2.0 * sy ** 2)))
            alpha = np.random.uniform(self.glare_alpha_range[0], self.glare_alpha_range[1]) * blob[:, :, None]
            out = out * (1.0 - alpha) + 255.0 * alpha

        return np.clip(out, 0, 255).astype(np.uint8)


class CardWhiteBalance(A.ImageOnlyTransform):
    """Deterministic White-Patch / Card-Paper Chromatic Adaptation for Set cards.

    Every Set card has >50% white paper background, providing a built-in white reference.
    Estimates the card's paper white point from the ``percentile`` (default 90th) of
    non-saturated, non-dark pixels inside the inner ``inner_crop_ratio`` (default 0.80)
    of the crop, then applies clamped per-channel chromatic adaptation gains.

    Applied identically during training, validation, and inference so warm tungsten or
    cool shade color casts normalize cleanly to neutral white cardstock.
    """

    def __init__(
        self,
        target_white: float = 235.0,
        percentile: float = 90.0,
        inner_crop_ratio: float = 0.80,
        gain_clip: tuple[float, float] = (0.6, 1.8),
        p: float = 1.0,
    ):
        super().__init__(p=p)
        self.target_white = target_white
        self.percentile = percentile
        self.inner_crop_ratio = inner_crop_ratio
        self.gain_clip = gain_clip

    def get_transform_init_args_names(self) -> tuple[str, ...]:
        return ("target_white", "percentile", "inner_crop_ratio", "gain_clip")

    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        h, w = img.shape[:2]
        margin_y = int(h * (1.0 - self.inner_crop_ratio) * 0.5)
        margin_x = int(w * (1.0 - self.inner_crop_ratio) * 0.5)
        roi = img[margin_y:max(margin_y + 1, h - margin_y), margin_x:max(margin_x + 1, w - margin_x)]

        pixels = roi.reshape(-1, 3).astype(np.float32)
        max_ch = pixels.max(axis=1)
        min_ch = pixels.min(axis=1)

        # Exclude blown-out specular glare (>=252) and black letterbox/shadow (<25)
        valid = (max_ch < 252.0) & (min_ch >= 25.0)
        if valid.sum() >= max(16, int(0.05 * len(pixels))):
            sample = pixels[valid]
        else:
            # Fallback if image is heavily over/under-exposed
            non_black = max_ch >= 15.0
            sample = pixels[non_black] if non_black.any() else pixels

        white_rgb = np.percentile(sample, self.percentile, axis=0)
        if np.any(white_rgb < 10.0):
            return img

        gains = np.clip(self.target_white / white_rgb, self.gain_clip[0], self.gain_clip[1])
        out = img.astype(np.float32) * gains[None, None, :]
        return np.clip(out, 0, 255).astype(np.uint8)


def _get_resize_and_pad(img_size: int = DEFAULT_IMG_SIZE) -> list[A.BasicTransform]:
    """Aspect-ratio-preserving downscale (INTER_AREA) + constant pad to (img_size, img_size)."""
    return [
        A.LongestMaxSize(max_size=img_size, interpolation=cv2.INTER_AREA),
        A.PadIfNeeded(
            min_height=img_size,
            min_width=img_size,
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
        ),
    ]


def get_spatial_color_transforms(bg_dir: Optional[str] = None) -> A.Compose:
    """Returns physically grounded spatial, tabletop, lighting, and camera augmentations.

    Covers:
    - 90°/180°/270° orientations, projective perspective warps, and affine crop jitter
    - Border-connected tabletop background replacement (including dark tabletops & gradients)
    - Cast shadows, directional lighting gradients, and specular glare highlights
    - Color-temperature / white-balance shifts (2500K–8000K), non-linear gamma, brightness/contrast
    - Conservative HSV hue shift (+/-6 on OpenCV's 0-179 scale = +/-12°)
    - Camera blur (Gaussian/Motion), ISO sensor noise, JPEG compression, and mild corner occlusion
    """
    return A.Compose([
        # 1. Orientation + Perspective + Detector-Crop Jitter
        # Keep zoom-in <= 1.04 and translation <= 5% so 3-symbol cards never clip a symbol
        A.RandomRotate90(p=0.75),
        A.Perspective(scale=(0.02, 0.07), border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.6),
        A.Affine(
            scale=(0.86, 1.04),
            translate_percent=(-0.05, 0.05),
            rotate=(-20, 20),
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            p=0.8,
        ),
        AddRandomBackground(bg_dir=bg_dir, p=1.0),
        # 2. Spatially varying lighting (cast shadows + directional gradient / specular glare)
        A.RandomShadow(
            shadow_roi=(0, 0, 1, 1),
            num_shadows_limit=(1, 2),
            shadow_dimension=5,
            p=0.5,
        ),
        RandomIlluminationGradient(p=0.6),
        # 3. Color temperature / white balance + non-linear exposure
        RandomColorTemperature(p=0.8),
        A.RandomGamma(gamma_limit=(55, 175), p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.35, p=0.8),
        # OpenCV uint8 hue is 0-179 (1 unit = 2 deg): +/-6 = +/-12 deg
        A.HueSaturationValue(hue_shift_limit=6, sat_shift_limit=40, val_shift_limit=35, p=0.6),
        # 4. Camera optics, sensor noise, JPEG compression, and mild occlusion
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
        ], p=0.35),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.4), p=0.4),
        A.ImageCompression(quality_range=(50, 95), p=0.3),
        A.CoarseDropout(
            num_holes_range=(1, 2),
            hole_height_range=(4, 14),
            hole_width_range=(4, 14),
            p=0.15,
        ),
    ])


def get_train_transforms(
    bg_dir: Optional[str] = None,
    img_size: int = DEFAULT_IMG_SIZE,
    use_white_balance: bool = True,
) -> A.Compose:
    """Full training pipeline: spatial/lighting augmentations -> aspect-preserving resize -> white balance -> normalize."""
    transforms = [
        get_spatial_color_transforms(bg_dir=bg_dir),
        *_get_resize_and_pad(img_size=img_size),
    ]
    if use_white_balance:
        transforms.append(CardWhiteBalance(p=1.0))
    transforms.extend([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    return A.Compose(transforms)


def get_val_transforms(
    img_size: int = DEFAULT_IMG_SIZE,
    use_white_balance: bool = True,
) -> A.Compose:
    """Deterministic validation / inference preprocessing pipeline (exact parity with training)."""
    transforms = [
        *_get_resize_and_pad(img_size=img_size),
    ]
    if use_white_balance:
        transforms.append(CardWhiteBalance(p=1.0))
    transforms.extend([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    return A.Compose(transforms)


def get_val_stress_transforms(
    bg_dir: Optional[str] = None,
    img_size: int = DEFAULT_IMG_SIZE,
    use_white_balance: bool = True,
) -> A.Compose:
    """Multi-lighting validation pipeline for use when only clean studio scans are available."""
    transforms = [
        A.RandomRotate90(p=0.75),
        A.Perspective(scale=(0.02, 0.06), border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
        AddRandomBackground(bg_dir=bg_dir, p=1.0),
        A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(1, 1), shadow_dimension=5, p=0.4),
        RandomIlluminationGradient(p=0.5),
        RandomColorTemperature(p=0.8),
        A.RandomGamma(gamma_limit=(65, 165), p=0.5),
        A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.1, 0.3), p=0.3),
        *_get_resize_and_pad(img_size=img_size),
    ]
    if use_white_balance:
        transforms.append(CardWhiteBalance(p=1.0))
    transforms.extend([
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
    return A.Compose(transforms)
