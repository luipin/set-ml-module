import warnings
import cv2
import numpy as np
import pytest

from src.utils.augmentations import (
    DEFAULT_IMG_SIZE,
    AddRandomBackground,
    CardWhiteBalance,
    RandomColorTemperature,
    RandomIlluminationGradient,
    get_spatial_color_transforms,
    get_train_transforms,
    get_val_transforms,
    get_val_stress_transforms,
)


def _make_portrait_card(h: int = 400, w: int = 260) -> np.ndarray:
    """Synthetic white portrait card with dark corners and a dark purple interior symbol."""
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    # Dark rounded corners (< 30)
    img[:12, :12] = 5
    img[:12, -12:] = 5
    img[-12:, :12] = 5
    img[-12:, -12:] = 5
    # Dark purple interior symbol (< 30 luminance) that must NEVER be overwritten by background
    img[150:250, 80:180] = (15, 5, 20)
    return img


class TestAddRandomBackground:
    def test_preserves_dark_interior_symbol(self):
        """Border flood-fill must replace dark corners without touching dark interior pixels."""
        card = _make_portrait_card()
        tf = AddRandomBackground(p=1.0)
        np.random.seed(42)
        out = tf(image=card)["image"]
        # Interior dark purple symbol must remain 100% untouched
        assert np.array_equal(out[150:250, 80:180], card[150:250, 80:180])
        # Corner padding must be replaced (not all 5s)
        assert not np.array_equal(out[:12, :12], card[:12, :12])

    def test_supports_bg_dir_with_real_images(self, tmp_path):
        bg = np.full((64, 64, 3), (40, 80, 120), dtype=np.uint8)
        cv2.imwrite(str(tmp_path / "wood_table.JPG"), cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
        tf = AddRandomBackground(bg_dir=str(tmp_path), p=1.0)
        assert len(tf.bg_images) == 1
        card = _make_portrait_card()
        out = tf(image=card)["image"]
        assert out.shape == card.shape
        assert out.dtype == np.uint8

    def test_can_generate_dark_tabletops(self):
        """Synthetic tabletops should include dark surfaces (< 80 mean luminance)."""
        tf = AddRandomBackground(p=1.0)
        np.random.seed(0)
        means = [tf._generate_synthetic_tabletop(64, 64).mean() for _ in range(40)]
        assert min(means) < 80.0


class TestCardWhiteBalance:
    def test_neutralizes_warm_tungsten_cast(self):
        """Warm yellow paper [245, 205, 145] should normalize to near-neutral gray/white."""
        img = np.full((256, 256, 3), (245, 205, 145), dtype=np.uint8)
        wb = CardWhiteBalance(p=1.0)
        out = wb(image=img)["image"]
        center = out[128, 128].astype(np.float32)
        # Channel spread drops from 100 (245-145) to near 0
        assert (center.max() - center.min()) < 10.0

    def test_neutralizes_cool_blue_cast(self):
        """Cool blue paper [155, 195, 245] should normalize to near-neutral gray/white."""
        img = np.full((256, 256, 3), (155, 195, 245), dtype=np.uint8)
        wb = CardWhiteBalance(p=1.0)
        out = wb(image=img)["image"]
        center = out[128, 128].astype(np.float32)
        assert (center.max() - center.min()) < 10.0

    def test_all_black_image_does_not_crash(self):
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        out = CardWhiteBalance(p=1.0)(image=img)["image"]
        assert np.array_equal(out, img)


class TestLightingTransformsAndPipelines:
    def test_color_temperature_and_illumination_gradient(self):
        card = _make_portrait_card()
        out1 = RandomColorTemperature(p=1.0)(image=card)["image"]
        out2 = RandomIlluminationGradient(p=1.0)(image=card)["image"]
        assert out1.shape == card.shape and out1.dtype == np.uint8
        assert out2.shape == card.shape and out2.dtype == np.uint8

    def test_pipelines_emit_zero_warnings_and_preserve_target_size(self):
        card = _make_portrait_card()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            t_train = get_train_transforms()
            t_val = get_val_transforms()
            t_stress = get_val_stress_transforms()
            t_spatial = get_spatial_color_transforms()

        out_train = t_train(image=card)["image"]
        out_val = t_val(image=card)["image"]
        out_stress = t_stress(image=card)["image"]
        out_spatial = t_spatial(image=card)["image"]

        assert out_train.shape == (3, DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE)
        assert out_val.shape == (3, DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE)
        assert out_stress.shape == (3, DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE)
        assert out_spatial.ndim == 3 and out_spatial.shape[2] == 3
