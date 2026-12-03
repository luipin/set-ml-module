import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from src.data.set_card_data_pipeline import LABEL_MAPS
from src.models.multi_head_resnet import MultiHeadResNet, FEATURE_NAMES
from src.utils.augmentations import DEFAULT_IMG_SIZE, get_val_transforms

# Invert LABEL_MAPS so we can convert integer predictions back to human-readable strings.
# e.g. INVERSE_LABEL_MAPS['color'][0] -> 'red'
INVERSE_LABEL_MAPS = {
    feature: {idx: label for label, idx in mapping.items()}
    for feature, mapping in LABEL_MAPS.items()
}


def predict(
    model: MultiHeadResNet,
    image,
    img_size: int = DEFAULT_IMG_SIZE,
    use_white_balance: bool = True,
    tta: bool = False,
) -> dict:
    """Runs inference on a single Set card image and returns human-readable predictions.

    Applies the same deterministic validation preprocessing pipeline used during training
    (aspect-preserving resize + pad, optional CardWhiteBalance, ImageNet normalization).
    When ``tta=True``, averages logits across 0° and 180° views for extra robustness
    under asymmetric shadows or glare.

    Args:
        model: A trained ``MultiHeadResNet`` instance.
        image: File path (``str``/``Path``) or HxWx3 RGB uint8 numpy array.
        img_size: Target input resolution (must match training; default 256).
        use_white_balance: Whether to apply ``CardWhiteBalance`` preprocessing.
        tta: If True, average logits over 0° and 180° rotations (Test-Time Augmentation).

    Returns:
        JSON-serializable dict mapping each feature to ``{"prediction": str, "confidence": float}``.
    """
    # --- 1. Load and preprocess ---
    img_rgb = _load_image(image)
    transform = get_val_transforms(img_size=img_size, use_white_balance=use_white_balance)
    tensor = transform(image=img_rgb)["image"]
    batch = tensor.unsqueeze(0)

    # --- 2. Inference ---
    device = next(model.parameters()).device
    batch = batch.to(device)

    model.eval()
    with torch.no_grad():
        logits = model(batch)
        if tta:
            img_180 = np.rot90(img_rgb, 2).copy()
            batch_180 = transform(image=img_180)["image"].unsqueeze(0).to(device)
            logits_180 = model(batch_180)
            logits = {f: 0.5 * (logits[f] + logits_180[f]) for f in FEATURE_NAMES}

    # --- 3. Convert logits -> probabilities -> result dict ---
    result = {}
    for feature in FEATURE_NAMES:
        probs = F.softmax(logits[feature], dim=1)
        confidence, class_idx = probs.max(dim=1)
        label = INVERSE_LABEL_MAPS[feature][class_idx.item()]
        result[feature] = {
            "prediction": label,
            "confidence": round(confidence.item(), 4),
        }

    return result


def _load_image(image) -> np.ndarray:
    """Loads and validates a single image into an HxWx3 RGB numpy array."""
    if isinstance(image, (str, Path)):
        path = str(image)
        if not Path(path).exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        img_bgr = cv2.imread(path)
        if img_bgr is None:
            raise ValueError(f"OpenCV could not decode image at: {path}")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image, np.ndarray):
        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                f"Expected a 3-channel HxWx3 array, got shape {image.shape}."
            )
        return image
    else:
        raise ValueError(
            f"Unsupported image type: {type(image)}. "
            "Pass a file path (str/Path) or a numpy HxWx3 RGB array."
        )


def predict_batch(
    model: MultiHeadResNet,
    images: list,
    img_size: int = DEFAULT_IMG_SIZE,
    use_white_balance: bool = True,
    tta: bool = False,
    batch_size: int = 64,
) -> list[dict]:
    """Runs chunked batch inference on a list of Set card images.

    Args:
        model: A trained ``MultiHeadResNet`` instance.
        images: List of file paths (``str``/``Path``) or HxWx3 RGB uint8 numpy arrays.
        img_size: Target input resolution (must match training; default 256).
        use_white_balance: Whether to apply ``CardWhiteBalance`` preprocessing.
        tta: If True, average logits over 0° and 180° rotations.
        batch_size: Maximum number of images processed per forward pass chunk.

    Returns:
        List of prediction dicts, one per input image, in input order.
    """
    if not images:
        raise ValueError("images list must not be empty.")

    transform = get_val_transforms(img_size=img_size, use_white_balance=use_white_balance)
    device = next(model.parameters()).device
    model.eval()

    results = []
    for start in range(0, len(images), batch_size):
        chunk = images[start:start + batch_size]
        rgb_imgs = [_load_image(img) for img in chunk]
        tensors = [transform(image=im)["image"] for im in rgb_imgs]
        batch = torch.stack(tensors).to(device)

        with torch.no_grad():
            logits = model(batch)
            if tta:
                tensors_180 = [transform(image=np.rot90(im, 2).copy())["image"] for im in rgb_imgs]
                batch_180 = torch.stack(tensors_180).to(device)
                logits_180 = model(batch_180)
                logits = {f: 0.5 * (logits[f] + logits_180[f]) for f in FEATURE_NAMES}

        for i in range(batch.shape[0]):
            result = {}
            for feature in FEATURE_NAMES:
                probs = F.softmax(logits[feature][i], dim=0)
                confidence, class_idx = probs.max(dim=0)
                label = INVERSE_LABEL_MAPS[feature][class_idx.item()]
                result[feature] = {
                    "prediction": label,
                    "confidence": round(confidence.item(), 4),
                }
            results.append(result)

    return results
