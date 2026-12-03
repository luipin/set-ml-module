import torch
import torch.nn as nn
from pathlib import Path
from typing import Optional

from src.models.multi_head_resnet import MultiHeadResNet, FEATURE_NAMES
from src.utils.augmentations import DEFAULT_IMG_SIZE


class _ExportableModel(nn.Module):
    """Thin nn.Module wrapper containing only the backbone and heads."""

    def __init__(self, backbone: nn.Module, heads: nn.ModuleDict):
        super().__init__()
        self.backbone = backbone
        self.heads = heads

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        return {name: head(features) for name, head in self.heads.items()}


def export_model(
    model: MultiHeadResNet,
    output_path: str = "checkpoints/model.pt",
    example_input: Optional[torch.Tensor] = None,
    img_size: int = DEFAULT_IMG_SIZE,
) -> torch.jit.ScriptModule:
    """Exports a trained MultiHeadResNet as a TorchScript traced model.

    Args:
        model: A trained ``MultiHeadResNet`` instance.
        output_path: Destination path for the ``.pt`` file.
        example_input: Optional float32 tensor of shape ``(B, 3, H, W)``.
            If ``None``, defaults to ``(1, 3, img_size, img_size)``.
        img_size: Spatial resolution used when ``example_input`` is ``None`` (default 256).

    Returns:
        torch.jit.ScriptModule: The traced module, reloadable with ``torch.jit.load()``.

    Raises:
        ValueError: If ``example_input`` does not have 4 dimensions with 3 channels.
    """
    if example_input is not None:
        if example_input.ndim != 4 or example_input.shape[1] != 3:
            raise ValueError(
                f"example_input must have shape (B, 3, H, W) (e.g. (1, 3, {img_size}, {img_size})), "
                f"got {tuple(example_input.shape)}."
            )

    model.eval()
    device = next(model.parameters()).device

    if example_input is None:
        example_input = torch.zeros(1, 3, img_size, img_size, device=device)

    exportable = _ExportableModel(model.backbone, model.heads)
    exportable.eval()

    with torch.no_grad():
        traced = torch.jit.trace(exportable, example_input, strict=False)

    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(traced, str(output_path))

    return traced
