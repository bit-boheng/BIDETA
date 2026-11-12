from __future__ import annotations

import hashlib
from pathlib import Path

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class FrozenTVLEncoder(nn.Module):
    def __init__(self, checkpoint_path: str | Path) -> None:
        super().__init__()
        self.encoder = timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            num_classes=768,
            global_pool="avg",
            drop_rate=0.0,
            drop_path_rate=0.0,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = {
            key.removeprefix("tactile_encoder."): value
            for key, value in checkpoint["model"].items()
            if key.startswith("tactile_encoder.")
        }
        incompatible = self.encoder.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(f"Incompatible TVL checkpoint: {incompatible}")
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(False)
        self.encoder.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(images), dim=-1)

    def forward_views(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return frozen population responses before and after TVL projection."""
        tokens = self.encoder.forward_features(images)
        penultimate = self.encoder.forward_head(tokens, pre_logits=True)
        projected = self.encoder.head(penultimate)
        patch_tokens = tokens[:, self.encoder.num_prefix_tokens :]
        side = int(patch_tokens.shape[1] ** 0.5)
        spatial = patch_tokens.reshape(
            patch_tokens.shape[0], side, side, patch_tokens.shape[-1]
        ).permute(0, 3, 1, 2)
        spatial = F.adaptive_avg_pool2d(spatial, (2, 2)).flatten(1)
        return {
            "penultimate": F.normalize(penultimate, dim=-1),
            "projected": F.normalize(projected, dim=-1),
            "spatial": F.normalize(spatial, dim=-1),
        }

    def assert_frozen(self) -> None:
        trainable = [name for name, param in self.named_parameters() if param.requires_grad]
        if trainable:
            raise AssertionError(f"TVL encoder contains trainable parameters: {trainable}")


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
