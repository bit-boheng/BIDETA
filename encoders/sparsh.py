from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn


class FrozenSparshDinoSmall(nn.Module):
    def __init__(self, backbone: nn.Module, pooling: str = "mean_patch") -> None:
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward_tokens(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.no_grad():
            outputs = self.backbone.forward_features(images)
        return {
            "patch_tokens": outputs["x_norm_patchtokens"],
            "register_tokens": outputs["x_norm_regtokens"],
        }

    def forward_views(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return two frozen, pooled populations from the final ViT blocks.

        Sparsh-DINO has no projection head in the released inference backbone,
        so cross-model BIDETA uses the penultimate and final normalized patch
        populations.  Register tokens are deliberately excluded, matching the
        official downstream decoders that consume patch tokens.
        """
        with torch.no_grad():
            x = self.backbone.prepare_tokens_with_masks(images)
            previous = None
            for block in self.backbone.blocks:
                previous = x
                x = block(x)
            if previous is None:
                raise RuntimeError("Sparsh backbone contains no transformer blocks")
            # This released Sparsh build prepares [register, patch tokens]
            # (197 = 1 + 14*14); unlike stock DINOv2 it has no extra CLS token.
            # Keep this in sync with forward_features()["x_norm_patchtokens"].
            start = self.backbone.num_register_tokens
            penultimate_tokens = self.backbone.norm(previous)[:, start:]
            final_tokens = self.backbone.norm(x)[:, start:]
            penultimate = penultimate_tokens.mean(dim=1)
            final = final_tokens.mean(dim=1)
            side = int(final_tokens.shape[1] ** 0.5)
            spatial = final_tokens.reshape(
                final_tokens.shape[0], side, side, final_tokens.shape[-1]
            ).permute(0, 3, 1, 2)
            spatial = F.adaptive_avg_pool2d(spatial, (2, 2)).flatten(1)
        return {
            "penultimate": F.normalize(penultimate, dim=-1),
            "projected": F.normalize(final, dim=-1),
            "spatial": F.normalize(spatial, dim=-1),
        }

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_tokens(images)
        if self.pooling == "mean_patch":
            return tokens["patch_tokens"].mean(dim=1)
        if self.pooling == "register":
            if tokens["register_tokens"].shape[1] != 1:
                raise RuntimeError("Register pooling requires exactly one register token")
            return tokens["register_tokens"][:, 0]
        raise ValueError(f"Unknown pooling mode: {self.pooling}")


def build_frozen_sparsh_dino_small(
    weights_path: str | Path,
    image_size: Sequence[int] = (224, 224),
    pooling: str = "mean_patch",
) -> FrozenSparshDinoSmall:
    try:
        from tactile_ssl.model import vit_small
    except ImportError as exc:
        raise ImportError(
            "Install the Sparsh package to load this encoder."
        ) from exc

    weights_path = Path(weights_path).resolve()
    if not weights_path.is_file():
        raise FileNotFoundError(weights_path)

    backbone = vit_small(
        img_size=tuple(int(x) for x in image_size),
        patch_size=16,
        in_chans=6,
        num_register_tokens=1,
        pos_embed_fn="sinusoidal",
    )
    state_dict = load_file(str(weights_path), device="cpu")
    incompatible = backbone.load_state_dict(state_dict, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint mismatch: {incompatible}")
    return FrozenSparshDinoSmall(backbone=backbone, pooling=pooling)


def model_report(model: FrozenSparshDinoSmall, image_size: Sequence[int] = (224, 224)) -> dict[str, object]:
    backbone = model.backbone
    return {
        "input_channels": int(backbone.patch_embed.in_chans),
        "patch_size": int(backbone.patch_size),
        "embedding_dim": int(backbone.embed_dim),
        "register_tokens": int(backbone.num_register_tokens),
        "image_size": list(image_size),
        "total_parameters": int(sum(p.numel() for p in backbone.parameters())),
        "trainable_parameters": int(sum(p.numel() for p in backbone.parameters() if p.requires_grad)),
    }
