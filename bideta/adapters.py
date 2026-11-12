from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_means(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    values = []
    for class_index in range(num_classes):
        values.append(features[labels == class_index].mean(0))
    return F.normalize(torch.stack(values), dim=-1)


def balanced_epoch_indices(labels: torch.Tensor, per_class: int, generator: torch.Generator) -> torch.Tensor:
    selected = []
    for class_index in labels.unique(sorted=True).tolist():
        indices = torch.where(labels == class_index)[0]
        picks = torch.randint(len(indices), (per_class,), generator=generator)
        selected.append(indices[picks])
    return torch.cat(selected)


class ResidualBottleneck(nn.Module):
    def __init__(self, dim: int = 768, bottleneck: int = 64) -> None:
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.scale = nn.Parameter(torch.tensor(0.1))
        nn.init.trunc_normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def residual(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(F.gelu(self.down(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + self.scale.tanh() * self.residual(x), dim=-1)


class CalibrationFiLMAdapter(ResidualBottleneck):
    """SITR-inspired calibration-conditioned residual feature adapter."""

    def __init__(self, dim: int = 768, bottleneck: int = 48, condition_dim: int = 24) -> None:
        super().__init__(dim, bottleneck)
        self.condition_encoder = nn.Sequential(
            nn.Linear(dim, condition_dim),
            nn.GELU(),
            nn.Linear(condition_dim, condition_dim),
        )
        self.to_film = nn.Linear(condition_dim, 2 * dim)
        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_film.bias)

    def forward(self, x: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        if condition is None:
            condition = torch.zeros(x.shape[-1], device=x.device, dtype=x.dtype)
        condition = condition.expand(x.shape[0], -1)
        gamma, beta = self.to_film(self.condition_encoder(condition)).chunk(2, dim=-1)
        film = 0.1 * gamma.tanh() * x + 0.1 * beta.tanh()
        return F.normalize(x + self.scale.tanh() * self.residual(x) + film, dim=-1)


class CrossSensorModulator(nn.Module):
    """CTSRL-inspired feature-dependent channel modulator and residual adapter."""

    def __init__(self, dim: int = 768, latent: int = 48, embedding_dim: int = 24) -> None:
        super().__init__()
        self.compress = nn.Linear(dim, latent)
        self.sensor_embedding = nn.Parameter(torch.zeros(embedding_dim))
        self.embedding_projection = nn.Linear(embedding_dim, latent)
        self.gate = nn.Linear(latent, dim)
        self.residual = ResidualBottleneck(dim, latent)
        self.projector = nn.Sequential(nn.Linear(dim, 128), nn.BatchNorm1d(128), nn.ReLU())
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, x: torch.Tensor, target: bool = True) -> torch.Tensor:
        latent = self.compress(x)
        if target:
            latent = latent + self.embedding_projection(self.sensor_embedding).unsqueeze(0)
        modulation = 0.2 * torch.tanh(self.gate(F.gelu(latent)))
        return self.residual(F.normalize(x * (1.0 + modulation), dim=-1))


class AdaptedClassifier(nn.Module):
    def __init__(self, adapter: nn.Module, source_weight: torch.Tensor, source_bias: torch.Tensor) -> None:
        super().__init__()
        self.adapter = adapter
        self.classifier = nn.Linear(source_weight.shape[1], source_weight.shape[0])
        with torch.no_grad():
            self.classifier.weight.copy_(source_weight)
            self.classifier.bias.copy_(source_bias)

    def logits(self, features: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        adapted = self.adapter(features, **kwargs)
        return self.classifier(adapted), adapted


def prototype_matching_loss(
    target_features: torch.Tensor,
    target_labels: torch.Tensor,
    source_prototypes: torch.Tensor,
) -> torch.Tensor:
    target_prototypes = class_means(target_features, target_labels, len(source_prototypes))
    return (1.0 - (target_prototypes * source_prototypes).sum(-1)).mean()


def compactness_loss(features: torch.Tensor, labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    prototypes = class_means(features, labels, num_classes)
    return (1.0 - (features * prototypes[labels]).sum(-1)).mean()


def barlow_twins_loss(a: torch.Tensor, b: torch.Tensor, off_diagonal_weight: float = 0.005) -> torch.Tensor:
    a = (a - a.mean(0)) / (a.std(0) + 1e-4)
    b = (b - b.mean(0)) / (b.std(0) + 1e-4)
    correlation = a.T @ b / a.shape[0]
    diagonal = torch.diagonal(correlation)
    on_diag = (diagonal - 1.0).pow(2).mean()
    off_diag = correlation - torch.diag_embed(diagonal)
    return on_diag + off_diagonal_weight * off_diag.pow(2).mean()


@dataclass
class FitResult:
    model: AdaptedClassifier
    trainable_parameters: int
    best_loss: float
    epochs: int


def fit_frozen_feature_adapter(
    method: str,
    source_features: torch.Tensor,
    source_labels: torch.Tensor,
    support_features: torch.Tensor,
    support_labels: torch.Tensor,
    source_weight: torch.Tensor,
    source_bias: torch.Tensor,
    config: dict,
    seed: int,
    calibration_delta: torch.Tensor | None = None,
    device: torch.device | str = "cuda",
) -> FitResult:
    """Fit only a small post-encoder module; the cached TVL features are immutable."""
    torch.manual_seed(seed)
    device = torch.device(device)
    dim = source_features.shape[1]
    num_classes = source_weight.shape[0]
    if method == "sitr_calib":
        adapter: nn.Module = CalibrationFiLMAdapter(
            dim, config["sitr_calib"]["bottleneck"], config["sitr_calib"]["condition_dim"]
        )
    elif method == "anytouch_match":
        adapter = ResidualBottleneck(dim, config["anytouch_match"]["bottleneck"])
    elif method == "ctsrl_csm":
        adapter = CrossSensorModulator(
            dim, config["ctsrl_csm"]["latent"], config["ctsrl_csm"]["embedding_dim"]
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    model = AdaptedClassifier(adapter, source_weight, source_bias).to(device)
    source_prototypes = class_means(source_features, source_labels, num_classes).to(device)
    support_features = support_features.to(device)
    support_labels = support_labels.to(device)
    condition = calibration_delta.to(device) if calibration_delta is not None else None
    train_cfg = config[method]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=train_cfg["learning_rate"], weight_decay=train_cfg["weight_decay"]
    )
    generator = torch.Generator().manual_seed(seed)
    best_state, best_loss, stale, completed = None, float("inf"), 0, 0

    for epoch in range(train_cfg["epochs"]):
        model.train()
        indices = balanced_epoch_indices(
            support_labels.cpu(), train_cfg["samples_per_class"], generator
        ).to(device)
        target = support_features[indices]
        labels = support_labels[indices]
        noise = train_cfg["feature_noise"] * torch.randn_like(target)
        target_aug = F.normalize(target + noise, dim=-1)

        if method == "sitr_calib":
            logits, adapted = model.logits(target_aug, condition=condition)
            source_logits, _ = model.logits(source_prototypes, condition=None)
            loss = (
                F.cross_entropy(logits, labels)
                + train_cfg["source_anchor"]
                * F.cross_entropy(source_logits, torch.arange(num_classes, device=device))
                + train_cfg["prototype_alignment"]
                * prototype_matching_loss(adapted, labels, source_prototypes)
                + train_cfg["compactness"] * compactness_loss(adapted, labels, num_classes)
            )
        elif method == "anytouch_match":
            logits, adapted = model.logits(target_aug)
            source_adapted = model.adapter(source_prototypes)
            source_logits = model.classifier(source_adapted)
            loss = (
                F.cross_entropy(logits, labels)
                + train_cfg["source_anchor"]
                * F.cross_entropy(source_logits, torch.arange(num_classes, device=device))
                + train_cfg["cross_sensor_match"]
                * prototype_matching_loss(adapted, labels, source_adapted.detach())
                + train_cfg["compactness"] * compactness_loss(adapted, labels, num_classes)
            )
        else:
            logits, adapted = model.logits(target_aug, target=True)
            source_adapted = model.adapter(source_prototypes, target=False)
            source_logits = model.classifier(source_adapted)
            target_prototypes = class_means(adapted, labels, num_classes)
            projected_target = model.adapter.projector(target_prototypes)
            projected_source = model.adapter.projector(source_adapted)
            loss = (
                F.cross_entropy(logits, labels)
                + train_cfg["source_anchor"]
                * F.cross_entropy(source_logits, torch.arange(num_classes, device=device))
                + train_cfg["cross_sensor_barlow"]
                * barlow_twins_loss(projected_target, projected_source)
                + train_cfg["compactness"] * compactness_loss(adapted, labels, num_classes)
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        completed = epoch + 1
        value = float(loss.detach())
        if value < best_loss - train_cfg["min_delta"]:
            best_loss = value
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= train_cfg["patience"]:
                break
    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return FitResult(model=model.cpu(), trainable_parameters=trainable, best_loss=best_loss, epochs=completed)


@torch.no_grad()
def adapted_predict(
    result: FitResult,
    features: torch.Tensor,
    method: str,
    calibration_delta: torch.Tensor | None = None,
    batch_size: int = 1024,
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    model = result.model.to(device).eval()
    predictions = []
    condition = calibration_delta.to(device) if calibration_delta is not None else None
    for start in range(0, len(features), batch_size):
        batch = features[start : start + batch_size].to(device)
        if method == "sitr_calib":
            logits, _ = model.logits(batch, condition=condition)
        elif method == "ctsrl_csm":
            logits, _ = model.logits(batch, target=True)
        else:
            logits, _ = model.logits(batch)
        predictions.append(logits.argmax(-1).cpu())
    result.model = model.cpu()
    return torch.cat(predictions)


@torch.no_grad()
def tuned_tip_adapter_predict(
    query_features: torch.Tensor,
    source_weight: torch.Tensor,
    source_bias: torch.Tensor,
    support_features: torch.Tensor,
    support_labels: torch.Tensor,
    alphas: list[float],
    betas: list[float],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Select Tip-Adapter alpha/beta with leave-one-out support accuracy only."""
    support = F.normalize(support_features.float(), dim=-1)
    source_support_logits = support @ source_weight.T + source_bias
    affinity = support @ support.T
    eye = torch.eye(len(support), dtype=torch.bool)
    values = F.one_hot(support_labels, num_classes=source_weight.shape[0]).float()
    best = (-1.0, alphas[0], betas[0])
    for beta in betas:
        weights = torch.exp(-beta * (1.0 - affinity)).masked_fill(eye, 0.0)
        cache_logits = weights @ values
        for alpha in alphas:
            prediction = (source_support_logits + alpha * cache_logits).argmax(-1)
            accuracy = float((prediction == support_labels).float().mean())
            candidate = (accuracy, -float(alpha), -float(beta))
            incumbent = (best[0], -best[1], -best[2])
            if candidate > incumbent:
                best = (accuracy, float(alpha), float(beta))
    _, alpha, beta = best
    query = F.normalize(query_features.float(), dim=-1)
    source_logits = query @ source_weight.T + source_bias
    cache_logits = torch.exp(-beta * (1.0 - query @ support.T)) @ values
    prediction = (source_logits + alpha * cache_logits).argmax(-1)
    return prediction, {"alpha": alpha, "beta": beta, "support_loo_accuracy": best[0]}
