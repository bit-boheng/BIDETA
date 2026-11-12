from __future__ import annotations
import copy
import random
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_linear_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    config: dict,
    seed: int,
    device: torch.device,
) -> nn.Linear:
    seed_everything(seed)
    probe_cfg = config["linear_probe"]
    indices = np.arange(len(labels))
    train_indices, holdout_indices = train_test_split(
        indices,
        test_size=probe_cfg["train_holdout_fraction"],
        random_state=seed,
        stratify=labels.numpy(),
    )
    train_dataset = TensorDataset(features[train_indices], labels[train_indices])
    loader = DataLoader(
        train_dataset,
        batch_size=probe_cfg["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    model = nn.Linear(features.shape[1], len(config["data"]["official_classes"])).to(device)
    class_weights = None
    if probe_cfg.get("class_balanced_loss", False):
        counts = torch.bincount(labels, minlength=len(config["data"]["official_classes"])).float()
        class_weights = (counts.sum() / counts.clamp_min(1.0)).to(device)
        class_weights = class_weights / class_weights.mean()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=probe_cfg["learning_rate"],
        weight_decay=probe_cfg["weight_decay"],
    )
    holdout_x = features[holdout_indices].to(device)
    holdout_y = labels[holdout_indices].to(device)
    best_state, best_loss, stale = None, float("inf"), 0
    for _ in range(probe_cfg["epochs"]):
        model.train()
        for batch_x, batch_y in loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            loss = nn.functional.cross_entropy(model(batch_x), batch_y, weight=class_weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.cross_entropy(model(holdout_x), holdout_y, weight=class_weights).item()
        if loss < best_loss - 1e-5:
            best_loss = loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= probe_cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model.cpu().eval()
