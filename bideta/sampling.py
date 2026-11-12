import numpy as np
import torch

def stratified_fraction_indices(labels: torch.Tensor, fraction: float, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    labels_np = labels.cpu().numpy()
    for class_id in np.unique(labels_np):
        indices = np.flatnonzero(labels_np == class_id)
        count = max(1, int(round(len(indices) * fraction)))
        selected.extend(rng.choice(indices, size=count, replace=False).tolist())
    return torch.tensor(sorted(selected), dtype=torch.long)
