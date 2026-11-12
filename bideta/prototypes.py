from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

@dataclass(frozen=True)
class PreparedTask:
    support: np.ndarray
    query: np.ndarray
    prototypes: np.ndarray


def prepare_task(
    support: np.ndarray,
    labels: np.ndarray,
    query: np.ndarray,
    num_classes: int,
    standardize: bool = True,
) -> PreparedTask:
    """Apply support-only normalization and form class prototypes."""
    if standardize:
        scaler = StandardScaler().fit(support)
        support = scaler.transform(support)
        query = scaler.transform(query)
    support = support / np.maximum(np.linalg.norm(support, axis=1, keepdims=True), 1e-12)
    query = query / np.maximum(np.linalg.norm(query, axis=1, keepdims=True), 1e-12)
    prototypes = np.stack([support[labels == class_id].mean(0) for class_id in range(num_classes)])
    prototypes = prototypes / np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
    return PreparedTask(
        support=support.astype(np.float32),
        query=query.astype(np.float32),
        prototypes=prototypes.astype(np.float32),
    )


def simpleshot_predict(task: PreparedTask) -> np.ndarray:
    return (task.query @ task.prototypes.T).argmax(1)


def _softmax(values: np.ndarray) -> np.ndarray:
    values = values - values.max(1, keepdims=True)
    values = np.exp(values)
    return values / np.maximum(values.sum(1, keepdims=True), 1e-12)


def laplacian_shot_predict(
    task: PreparedTask,
    neighbors: int = 20,
    regularization: float = 0.5,
    iterations: int = 20,
) -> np.ndarray:
    """LaplacianShot bound updates using the paper's binary kNN affinity.

    With unit-normalized features, squared Euclidean prototype distance is the
    unary potential.  Query labels never enter the update.
    """
    unary = ((task.query[:, None, :] - task.prototypes[None, :, :]) ** 2).sum(2)
    count = min(neighbors + 1, len(task.query))
    nearest = NearestNeighbors(n_neighbors=count, metric="euclidean").fit(task.query)
    indices = nearest.kneighbors(task.query, return_distance=False)[:, 1:]
    row = np.repeat(np.arange(len(task.query)), indices.shape[1])
    graph = sparse.csr_matrix(
        (np.ones(len(row), dtype=np.float32), (row, indices.reshape(-1))),
        shape=(len(task.query), len(task.query)),
    )
    assignments = _softmax(-unary)
    for _ in range(iterations):
        assignments = _softmax(-unary + regularization * graph.dot(assignments))
    return assignments.argmax(1)
