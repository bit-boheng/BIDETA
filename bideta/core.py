from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler

@dataclass
class PopulationMemory:
    scaler: StandardScaler
    classifier: LinearDiscriminantAnalysis
    temperature: float

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        scores = self.classifier.decision_function(self.scaler.transform(features))
        scores = scores / self.temperature
        scores = scores - scores.max(1, keepdims=True)
        values = np.exp(scores)
        return values / values.sum(1, keepdims=True)

def fit_population_memory(support: np.ndarray, labels: np.ndarray, shrinkage: float, temperature: float=4.0) -> PopulationMemory:
    scaler = StandardScaler().fit(support)
    classifier = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=shrinkage)
    classifier.fit(scaler.transform(support), labels)
    return PopulationMemory(scaler, classifier, temperature)

def normalized_uncertainty(probabilities: np.ndarray) -> np.ndarray:
    classes = probabilities.shape[1]
    return -(probabilities * np.log(probabilities + 1e-12)).sum(1) / np.log(float(classes))

def dual_population_metacognitive_uncertainty(accumulated_probabilities: np.ndarray, penultimate_probabilities: np.ndarray, projected_probabilities: np.ndarray, disagreement_weight: float) -> tuple[np.ndarray, dict[str, float]]:
    """Combine ambiguity with cross-population epistemic disagreement.

    Normalized entropy measures ambiguity shared by both memories. Jensen--
    Shannon disagreement measures representational conflict between them.
    Their mixture routes recurrence without observing a query label.
    """
    ambiguity = normalized_uncertainty(accumulated_probabilities)
    mixture = 0.5 * (penultimate_probabilities + projected_probabilities)
    js_divergence = 0.5 * ((penultimate_probabilities * np.log((penultimate_probabilities + 1e-12) / (mixture + 1e-12))).sum(1) + (projected_probabilities * np.log((projected_probabilities + 1e-12) / (mixture + 1e-12))).sum(1)) / np.log(2.0)
    disagreement = np.sqrt(np.clip(js_divergence, 0.0, 1.0))
    signal = (1.0 - disagreement_weight) * ambiguity + disagreement_weight * disagreement
    return (np.clip(signal, 0.0, 1.0), {'mean_ambiguity': float(ambiguity.mean()), 'mean_disagreement': float(disagreement.mean()), 'disagreement_weight': disagreement_weight})

def support_conditioned_noise_normalization(standardized_support: np.ndarray, support_labels: np.ndarray, standardized_query: np.ndarray, exponent: float) -> tuple[np.ndarray, dict[str, float]]:
    """Partially divide out support-estimated within-class sensor noise.

    A shrinkage covariance is fit to residuals around the labeled support class
    centroids.  Fractional inverse-eigenvalue gain suppresses coherent nuisance
    directions without the unstable full whitening induced by tiny supports.
    """
    classes = np.unique(support_labels)
    centroids = np.stack([standardized_support[support_labels == class_id].mean(0) for class_id in classes])
    residuals = standardized_support - centroids[support_labels]
    estimator = LedoitWolf().fit(residuals)
    covariance = estimator.covariance_
    (eigenvalues, eigenvectors) = np.linalg.eigh(covariance)
    gains = np.maximum(eigenvalues, 1e-06) ** (-exponent)
    gains = gains / np.median(gains)
    transformed = standardized_query @ eigenvectors * gains @ eigenvectors.T
    return (transformed, {'exponent': exponent, 'ledoit_wolf_shrinkage': float(estimator.shrinkage_), 'minimum_gain': float(gains.min()), 'maximum_gain': float(gains.max())})

def accumulate_population_evidence(penultimate_probabilities: np.ndarray, projected_probabilities: np.ndarray, precision_routing: bool, precision_power: float=4.0, penultimate_prior: float=0.5) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if precision_routing:
        penultimate_precision = np.maximum(1.0 - normalized_uncertainty(penultimate_probabilities), 1e-06) ** precision_power
        projected_precision = np.maximum(1.0 - normalized_uncertainty(projected_probabilities), 1e-06) ** precision_power
    else:
        penultimate_precision = np.ones(len(penultimate_probabilities))
        projected_precision = np.ones(len(projected_probabilities))
    penultimate_precision = penultimate_precision * penultimate_prior
    projected_precision = projected_precision * (1.0 - penultimate_prior)
    normalizer = penultimate_precision + projected_precision
    accumulated = (penultimate_precision[:, None] * penultimate_probabilities + projected_precision[:, None] * projected_probabilities) / normalizer[:, None]
    return (accumulated, {'penultimate_precision': penultimate_precision, 'projected_precision': projected_precision})

def _population_graph(features: np.ndarray, neighbors: int, graph_temperature: float) -> torch.Tensor:
    values = F.normalize(torch.from_numpy(features).float().cuda(), dim=1)
    similarity = values @ values.T
    similarity.fill_diagonal_(-1.0)
    effective_neighbors = min(neighbors, max(1, similarity.shape[0] - 1))
    (top_values, top_indices) = similarity.topk(effective_neighbors, dim=1)
    edge_weights = torch.softmax(top_values / graph_temperature, dim=1)
    graph = torch.zeros_like(similarity)
    graph.scatter_(1, top_indices, edge_weights)
    graph = 0.5 * (graph + graph.T)
    return graph / (graph.sum(1, keepdim=True) + 1e-12)

def _prior_preserving_normalization(probabilities: torch.Tensor, class_prior: torch.Tensor, iterations: int=5) -> torch.Tensor:
    state = probabilities.clamp_min(1e-08)
    target_mass = class_prior * state.shape[0]
    for _ in range(iterations):
        state = state * (target_mass / (state.sum(0) + 1e-12)).unsqueeze(0)
        state = state / (state.sum(1, keepdim=True) + 1e-12)
    return state

def recurrent_population_completion(initial_probabilities: np.ndarray, penultimate_features: np.ndarray, projected_features: np.ndarray, class_prior: np.ndarray, neighbors: int=80, recurrence: float=0.7, graph_temperature: float=0.07, iterations: int=20, preserve_prior: bool=True, cross_population_graph: bool=True, graph_fusion: str='arithmetic', uncertainty_gated_recurrence: bool=False, minimum_recurrence: float=0.6, maximum_recurrence: float=0.8, uncertainty_power: float=0.25, recurrence_uncertainty: np.ndarray | None=None) -> tuple[np.ndarray, dict[str, float]]:
    graphs = [_population_graph(penultimate_features, neighbors, graph_temperature), _population_graph(projected_features, neighbors, graph_temperature)]
    if not cross_population_graph:
        graph = graphs[0]
    elif graph_fusion == 'arithmetic':
        graph = 0.5 * (graphs[0] + graphs[1])
    elif graph_fusion == 'geometric':
        graph = torch.sqrt((graphs[0] * graphs[1]).clamp_min(0.0))
        empty = graph.sum(1, keepdim=True) <= 1e-12
        graph = torch.where(empty, 0.5 * (graphs[0] + graphs[1]), graph)
    elif graph_fusion == 'harmonic':
        graph = 2.0 * graphs[0] * graphs[1] / (graphs[0] + graphs[1] + 1e-12)
        empty = graph.sum(1, keepdim=True) <= 1e-12
        graph = torch.where(empty, 0.5 * (graphs[0] + graphs[1]), graph)
    else:
        raise ValueError(f'Unknown graph fusion: {graph_fusion}')
    graph = graph / (graph.sum(1, keepdim=True) + 1e-12)
    anchor = torch.from_numpy(initial_probabilities).float().cuda()
    state = anchor.clone()
    prior = torch.from_numpy(class_prior).float().cuda()
    if uncertainty_gated_recurrence:
        if recurrence_uncertainty is None:
            uncertainty = -(anchor * torch.log(anchor + 1e-12)).sum(1) / np.log(anchor.shape[1])
        else:
            uncertainty = torch.from_numpy(recurrence_uncertainty).float().cuda()
        recurrence_gain: float | torch.Tensor = (minimum_recurrence + (maximum_recurrence - minimum_recurrence) * uncertainty.pow(uncertainty_power)).unsqueeze(1)
    else:
        recurrence_gain = recurrence
    for _ in range(iterations):
        state = (1.0 - recurrence_gain) * anchor + recurrence_gain * (graph @ state)
        if preserve_prior:
            state = _prior_preserving_normalization(state, prior)
    output = state.cpu().numpy()
    return (output, {'neighbors': neighbors, 'recurrence': recurrence, 'graph_temperature': graph_temperature, 'iterations': iterations, 'preserve_prior': preserve_prior, 'cross_population_graph': cross_population_graph, 'graph_fusion': graph_fusion, 'uncertainty_gated_recurrence': uncertainty_gated_recurrence, 'minimum_recurrence': minimum_recurrence, 'maximum_recurrence': maximum_recurrence, 'uncertainty_power': uncertainty_power})
