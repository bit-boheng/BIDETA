from __future__ import annotations
import time
import numpy as np
import torch
from .core import (_population_graph, _prior_preserving_normalization,
    accumulate_population_evidence, dual_population_metacognitive_uncertainty,
    fit_population_memory, support_conditioned_noise_normalization)
from .sampling import stratified_fraction_indices

def synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def fuse_graphs(first: torch.Tensor, second: torch.Tensor, mode: str) -> torch.Tensor:
    if mode == "single":
        graph = first
    elif mode == "arithmetic":
        graph = 0.5 * (first + second)
    elif mode == "geometric":
        graph = torch.sqrt((first * second).clamp_min(0.0))
        empty = graph.sum(1, keepdim=True) <= 1e-12
        graph = torch.where(empty, 0.5 * (first + second), graph)
    else:
        raise ValueError(mode)
    return graph / (graph.sum(1, keepdim=True) + 1e-12)


def make_graph(
    views: dict[str, np.ndarray], neighbors: int, temperature: float, fusion: str
) -> torch.Tensor:
    first = _population_graph(views["penultimate"], neighbors, temperature)
    if fusion == "single":
        return fuse_graphs(first, first, "single")
    second = _population_graph(views["projected"], neighbors, temperature)
    return fuse_graphs(first, second, fusion)


def complete(
    anchor: np.ndarray,
    graph: torch.Tensor,
    class_prior: np.ndarray,
    iterations: int,
    recurrence: float = 0.70,
    recurrence_signal: np.ndarray | None = None,
    minimum_recurrence: float = 0.60,
    maximum_recurrence: float = 0.80,
    uncertainty_power: float = 0.15,
) -> np.ndarray:
    anchor_gpu = torch.from_numpy(anchor).float().cuda()
    state = anchor_gpu.clone()
    prior_gpu = torch.from_numpy(class_prior).float().cuda()
    if recurrence_signal is None:
        gain: float | torch.Tensor = recurrence
    else:
        signal = torch.from_numpy(recurrence_signal).float().cuda()
        gain = (
            minimum_recurrence
            + (maximum_recurrence - minimum_recurrence) * signal.pow(uncertainty_power)
        ).unsqueeze(1)
    for _ in range(iterations):
        state = (1.0 - gain) * anchor_gpu + gain * (graph @ state)
        state = _prior_preserving_normalization(state, prior_gpu)
    return state.cpu().numpy()


def prepare_task(
    config: dict,
    train_views: dict[str, np.ndarray],
    train_labels: np.ndarray,
    query_views: dict[str, np.ndarray],
    fraction: float,
    seed: int,
) -> dict:
    cognitive = config["cognitive_adaptation"]
    memory_config = cognitive["population_memory"]
    key = f"{fraction:.2f}"
    indices = stratified_fraction_indices(
        torch.from_numpy(train_labels), fraction, seed
    ).numpy()
    labels = train_labels[indices]
    counts = np.bincount(labels, minlength=len(config["data"]["official_classes"]))
    if counts.min() == 0 or counts.min() != counts.max():
        raise RuntimeError("Support set must contain the same nonzero count for every class")
    memories = {}
    probabilities = {}
    shrinkages = {
        "penultimate": memory_config["penultimate_shrinkage_by_fraction"][key],
        "projected": memory_config["projected_shrinkage_by_fraction"][key],
    }
    for view in ("penultimate", "projected"):
        memories[view] = fit_population_memory(
            train_views[view][indices], labels, shrinkages[view],
            memory_config["temperature_by_fraction"][key],
        )
        probabilities[view] = memories[view].probabilities(query_views[view])
    accumulated, _ = accumulate_population_evidence(
        probabilities["penultimate"], probabilities["projected"], False,
        penultimate_prior=memory_config["penultimate_prior_by_fraction"][key],
    )
    standardized = {
        view: memories[view].scaler.transform(query_views[view])
        for view in ("penultimate", "projected")
    }
    standardized_support = {
        view: memories[view].scaler.transform(train_views[view][indices])
        for view in ("penultimate", "projected")
    }
    class_prior = counts / counts.sum()
    return {
        "indices": indices,
        "labels": labels,
        "counts": counts,
        "probabilities": probabilities,
        "accumulated": accumulated,
        "standardized": standardized,
        "standardized_support": standardized_support,
        "class_prior": class_prior,
        "raw": query_views,
    }


def normalized_views(task: dict, exponent: float) -> dict[str, np.ndarray]:
    output = {}
    for view in ("penultimate", "projected"):
        output[view], _ = support_conditioned_noise_normalization(
            task["standardized_support"][view], task["labels"],
            task["standardized"][view], exponent,
        )
    return output


def uncertainty(task: dict, weight: float) -> np.ndarray:
    signal, _ = dual_population_metacognitive_uncertainty(
        task["accumulated"], task["probabilities"]["penultimate"],
        task["probabilities"]["projected"], weight,
    )
    return signal


def evaluate_component_variants(task: dict, config: dict) -> list[tuple[str, np.ndarray, float]]:
    graph_config = config["cognitive_adaptation"]["recurrent_completion"]
    gate = config["cognitive_adaptation"]["uncertainty_gate"]
    fraction_key = task["fraction_key"]
    exponent = config["cognitive_adaptation"]["noise_normalization"]["exponent_by_fraction"][fraction_key]
    neighbors = graph_config["neighbors_by_fraction"][fraction_key]
    temperature = graph_config["graph_temperature"]
    iterations = graph_config["iterations_by_fraction"][fraction_key]
    disagreement_weight = gate["disagreement_weight_by_fraction"][fraction_key]
    started = time.perf_counter()
    raw_geometric = make_graph(task["raw"], neighbors, temperature, "geometric")
    standardized_geometric = make_graph(task["standardized"], neighbors, temperature, "geometric")
    normalized = normalized_views(task, exponent)
    normalized_geometric = make_graph(normalized, neighbors, temperature, "geometric")
    normalized_arithmetic = make_graph(normalized, neighbors, temperature, "arithmetic")
    graph_setup = time.perf_counter() - started
    signals = {
        "full": uncertainty(task, disagreement_weight),
        "ambiguity_only": uncertainty(task, 0.0),
        "disagreement_only": uncertainty(task, 1.0),
    }
    results = []

    def run(variant: str, anchor: np.ndarray, graph: torch.Tensor | None, signal=None):
        synchronize()
        begin = time.perf_counter()
        if graph is None:
            output = anchor
        else:
            output = complete(
                anchor, graph, task["class_prior"], iterations,
                recurrence=graph_config["recurrence"], recurrence_signal=signal,
                minimum_recurrence=gate["minimum_recurrence"],
                maximum_recurrence=gate["maximum_recurrence"],
                uncertainty_power=gate["uncertainty_power"],
            )
        synchronize()
        results.append((variant, output.argmax(1), time.perf_counter() - begin))

    run("penultimate_memory", task["probabilities"]["penultimate"], None)
    run("projected_memory", task["probabilities"]["projected"], None)
    run("dual_memory", task["accumulated"], None)
    run("innovation_1", task["accumulated"], raw_geometric)
    run("standardized_topology", task["accumulated"], standardized_geometric)
    run("innovation_2", task["accumulated"], normalized_geometric)
    run("full_without_consensus", task["accumulated"], normalized_arithmetic, signals["full"])
    run("full_without_noise", task["accumulated"], standardized_geometric, signals["full"])
    run("full_without_ambiguity", task["accumulated"], normalized_geometric, signals["disagreement_only"])
    run("full_without_disagreement", task["accumulated"], normalized_geometric, signals["ambiguity_only"])
    run("full", task["accumulated"], normalized_geometric, signals["full"])
    return [(variant, prediction, elapsed + graph_setup / 8.0) for variant, prediction, elapsed in results]
