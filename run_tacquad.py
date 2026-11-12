from __future__ import annotations
'TacQuad closed-set ranking (Table 3).\n\nThe object identities are shared between the labeled target support set and the\nheld-out target query frames, matching the closed-class few-shot structure of\nTables 1/2.  Frame positions are disjoint: support is sampled from positions\n0--11, positions 12--15 are a temporal guard band, and query uses 16--19.\n'
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
PROJECT = Path(__file__).resolve().parent
from bideta.core import accumulate_population_evidence, dual_population_metacognitive_uncertainty, fit_population_memory, recurrent_population_completion, support_conditioned_noise_normalization
from bideta.config import load_config
from bideta.adapters import fit_frozen_feature_adapter
from bideta.prototypes import prepare_task
MANIFEST = PROJECT / 'data/tacquad/manifest.csv'
FEATURES = {name: PROJECT / f'features/tacquad/{name}.pt' for name in ('tvl', 'sparsh')}
CONFIGS = {name: PROJECT / f'configs/tacquad_{name}.yaml' for name in ('tvl', 'sparsh')}
BACKBONES = {'tvl': 'TVL ViT-Small', 'sparsh': 'Sparsh-DINO Small'}
TARGETS = {1: 'GelSight Mini', 2: 'DuraGel'}
FRACTIONS = (0.1, 0.2, 0.3)
SEEDS = (42, 123, 3407)
MODES = ('frame', 'pooled')
METHODS = ('Frozen cosine', 'Tip-Adapter', 'SimpleShot', 'LaplacianShot', 'SITR-Calib Adapter', 'AnyTouch Match Adapter', 'CTSRL CSM Adapter', 'BIDETA')

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def unit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)

def softmax(values: np.ndarray) -> np.ndarray:
    values = values - values.max(1, keepdims=True)
    values = np.exp(values)
    return values / np.maximum(values.sum(1, keepdims=True), 1e-12)

def ranking_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    ranking = np.argsort(-scores, axis=1)
    ranks = np.asarray([np.flatnonzero(ranking[index] == label)[0] + 1 for (index, label) in enumerate(labels)])
    return {'recall_at_1': 100.0 * float(np.mean(ranks == 1)), 'recall_at_5': 100.0 * float(np.mean(ranks <= 5)), 'mrr': 100.0 * float(np.mean(1.0 / ranks)), 'map': 100.0 * float(np.mean(1.0 / ranks))}

def load_data(model: str='tvl') -> tuple[dict[str, dict[int, dict[str, torch.Tensor]]], list[str]]:
    manifest = pd.read_csv(MANIFEST).reset_index(drop=True)
    cache = torch.load(FEATURES[model], map_location='cpu', weights_only=False)
    if cache.get('backbone_frozen') is not True or cache.get('trainable_backbone_parameters') != 0:
        raise RuntimeError('Frozen-backbone provenance missing')
    counts = manifest.groupby(['trial', 'sensor']).size().unstack()
    trials = sorted(counts[(counts == 20).all(axis=1)].index.tolist())
    if len(trials) != 56:
        raise RuntimeError(f'Expected 56 complete 20-frame trials, found {len(trials)}')
    output = {view: {sensor: {} for sensor in (0, 1, 2)} for view in ('penultimate', 'projected')}
    for view in output:
        features = cache[view].float()
        for sensor in (0, 1, 2):
            subset = manifest[(manifest.sensor == sensor) & manifest.trial.isin(trials)]
            for (trial, rows) in subset.groupby('trial', sort=True):
                ordered = rows.sort_values('frame_order')
                output[view][sensor][trial] = features[ordered.index.to_numpy()]
    return (output, trials)

def support_indices(seed: int, fraction: float, classes: int) -> np.ndarray:
    count = int(np.ceil(20 * fraction))
    selections = []
    for class_id in range(classes):
        rng = np.random.default_rng(seed * 1009 + class_id)
        selections.append(np.sort(rng.permutation(12)[:count]))
    return np.stack(selections)

def build_support(store: dict[str, torch.Tensor], trials: list[str], selections: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    (features, labels) = ([], [])
    for (label, trial) in enumerate(trials):
        chosen = store[trial][torch.from_numpy(selections[label])]
        features.append(chosen)
        labels.append(torch.full((len(chosen),), label, dtype=torch.long))
    return (torch.cat(features), torch.cat(labels))

def build_source(store: dict[str, torch.Tensor], trials: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    features = torch.cat([store[trial][:12] for trial in trials])
    labels = torch.arange(len(trials)).repeat_interleave(12)
    return (features, labels)

def source_prototypes(store: dict[str, torch.Tensor], trials: list[str]) -> torch.Tensor:
    return F.normalize(torch.stack([store[trial][:12].mean(0) for trial in trials]), dim=-1)

def build_query(store: dict[str, torch.Tensor], trials: list[str], mode: str) -> tuple[np.ndarray, np.ndarray]:
    if mode == 'frame':
        features = torch.cat([store[trial][16:20] for trial in trials])
        labels = np.arange(len(trials)).repeat(4)
    elif mode == 'pooled':
        features = torch.stack([store[trial][16:20].mean(0) for trial in trials])
        labels = np.arange(len(trials))
    else:
        raise ValueError(mode)
    return (features.numpy(), labels)

def tip_scores(query: np.ndarray, source_weight: torch.Tensor, support: torch.Tensor, support_labels: torch.Tensor, alpha: float, beta: float, leave_one_out: bool=False) -> np.ndarray:
    query_tensor = F.normalize(torch.from_numpy(query).float(), dim=-1)
    support = F.normalize(support.float(), dim=-1)
    base = query_tensor @ source_weight.T
    affinity = torch.exp(-beta * (1.0 - query_tensor @ support.T))
    if leave_one_out and len(query_tensor) == len(support):
        affinity.fill_diagonal_(0.0)
    values = F.one_hot(support_labels, num_classes=len(source_weight)).float()
    return (base + alpha * (affinity @ values)).numpy()

def select_tip(source_weight: torch.Tensor, support: torch.Tensor, labels: torch.Tensor, alphas: list[float], betas: list[float]) -> tuple[float, float]:
    best = None
    query = support.numpy()
    target = labels.numpy()
    for beta in betas:
        for alpha in alphas:
            scores = tip_scores(query, source_weight, support, labels, alpha, beta, True)
            accuracy = ranking_metrics(scores, target)['recall_at_1']
            candidate = (accuracy, -float(alpha), -float(beta))
            if best is None or candidate > (best[0], -best[1], -best[2]):
                best = (accuracy, float(alpha), float(beta))
    assert best is not None
    return (best[1], best[2])

def laplacian_scores(task, neighbors: int, regularization: float, iterations: int) -> np.ndarray:
    from scipy import sparse
    from sklearn.neighbors import NearestNeighbors
    unary = ((task.query[:, None, :] - task.prototypes[None, :, :]) ** 2).sum(2)
    count = min(neighbors + 1, len(task.query))
    indices = NearestNeighbors(n_neighbors=count, metric='euclidean').fit(task.query).kneighbors(task.query, return_distance=False)[:, 1:]
    rows = np.repeat(np.arange(len(task.query)), indices.shape[1])
    graph = sparse.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, indices.reshape(-1))), shape=(len(task.query), len(task.query)))
    assignments = softmax(-unary)
    for _ in range(iterations):
        assignments = softmax(-unary + regularization * graph.dot(assignments))
    return assignments

@torch.inference_mode()
def adapter_logits(fit, query: np.ndarray, method: str, delta: torch.Tensor | None) -> np.ndarray:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = fit.model.to(device).eval()
    features = torch.from_numpy(query).float().to(device)
    if method == 'sitr_calib':
        (logits, _) = model.logits(features, condition=delta.to(device))
    elif method == 'ctsrl_csm':
        (logits, _) = model.logits(features, target=True)
    else:
        (logits, _) = model.logits(features)
    fit.model = model.cpu()
    return logits.cpu().numpy()

def bideta_scores(views: dict[str, dict[int, dict[str, torch.Tensor]]], target: int, trials: list[str], selections: np.ndarray, query_by_view: dict[str, np.ndarray], cognitive: dict) -> tuple[np.ndarray, dict]:
    key = '0.10'
    population = cognitive['population_memory']
    recurrence = cognitive['recurrent_completion']
    uncertainty = cognitive['uncertainty_gate']
    (probabilities, memories, support_by_view) = ({}, {}, {})
    for view in ('penultimate', 'projected'):
        (support, labels) = build_support(views[view][target], trials, selections)
        support_by_view[view] = support.numpy()
        memory = fit_population_memory(support.numpy(), labels.numpy(), population[f'{view}_shrinkage_by_fraction'][key], population['temperature_by_fraction'][key])
        memories[view] = memory
        probabilities[view] = memory.probabilities(query_by_view[view])
    (accumulated, _) = accumulate_population_evidence(probabilities['penultimate'], probabilities['projected'], False, penultimate_prior=population['penultimate_prior_by_fraction'][key])
    (graph_views, normalization_details) = ({}, {})
    exponent = cognitive['noise_normalization']['exponent_by_fraction'][key]
    support_labels = labels.numpy()
    for view in ('penultimate', 'projected'):
        standardized_support = memories[view].scaler.transform(support_by_view[view])
        standardized_query = memories[view].scaler.transform(query_by_view[view])
        (graph_views[view], normalization_details[view]) = support_conditioned_noise_normalization(standardized_support, support_labels, standardized_query, exponent)
    (recurrence_uncertainty, uncertainty_details) = dual_population_metacognitive_uncertainty(accumulated, probabilities['penultimate'], probabilities['projected'], uncertainty['disagreement_weight'])
    class_prior = np.bincount(support_labels, minlength=len(trials)).astype(np.float64)
    class_prior /= class_prior.sum()
    (scores, completion) = recurrent_population_completion(accumulated, graph_views['penultimate'], graph_views['projected'], class_prior, neighbors=recurrence['neighbors'], recurrence=recurrence['recurrence'], graph_temperature=recurrence['graph_temperature'], iterations=recurrence['iterations'], preserve_prior=recurrence['preserve_class_prior'], cross_population_graph=True, graph_fusion='geometric', uncertainty_gated_recurrence=True, minimum_recurrence=uncertainty['minimum_recurrence'], maximum_recurrence=uncertainty['maximum_recurrence'], uncertainty_power=uncertainty['uncertainty_power'], recurrence_uncertainty=recurrence_uncertainty)
    return (scores, {'locked_configuration': key, 'noise_normalization': normalization_details, 'uncertainty': uncertainty_details, 'completion': completion})

def append_record(rows: list[dict], mode: str, target: int, fraction: float, seed: int, method: str, scores: np.ndarray, labels: np.ndarray, support_count: int, elapsed: float, parameters: int=0, details: dict | None=None) -> None:
    rows.append({'mode': mode, 'target_sensor': TARGETS[target], 'fraction': fraction, 'seed': seed, 'method': method, 'classes': scores.shape[1], 'queries': scores.shape[0], 'support_per_class': support_count, 'trainable_backbone_parameters': 0, 'trainable_head_or_adapter_parameters': parameters, 'elapsed_seconds': elapsed, 'details': json.dumps(details or {}, sort_keys=True), **ranking_metrics(scores, labels)})

def save(rows: list[dict], output: Path) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(output / 'results_per_run.csv', index=False)
    if not frame.empty:
        frame.groupby(['mode', 'method', 'fraction', 'target_sensor'], as_index=False).agg(runs=('mrr', 'size'), recall_at_1_mean=('recall_at_1', 'mean'), recall_at_1_std=('recall_at_1', 'std'), recall_at_5_mean=('recall_at_5', 'mean'), mrr_mean=('mrr', 'mean'), mrr_std=('mrr', 'std')).to_csv(output / 'summary.csv', index=False)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--targets', default='1,2')
    parser.add_argument('--seeds', default='42,123,3407')
    parser.add_argument('--fractions', default='0.10,0.20,0.30')
    parser.add_argument('--modes', default='frame,pooled')
    parser.add_argument('--model', choices=sorted(FEATURES), default='tvl')
    args = parser.parse_args()
    targets = tuple((int(value) for value in args.targets.split(',')))
    seeds = tuple((int(value) for value in args.seeds.split(',')))
    fractions = tuple((float(value) for value in args.fractions.split(',')))
    modes = tuple(args.modes.split(','))
    args.output.mkdir(parents=True, exist_ok=True)
    (views, trials) = load_data(args.model)
    config = load_config(CONFIGS[args.model])
    fewshot = config['fewshot']
    cognitive = config['cognitive_adaptation']
    transductive = config['transductive_controls']
    rows = []
    for seed in seeds:
        seed_everything(seed)
        for target in targets:
            for fraction in fractions:
                selections = support_indices(seed, fraction, len(trials))
                support_count = selections.shape[1]
                (projected_support, projected_labels) = build_support(views['projected'][target], trials, selections)
                (source_x, source_y) = build_source(views['projected'][0], trials)
                source_weight = source_prototypes(views['projected'][0], trials)
                source_bias = torch.zeros(len(trials))
                delta = F.normalize(projected_support.mean(0) - source_x.mean(0), dim=0)
                fits = {}
                for method_id in ('sitr_calib', 'anytouch_match', 'ctsrl_csm'):
                    started = time.perf_counter()
                    fits[method_id] = (fit_frozen_feature_adapter(method_id, source_x, source_y, projected_support, projected_labels, source_weight, source_bias, fewshot, seed, calibration_delta=delta if method_id == 'sitr_calib' else None, device='cuda' if torch.cuda.is_available() else 'cpu'), time.perf_counter() - started)
                (alpha, beta) = select_tip(source_weight, projected_support, projected_labels, fewshot['tip_adapter']['alphas'], fewshot['tip_adapter']['betas'])
                for mode in modes:
                    (query_by_view, labels) = ({}, None)
                    for view in ('penultimate', 'projected'):
                        (query_by_view[view], current_labels) = build_query(views[view][target], trials, mode)
                        if labels is None:
                            labels = current_labels
                        elif not np.array_equal(labels, current_labels):
                            raise RuntimeError('Population query labels are misaligned')
                    assert labels is not None
                    started = time.perf_counter()
                    frozen = unit(query_by_view['projected']) @ unit(source_weight.numpy()).T
                    append_record(rows, mode, target, fraction, seed, 'Frozen cosine', frozen, labels, support_count, time.perf_counter() - started)
                    started = time.perf_counter()
                    scores = tip_scores(query_by_view['projected'], source_weight, projected_support, projected_labels, alpha, beta)
                    append_record(rows, mode, target, fraction, seed, 'Tip-Adapter', scores, labels, support_count, time.perf_counter() - started, details={'alpha': alpha, 'beta': beta})
                    (penultimate_support, penultimate_labels) = build_support(views['penultimate'][target], trials, selections)
                    task = prepare_task(penultimate_support.numpy(), penultimate_labels.numpy(), query_by_view['penultimate'], len(trials), standardize=True)
                    started = time.perf_counter()
                    scores = task.query @ task.prototypes.T
                    append_record(rows, mode, target, fraction, seed, 'SimpleShot', scores, labels, support_count, time.perf_counter() - started)
                    started = time.perf_counter()
                    scores = laplacian_scores(task, transductive['laplacian_shot']['neighbors_by_fraction']['0.10'], transductive['laplacian_shot']['regularization_by_fraction']['0.10'], transductive['laplacian_shot']['iterations'])
                    append_record(rows, mode, target, fraction, seed, 'LaplacianShot', scores, labels, support_count, time.perf_counter() - started, details={'locked_configuration': '0.10'})
                    for (method_id, display) in (('sitr_calib', 'SITR-Calib Adapter'), ('anytouch_match', 'AnyTouch Match Adapter'), ('ctsrl_csm', 'CTSRL CSM Adapter')):
                        (fit, fit_elapsed) = fits[method_id]
                        started = time.perf_counter()
                        scores = adapter_logits(fit, query_by_view['projected'], method_id, delta if method_id == 'sitr_calib' else None)
                        append_record(rows, mode, target, fraction, seed, display, scores, labels, support_count, fit_elapsed + time.perf_counter() - started, fit.trainable_parameters, {'epochs': fit.epochs})
                    started = time.perf_counter()
                    (scores, details) = bideta_scores(views, target, trials, selections, query_by_view, cognitive)
                    append_record(rows, mode, target, fraction, seed, 'BIDETA', scores, labels, support_count, time.perf_counter() - started, details=details)
                    save(rows, args.output)
                    print(f"done target={TARGETS[target]} fraction={fraction:.0%} seed={seed} mode={mode} BIDETA={rows[-1]['recall_at_1']:.2f} MRR={rows[-1]['mrr']:.2f}", flush=True)
    save(rows, args.output)
if __name__ == '__main__':
    main()
