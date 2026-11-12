"""SITR component ablation, Table 4."""
import argparse
from pathlib import Path
import pandas as pd
from bideta.ablation import prepare_task, evaluate_component_variants
from bideta.config import load_config
from bideta.metrics import classification_metrics
from run_classification import load_views


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', type=Path, default=Path('outputs/ablation'))
    args = parser.parse_args()
    cfg = load_config(args.config)
    if cfg['dataset'] != 'sitr':
        raise ValueError('Table 4 uses SITR')
    args.output.mkdir(parents=True, exist_ok=True)
    names = {'penultimate_memory': 'Memory: view 1 only',
             'projected_memory': 'Memory: view 2 only',
             'dual_memory': 'Dual memory; no graph',
             'innovation_1': '+ Consensus recurrence',
             'standardized_topology': '+ Support standardization',
             'innovation_2': '+ Spectral normalization',
             'full_without_consensus': 'Full: arithmetic graph fusion',
             'full_without_noise': 'Full: no spectral normalization',
             'full_without_ambiguity': 'Full: disagreement only',
             'full_without_disagreement': 'Full: entropy only', 'full': 'BIDETA'}
    rows = []
    for target in cfg['data']['target_sensors']:
        training, labels = load_views(cfg, target, 'train')
        query, query_y = load_views(cfg, target, 'test')
        for fraction in cfg['fewshot']['fractions']:
            for seed in cfg['project']['seed_list']:
                task = prepare_task(cfg, {v: x.numpy() for v, x in training.items()},
                    labels.numpy(), {v: x.numpy() for v, x in query.items()}, fraction, seed)
                task['fraction_key'] = f'{fraction:.2f}'
                for variant, predictions, _ in evaluate_component_variants(task, cfg):
                    metrics, _ = classification_metrics(query_y.numpy(), predictions)
                    rows.append(dict(target=target, fraction=fraction, seed=seed,
                                     variant=names[variant], **metrics))
                pd.DataFrame(rows).to_csv(args.output / 'ablation.csv', index=False)


if __name__ == '__main__':
    main()
