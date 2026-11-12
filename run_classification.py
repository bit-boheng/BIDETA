"""SITR and TacVerse classification, Tables 1 and 2."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from bideta.adapters import adapted_predict, fit_frozen_feature_adapter, tuned_tip_adapter_predict
from bideta.config import load_config
from bideta.inference import predict_scores
from bideta.metrics import classification_metrics
from bideta.prototypes import prepare_task, simpleshot_predict, laplacian_shot_predict
from bideta.sampling import stratified_fraction_indices
from bideta.source_head import train_linear_probe

METHODS = ('frozen', 'tip_adapter', 'simpleshot', 'laplacian_shot',
           'sitr_calib', 'anytouch_match', 'ctsrl_csm', 'bideta')


def load_views(config, sensor, split):
    root = Path(config['features']['cache_dir'])
    if config['dataset'] == 'sitr':
        final = torch.load(root / f'{split}_sensor_{int(sensor):04d}.pt',
                           map_location='cpu', weights_only=False)
        earlier = torch.load(root / 'population' / f'{split}_sensor_{int(sensor):04d}.pt',
                             map_location='cpu', weights_only=False)
        if not torch.equal(final['labels'], earlier['labels']):
            raise ValueError('The two readouts have different label orders')
        views = {'penultimate': earlier['penultimate'].float(),
                 'projected': final['features'].float()}
        return views, final['labels'].long()
    data = torch.load(root / f'{sensor}_{split}.pt', map_location='cpu', weights_only=False)
    return {key: data[key].float() for key in ('penultimate', 'projected')}, data['labels'].long()


def calibration_signatures(config):
    cache = Path(config['features']['cache_dir']) / 'train_calibration.pt'
    data = torch.load(cache, map_location='cpu', weights_only=False)
    output = {}
    for sensor in config['data']['sensors']:
        mask = data['sensors'] == sensor
        x, ids = data['features'][mask].float(), data['sample_ids'][mask]
        background = x[ids == 0].mean(0)
        contacts = x[(ids >= 1) & (ids <= 18)].mean(0)
        output[sensor] = F.normalize(contacts - background, dim=0)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--targets', default='')
    parser.add_argument('--fractions', default='')
    parser.add_argument('--seeds', default='')
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if config['dataset'] not in ('sitr', 'tacverse'):
        raise ValueError('Use a SITR or TacVerse configuration')
    methods = args.methods.split(',')
    if not set(methods) <= set(METHODS):
        raise ValueError('Unknown classification method')
    targets = args.targets.split(',') if args.targets else config['data']['target_sensors']
    if config['dataset'] == 'sitr':
        targets = [int(value) for value in targets]
    fractions = ([float(value) for value in args.fractions.split(',')]
                 if args.fractions else config['fewshot']['fractions'])
    seeds = ([int(value) for value in args.seeds.split(',')]
             if args.seeds else config['project']['seed_list'])
    output = args.output or Path(config['project']['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    need_head = any(method != 'bideta' for method in methods)
    source = source_y = None
    heads = {}
    if need_head:
        source, source_y = load_views(config, config['data']['source_sensor'], 'train')
        for seed in seeds:
            model = train_linear_probe(source['projected'], source_y, config, seed, device)
            heads[seed] = (model.weight.detach(), model.bias.detach())
    calibration = (calibration_signatures(config)
                   if 'sitr_calib' in methods and config['dataset'] == 'sitr' else None)
    rows = []
    for target in targets:
        training, train_y = load_views(config, target, 'train')
        query, query_y = load_views(config, target, 'test')
        if 'frozen' in methods:
            for seed in seeds:
                weight, bias = heads[seed]
                pred = (query['projected'] @ weight.T + bias).argmax(1).numpy()
                scores, _ = classification_metrics(query_y.numpy(), pred)
                rows.append(dict(target=target, fraction=0., seed=seed, method='frozen', **scores))
        for fraction in fractions:
            for seed in seeds:
                indices = stratified_fraction_indices(train_y, fraction, seed)
                sy = train_y[indices]
                for method in methods:
                    if method == 'frozen':
                        continue
                    if method == 'sitr_calib' and config['dataset'] == 'tacverse':
                        continue
                    if method == 'bideta':
                        scores = predict_scores(config, {v: x.numpy() for v, x in training.items()},
                            train_y.numpy(), {v: x.numpy() for v, x in query.items()}, fraction, seed)
                        pred = scores.argmax(1)
                    elif method == 'tip_adapter':
                        weight, bias = heads[seed]
                        hp = config['fewshot']['tip_adapter']
                        pred, _ = tuned_tip_adapter_predict(query['projected'], weight, bias,
                            training['projected'][indices], sy, hp['alphas'], hp['betas'])
                        pred = pred.numpy()
                    elif method in ('simpleshot', 'laplacian_shot'):
                        hp = config['transductive_controls']
                        view = hp['view']
                        task = prepare_task(training[view][indices].numpy(), sy.numpy(),
                            query[view].numpy(), len(config['data']['official_classes']),
                            hp['standardize_from_support'])
                        if method == 'simpleshot':
                            pred = simpleshot_predict(task)
                        else:
                            lap, key = hp['laplacian_shot'], f'{fraction:.2f}'
                            pred = laplacian_shot_predict(task, lap['neighbors_by_fraction'][key],
                                lap['regularization_by_fraction'][key], lap['iterations'])
                    else:
                        weight, bias = heads[seed]
                        delta = (F.normalize(calibration[target] - calibration[config['data']['source_sensor']], dim=0)
                                 if method == 'sitr_calib' else None)
                        fit = fit_frozen_feature_adapter(method, source['projected'], source_y,
                            training['projected'][indices], sy, weight, bias, config['fewshot'],
                            seed, calibration_delta=delta, device=device)
                        pred = adapted_predict(fit, query['projected'], method,
                            calibration_delta=delta, device=device).numpy()
                    metrics, _ = classification_metrics(query_y.numpy(), pred)
                    row = dict(target=target, fraction=fraction, seed=seed, method=method, **metrics)
                    rows.append(row)
                    print(row, flush=True)
                pd.DataFrame(rows).to_csv(output / 'classification.csv', index=False)


if __name__ == '__main__':
    main()
