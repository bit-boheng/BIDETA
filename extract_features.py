import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

from bideta.config import load_config
from bideta.sitr_data import make_preprocess


class Images(Dataset):
    def __init__(self, frame, root, transform, pair_previous=False):
        self.frame, self.root, self.transform = frame, root, transform
        self.pair_previous = pair_previous

    def __len__(self):
        return len(self.frame)

    def load(self, path):
        with Image.open(self.root / path) as image:
            return self.transform(image.convert('RGB'))

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        current = self.load(row['image_path'])
        if self.pair_previous:
            previous = self.load(row['previous_path'])
            return torch.cat((current, previous), dim=0)
        return current


def image_transform(config):
    mean, std = config['model']['mean'], config['model']['std']
    if config['dataset'] == 'tacquad':
        return v2.Compose([
            v2.ToImage(),
            v2.Resize((224, 224), interpolation=InterpolationMode.BILINEAR, antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ])
    return make_preprocess(mean, std)


def main():
    parser = argparse.ArgumentParser(description='Extract frozen TVL or Sparsh readouts from an image manifest.')
    parser.add_argument('--config', required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, default=Path('.'))
    args = parser.parse_args()
    cfg = load_config(args.config)
    frame = pd.read_csv(args.manifest)
    is_tacquad = cfg['dataset'] == 'tacquad'
    backbone = 'sparsh' if 'sparsh' in cfg['model']['architecture'] else 'tvl'
    pair_previous = is_tacquad and backbone == 'sparsh'
    if is_tacquad:
        required = ['trial', 'sensor', 'frame_order', 'image_path']
        if pair_previous:
            required.append('previous_path')
        missing = [column for column in required if column not in frame or frame[column].isna().any()]
        if missing:
            raise ValueError(f'Missing TacQuad manifest fields: {", ".join(missing)}')
        frame['label'] = frame['trial'].map({name: i for i, name in enumerate(sorted(frame['trial'].unique()))})
        frame['split'] = 'all'
    if 'label' not in frame and 'split' in frame and frame['split'].eq('train_calibration').all():
        frame['label'] = -1
    for column in ('image_path', 'sensor', 'split', 'label'):
        if column not in frame:
            raise ValueError(f'Missing manifest column: {column}')
    if backbone == 'sparsh':
        from encoders.sparsh import build_frozen_sparsh_dino_small
        model = build_frozen_sparsh_dino_small(cfg['model']['checkpoint'])
    else:
        from encoders.tvl import FrozenTVLEncoder
        model = FrozenTVLEncoder(cfg['model']['checkpoint'])
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device).eval()
    transform = image_transform(cfg)
    root = Path(cfg['features']['cache_dir'])
    root.mkdir(parents=True, exist_ok=True)
    groups = [(None, frame)] if is_tacquad else frame.groupby(['sensor', 'split'], sort=True)
    calibration = {'features': [], 'sensors': [], 'sample_ids': []}
    for group, rows in groups:
        row_ids = torch.tensor(rows.index.to_numpy())
        rows = rows.reset_index(drop=True)
        loader = DataLoader(Images(rows, args.image_root, transform, pair_previous),
            batch_size=cfg['features']['batch_size'], shuffle=False,
            num_workers=cfg['features']['num_workers'], pin_memory=device.type == 'cuda')
        output = {'penultimate': [], 'projected': []}
        with torch.inference_mode():
            for images in loader:
                images = images.to(device, non_blocking=True)
                if backbone == 'sparsh' and not pair_previous:
                    images = torch.cat((images, images), dim=1)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=device.type == 'cuda' and cfg['features']['amp']):
                    views = model.forward_views(images)
                for view in output:
                    output[view].append(views[view].half().cpu())
        artifact = {view: torch.cat(values) for view, values in output.items()}
        artifact.update(labels=torch.tensor(rows['label'].to_numpy(), dtype=torch.long),
                        encoder_frozen=True, backbone_gradient_updates=0)
        if is_tacquad:
            artifact.update(backbone_frozen=True, trainable_backbone_parameters=0)
            torch.save(artifact, root / f'{backbone}.pt')
            manifest = Path(cfg['data']['manifest'])
            manifest.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(manifest, index=False)
        elif cfg['dataset'] == 'sitr':
            sensor, split = group
            if split == 'train_calibration':
                if 'sample_id' not in rows:
                    raise ValueError('Calibration rows require sample_id (background=0, contacts=1..18)')
                calibration['features'].append(artifact['projected'])
                calibration['sensors'].append(torch.full((len(rows),), int(sensor), dtype=torch.long))
                calibration['sample_ids'].append(torch.tensor(rows['sample_id'].to_numpy(), dtype=torch.long))
                continue
            if split not in ('train', 'test'):
                raise ValueError('SITR split must be train, test, or train_calibration')
            population = root / 'population'
            population.mkdir(exist_ok=True)
            name = f'{split}_sensor_{int(sensor):04d}.pt'
            torch.save(dict(features=artifact['projected'], labels=artifact['labels'],
                            encoder_frozen=True), root / name)
            torch.save(artifact, population / name)
        else:
            sensor, split = group
            artifact['row_ids'] = row_ids
            torch.save(artifact, root / f'{sensor}_{split}.pt')
    if calibration['features']:
        artifact = {key: torch.cat(values) for key, values in calibration.items()}
        artifact.update(encoder_frozen=True, split='train_set')
        torch.save(artifact, root / 'train_calibration.pt')


if __name__ == '__main__':
    main()
