"""Download real datasets and pretrained weights; publish benchmark-only NFS inputs."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import random
import shutil
import tarfile
import urllib.request
import zipfile

import numpy as np
import torch

BASE = Path(__file__).resolve().parent


def download(url, name, md5=None):
    path = BASE / 'data' / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print('Downloading', url, flush=True)
        with urllib.request.urlopen(url, timeout=120) as source, path.open('wb') as target:
            shutil.copyfileobj(source, target)
    if md5 and hashlib.md5(path.read_bytes()).hexdigest() != md5:
        raise ValueError('Download checksum mismatch: ' + str(path))
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', default='/opt/optimus/datasets')
    args = parser.parse_args()
    torch.set_num_threads(4)
    provenance = {}
    dest = Path(args.dataset_root)
    roots = {name: dest / ('benchmark_' + name) / 'v1'
             for name in ('nano_lr', 'medium_resnet18', 'heavy_yolo11n')}
    for root in roots.values():
        root.mkdir(parents=True, exist_ok=True)

    url = 'https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip'
    source = download(url, 'wdbc.zip')
    with zipfile.ZipFile(source) as archive:
        rows = [line.split(',') for line in archive.read('wdbc.data').decode().splitlines() if line]
    x = torch.tensor([[float(v) for v in row[2:]] for row in rows])
    y = torch.tensor([int(row[1] == 'M') for row in rows])
    order = torch.randperm(len(y), generator=torch.Generator().manual_seed(2026))
    train, test = order[:450], order[450:]
    mean, std = x[train].mean(0), x[train].std(0).clamp_min(1e-8)
    torch.save(dict(train_x=(x[train]-mean)/std, train_y=y[train],
                    test_x=(x[test]-mean)/std, test_y=y[test],
                    train_indices=train, test_indices=test), roots['nano_lr'] / 'samples.pt')
    provenance['nano_lr'] = dict(source=url, download_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                 train=450, test=len(test), positive_class='malignant', seed=2026)

    url = 'https://huggingface.co/datasets/MIT-OL-AI-D/cifar-10-python/resolve/main/cifar-10-python.tar.gz'
    source = download(url, 'cifar10.tar.gz', 'c58f30108f718f92721af3b95e74349a')
    with tarfile.open(source) as archive:
        def read(name):
            return pickle.load(archive.extractfile('cifar-10-batches-py/' + name), encoding='bytes')
        batches = [read('data_batch_' + str(i)) for i in range(1, 6)]
        test_batch = read('test_batch')
    train_x = np.concatenate([b[b'data'] for b in batches])
    train_y = np.concatenate([b[b'labels'] for b in batches])
    test_x, test_y = test_batch[b'data'], np.asarray(test_batch[b'labels'])
    rng = np.random.default_rng(2026)
    # Balanced 600/300 subsets from the official disjoint train/test partitions.
    train_idx = np.concatenate([rng.choice(np.where(train_y == c)[0], 60, replace=False) for c in range(10)])
    test_idx = np.concatenate([rng.choice(np.where(test_y == c)[0], 30, replace=False) for c in range(10)])
    def normalize(array):
        x = torch.from_numpy(array.copy()).reshape(-1, 3, 32, 32).float()/255
        return (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    torch.save(dict(train_x=normalize(train_x[train_idx]), train_y=torch.tensor(train_y[train_idx]),
                    test_x=normalize(test_x[test_idx]), test_y=torch.tensor(test_y[test_idx]),
                    train_indices=torch.tensor(train_idx), test_indices=torch.tensor(test_idx)),
               roots['medium_resnet18'] / 'samples.pt')
    from torchvision.models import ResNet18_Weights
    weight_url = ResNet18_Weights.IMAGENET1K_V1.url
    weights = download(weight_url, 'resnet18-initial.pt')
    shutil.copy2(weights, roots['medium_resnet18'] / 'initial.pt')
    provenance['medium_resnet18'] = dict(source=url, md5='c58f30108f718f92721af3b95e74349a',
        train=600, test=300, seed=2026, image_size=32, pretrained=weight_url)

    url = 'https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip'
    source = download(url, 'coco128.zip')
    with zipfile.ZipFile(source) as archive:
        names = sorted(n for n in archive.namelist() if '/images/train2017/' in n and n.endswith('.jpg'))
        random.Random(2026).shuffle(names)
        for i, name in enumerate(names):
            split = 'train' if i < 96 else 'test'
            root = roots['heavy_yolo11n'] / split
            (root / 'images').mkdir(parents=True, exist_ok=True)
            (root / 'labels').mkdir(parents=True, exist_ok=True)
            (root / 'images' / Path(name).name).write_bytes(archive.read(name))
            label = name.replace('/images/', '/labels/').replace('.jpg', '.txt')
            (root / 'labels' / Path(label).name).write_bytes(archive.read(label) if label in archive.namelist() else b'')
    weights = download('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt', 'yolo11n.pt')
    shutil.copy2(weights, roots['heavy_yolo11n'] / 'yolo11n.pt')
    provenance['heavy_yolo11n'] = dict(source=url, download_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        train=96, test=32, seed=2026, image_size=160, pretrained='yolo11n.pt',
        split='Fixed shuffled disjoint images; COCO128 is part of COCO training and pretrained weights may have seen it.')
    for name, root in roots.items():
        provenance[name]['files'] = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in sorted(root.rglob('*')) if p.is_file() and p.name != 'manifest.json'}
    (BASE / 'data_provenance.json').write_text(json.dumps(provenance, indent=2))
    print('Prepared', json.dumps({k: str(v) for k,v in roots.items()}), flush=True)


if __name__ == '__main__':
    main()
