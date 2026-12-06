"""Actual YOLO11n object detection, with native Ultralytics held-out validation."""
from pathlib import Path
import torch
from PIL import Image
from torch.utils.data import Dataset


class DetectionData(Dataset):
    def __init__(self, root):
        self.root = root
        self.images = sorted((root / 'train/images').glob('*.jpg'))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        # Explicit square resize: YOLO normalized labels remain valid under stretch.
        import numpy as np
        x = torch.from_numpy(np.array(Image.open(image).convert('RGB').resize((160, 160))).copy())
        x = x.permute(2, 0, 1).float() / 255.
        label = self.root / 'train/labels' / (image.stem + '.txt')
        lines = [list(map(float, s.split())) for s in label.read_text().splitlines() if s.strip()] if label.exists() else []
        targets = torch.tensor(lines, dtype=torch.float32).reshape(-1, 5)
        return x, targets


def collate(batch):
    images, labels = zip(*batch)
    return dict(img=torch.stack(images),
                cls=torch.cat([v[:, :1] for v in labels]),
                bboxes=torch.cat([v[:, 1:] for v in labels]),
                batch_idx=torch.cat([torch.full((len(v),), i) for i, v in enumerate(labels)]))


def build(root):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    model = YOLO(str(root / 'yolo11n.pt')).model
    model.args = get_cfg()
    # YOLO's inference loader freezes weights; match DetectionTrainer's policy.
    for name, parameter in model.named_parameters():
        parameter.requires_grad_('.dfl.' not in name)
    model.train()
    return model, DetectionData(root), None


def loss(model, batch):
    value, components = model(batch)
    # Ultralytics returns batch-scaled loss; normalize before DDP averaging.
    return value.sum() / len(batch['img'])


def evaluate(model, data, root, output):
    # Ultralytics 8.3's validator treats any inherited RANK as a CUDA rank,
    # even when device='cpu'. Validate in an explicitly standalone CPU process.
    import json
    import os
    import subprocess
    import sys
    env={k:v for k,v in os.environ.items() if k not in
         {'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','GROUP_RANK','NODE_RANK'}
         and not k.startswith('TORCHELASTIC_')}
    subprocess.run([sys.executable,'-m','benchmark.models.heavy_yolo11n',
                    '--evaluate',str(root),str(output)],env=env,check=True,timeout=180)
    return json.loads((output/'evaluation_metrics.json').read_text())


def evaluate_standalone(root, output):
    import json
    import yaml
    from ultralytics import YOLO
    wrapper = YOLO(str(root / 'yolo11n.pt'))
    wrapper.model.load_state_dict(torch.load(output/'model.pt',map_location='cpu',weights_only=True))
    spec = dict(path=str(root), train='train/images', val='test/images',
                names=wrapper.model.names)
    spec_path = output / 'evaluation.yaml'
    spec_path.write_text(yaml.safe_dump(spec))
    metrics = wrapper.val(data=str(spec_path), imgsz=160, batch=4, device='cpu',
                          workers=0, plots=False, save_json=False, verbose=False,
                          project=str(output), name='validation', exist_ok=True)
    result = dict(map50=float(metrics.box.map50), map50_95=float(metrics.box.map),
                precision=float(metrics.box.mp), recall=float(metrics.box.mr),
                evaluation_samples=len(list((root / 'test/images').glob('*.jpg'))),
                inference_ms_per_image=float(metrics.speed['inference']),
                preprocessing_ms_per_image=float(metrics.speed['preprocess']),
                postprocessing_ms_per_image=float(metrics.speed['postprocess']))
    (output/'evaluation_metrics.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':
    import argparse
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'vendor'))
    parser=argparse.ArgumentParser();parser.add_argument('--evaluate',nargs=2,required=True)
    args=parser.parse_args()
    print(evaluate_standalone(*(Path(v) for v in args.evaluate)),flush=True)
