"""Binary logistic regression on downloaded UCI Wisconsin Diagnostic Breast Cancer."""
import torch
from torch import nn
from torch.utils.data import TensorDataset


def build(root):
    data = torch.load(root / 'samples.pt', weights_only=True)
    return nn.Linear(30, 2), TensorDataset(data['train_x'], data['train_y']), data


def loss(model, batch):
    x, y = batch
    return nn.functional.cross_entropy(model(x), y)


def evaluate(model, data, root, output):
    with torch.no_grad():
        scores = model(data['test_x'])
        y = data['test_y']
        p = scores.argmax(1)
        tp = ((p == 1) & (y == 1)).sum().item()
        fp = ((p == 1) & (y == 0)).sum().item()
        fn = ((p == 0) & (y == 1)).sum().item()
        precision, recall = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return dict(accuracy=(p == y).float().mean().item(),
                    validation_loss=nn.functional.cross_entropy(scores, y).item(),
                    precision=precision, recall=recall,
                    f1=2 * precision * recall / max(1e-12, precision + recall),
                    evaluation_samples=len(y))
