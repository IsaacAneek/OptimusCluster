"""Full-parameter ResNet-18 fine-tuning on fixed CIFAR-10 train/test subsets."""
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from torchvision.models import resnet18


def build(root):
    data = torch.load(root / 'samples.pt', weights_only=True)
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(root / 'initial.pt', weights_only=True))
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model, TensorDataset(data['train_x'], data['train_y']), data


def loss(model, batch):
    return nn.functional.cross_entropy(model(batch[0]), batch[1])


def evaluate(model, data, root, output):
    correct, total_loss, count, top5 = 0, 0., 0, 0
    with torch.no_grad():
        for x, y in DataLoader(TensorDataset(data['test_x'], data['test_y']), batch_size=12):
            scores = model(x)
            correct += (scores.argmax(1) == y).sum().item()
            top5 += (scores.topk(5, dim=1).indices == y[:, None]).any(1).sum().item()
            total_loss += nn.functional.cross_entropy(scores, y, reduction='sum').item()
            count += len(y)
    return dict(accuracy=correct/count, top5_accuracy=top5/count,
                validation_loss=total_loss/count, evaluation_samples=count)
