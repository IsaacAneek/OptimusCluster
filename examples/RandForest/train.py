"""
Random Forest local baseline & Optimus DDP compatibility check on UCI Wine Quality Red.

Optimus distributes PyTorch `nn.Module` models via Gloo Ring AllReduce over differentiable
parameters. Decision-tree ensembles (Random Forest / CART) do not have differentiable weights
or gradient tensors and therefore cannot execute under PyTorch DDP. This script downloads the
custom dataset, runs a single-node NumPy CART Random Forest baseline locally, and logs the
Optimus DDP compatibility status.
"""

from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from common import download_file, ensure_repo_on_syspath  # noqa: E402

ensure_repo_on_syspath(HERE)

DATASET_URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"


def prepare_dataset(data_dir: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = download_file(DATASET_URL, Path.home() / ".cache" / "optimus" / "downloads" / "wine_quality.zip")
    with zipfile.ZipFile(archive) as zf:
        lines = zf.read("winequality-red.csv").decode("utf-8").splitlines()[1:]
    arr = np.array([[float(v) for v in ln.split(";")] for ln in lines if ln.strip()], dtype=np.float32)
    rng = np.random.default_rng(2026)
    perm = rng.permutation(len(arr))
    train_idx, test_idx = perm[:1278], perm[1278:]
    return arr[train_idx, :11], arr[train_idx, 11], arr[test_idx, :11], arr[test_idx, 11]


class _Node:
    __slots__ = ("feat", "thresh", "left", "right", "value")

    def __init__(self, feat=None, thresh=None, left=None, right=None, value=None):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.value = value


def _fit_tree(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, depth: int = 0, max_depth: int = 6) -> _Node:
    if depth >= max_depth or len(y) < 12 or np.var(y) < 1e-8:
        return _Node(value=float(np.mean(y)))
    n_features = x.shape[1]
    feat_subset = rng.choice(n_features, size=max(1, int(np.sqrt(n_features))), replace=False)
    best_gain, best_f, best_t = 0.0, None, None
    parent_var = float(np.var(y)) * len(y)
    for f in feat_subset:
        vals = np.quantile(x[:, f], [0.2, 0.4, 0.6, 0.8])
        for t in np.unique(vals):
            mask = x[:, f] <= t
            n_l = int(mask.sum())
            n_r = len(y) - n_l
            if n_l < 4 or n_r < 4:
                continue
            loss = float(np.var(y[mask])) * n_l + float(np.var(y[~mask])) * n_r
            gain = parent_var - loss
            if gain > best_gain:
                best_gain, best_f, best_t = gain, int(f), float(t)
    if best_f is None:
        return _Node(value=float(np.mean(y)))
    mask = x[:, best_f] <= best_t
    return _Node(
        feat=best_f,
        thresh=best_t,
        left=_fit_tree(x[mask], y[mask], rng, depth + 1, max_depth),
        right=_fit_tree(x[~mask], y[~mask], rng, depth + 1, max_depth),
    )


def _predict_tree(node: _Node, x: np.ndarray) -> np.ndarray:
    if node.value is not None:
        return np.full(len(x), node.value, dtype=np.float32)
    mask = x[:, node.feat] <= node.thresh
    out = np.empty(len(x), dtype=np.float32)
    out[mask] = _predict_tree(node.left, x[mask])
    out[~mask] = _predict_tree(node.right, x[~mask])
    return out


def run_local_baseline(n_trees: int = 20, max_depth: int = 6) -> Dict[str, Any]:
    x_tr, y_tr, x_te, y_te = prepare_dataset(HERE / "data")
    rng = np.random.default_rng(2026)
    t0 = time.perf_counter()
    trees = []
    for _ in range(n_trees):
        idx = rng.integers(0, len(y_tr), size=len(y_tr))
        trees.append(_fit_tree(x_tr[idx], y_tr[idx], rng, max_depth=max_depth))
    train_s = time.perf_counter() - t0

    preds_tr = np.mean([_predict_tree(t, x_tr) for t in trees], axis=0)
    preds_te = np.mean([_predict_tree(t, x_te) for t in trees], axis=0)
    train_mse = float(np.mean((preds_tr - y_tr) ** 2))
    test_mse = float(np.mean((preds_te - y_te) ** 2))
    test_rmse = float(np.sqrt(test_mse))
    test_mae = float(np.mean(np.abs(preds_te - y_te)))
    ss_res = float(np.sum((preds_te - y_te) ** 2))
    ss_tot = float(np.sum((y_te - np.mean(y_te)) ** 2))
    r2 = 1.0 - ss_res / ss_tot

    print("\n--- [RandForest] Local Baseline & Optimus DDP Compatibility ---")
    print(f"  Dataset:          UCI Wine Quality Red ({len(y_tr)} train / {len(y_te)} test, 11 features)")
    print(f"  Model:            {n_trees}-tree CART Random Forest (max_depth={max_depth}, single-node CPU)")
    print(f"  Optimus DDP:      NOT COMPATIBLE (non-differentiable tree splits; no PyTorch nn.Module / Gloo AllReduce)")
    print(f"  Local Train Time: {train_s:.3f} s ({len(y_tr) / train_s:.1f} samples/s)")
    print(f"  Train MSE:        {train_mse:.4f} | Test MSE: {test_mse:.4f} | RMSE: {test_rmse:.4f} | MAE: {test_mae:.4f} | R2: {r2:.4f}")
    print("-" * 64)
    return {
        "train_s": train_s,
        "train_samples": int(len(y_tr)),
        "test_samples": int(len(y_te)),
        "throughput_samples_s": float(len(y_tr) / train_s),
        "train_mse": train_mse,
        "test_mse": test_mse,
        "rmse": test_rmse,
        "mae": test_mae,
        "r2": r2,
        "n_trees": n_trees,
        "max_depth": max_depth,
    }


if __name__ == "__main__":
    run_local_baseline()
