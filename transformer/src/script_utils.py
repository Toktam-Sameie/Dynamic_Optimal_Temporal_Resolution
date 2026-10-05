"""Shared functions for script_utils (deduplicated from the original scripts)."""
import numpy as np
import random
import torch
import glob
import os
from sklearn.linear_model import LogisticRegression
from data import SessionData
import torch.nn.functional as F
from model import collate_tokens
from model import spikes_to_tokens


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def session_id_from_dirname(dirname):
    return dirname.split("_HVA_")[0]


def condition_dirs(pattern):
    dirs = sorted(glob.glob(pattern))
    return [
        d for d in dirs
        if "multisession" not in os.path.basename(d) and "randinit" not in os.path.basename(d)
    ]


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _row_col_metrics(pred: np.ndarray, row_true: np.ndarray, col_true: np.ndarray, n_col_classes: int) -> dict:
    row_pred, col_pred = np.divmod(pred, n_col_classes)
    return {
        "location_acc": float(((row_pred == row_true) & (col_pred == col_true)).mean()),
        "row_acc": float((row_pred == row_true).mean()),
        "col_acc": float((col_pred == col_true).mean()),
    }


def run_logreg_baseline(d: SessionData, splits) -> dict:
    # Feature = total spike count per neuron over the 250ms trial (collapses
    # all temporal structure -- a decoder that only beats this is actually
    # using timing information, not just overall firing rate per neuron).
    X = d.spikes.sum(axis=2).astype(np.float32)  # (n_trials, n_neurons)
    y = d.combined_labels()

    clf = LogisticRegression(max_iter=2000, multi_class="multinomial")
    clf.fit(X[splits.train], y[splits.train])

    out = {}
    for name, idx in [("train", splits.train), ("val", splits.val), ("test", splits.test)]:
        pred = clf.predict(X[idx])
        out[name] = _row_col_metrics(pred, d.row_labels[idx], d.col_labels[idx], d.n_col_classes)
    return out


def make_batches(indices: np.ndarray, batch_size: int, rng: np.random.Generator):
    order = rng.permutation(indices)
    for i in range(0, len(order), batch_size):
        yield order[i : i + batch_size]


@torch.no_grad()
def evaluate(model, d: SessionData, indices: np.ndarray, batch_size: int, device):
    model.eval()
    n_total, loss_sum = 0, 0.0
    all_pred = []
    combined_labels = d.combined_labels()
    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        spikes = torch.from_numpy(d.spikes[idx].astype(np.float32)).to(device)
        labels = torch.from_numpy(combined_labels[idx]).to(device)
        batch = collate_tokens(spikes_to_tokens(spikes, t0_ms=d.t0_ms))
        batch = {k: v.to(device) for k, v in batch.items()}
        logits, _ = model(d.session_id, batch)
        loss_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        all_pred.append(logits.argmax(-1).cpu().numpy())
        n_total += len(idx)
    pred = np.concatenate(all_pred)
    metrics = _row_col_metrics(pred, d.row_labels[indices], d.col_labels[indices], d.n_col_classes)
    metrics["loss"] = loss_sum / n_total
    return metrics


def _loss(main_logits, step_logits, labels, aux_weight: float):
    main_loss = F.cross_entropy(main_logits, labels)
    # step_logits: (B, T, n_classes) -- same label broadcast to every timestep,
    # see module docstring: no per-timestep ground truth exists.
    T = step_logits.shape[1]
    aux_loss = F.cross_entropy(
        step_logits.reshape(-1, step_logits.shape[-1]),
        labels.unsqueeze(1).expand(-1, T).reshape(-1),
    )
    return main_loss + aux_weight * aux_loss, main_loss, aux_loss
