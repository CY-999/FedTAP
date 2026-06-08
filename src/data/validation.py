
import torch
import numpy as np
from typing import Dict, Any
from torch.utils.data import Dataset, DataLoader, Subset


def _get_labels(dataset: Dataset) -> np.ndarray:
    if hasattr(dataset, 'get_all_labels'):
        return np.asarray(dataset.get_all_labels())
    if hasattr(dataset, 'targets'):
        return np.asarray(dataset.targets)
    return np.array([dataset[i][1] for i in range(len(dataset))])


def _make_loader(dataset: Dataset, selected_indices, class_counts: Dict[int, int], config: Dict[str, Any]) -> DataLoader:
    val_dataset = Subset(dataset, selected_indices)
    loader = DataLoader(
        val_dataset,
        batch_size=int(config.get('batch_size', 64)),
        shuffle=False,
        num_workers=int(config.get('num_workers', 2)),
        pin_memory=bool(config.get('pin_memory', True))
    )
    loader.root_sampling = str(config.get('sampling', 'balanced'))
    loader.root_class_counts = dict(sorted(class_counts.items()))
    loader.root_total_samples = int(len(selected_indices))
    return loader


def _balanced_indices(labels: np.ndarray, num_samples_per_class: int):
    selected_indices = []
    class_counts = {}
    for k in sorted(np.unique(labels).tolist()):
        idx_k = np.where(labels == k)[0]
        if len(idx_k) >= num_samples_per_class:
            selected = np.random.choice(idx_k, num_samples_per_class, replace=False)
        else:
            selected = idx_k
        selected = selected.tolist()
        selected_indices.extend(selected)
        class_counts[int(k)] = int(len(selected))
    return selected_indices, class_counts


def _dirichlet_indices(labels: np.ndarray, config: Dict[str, Any]):
    classes = sorted(np.unique(labels).tolist())
    num_classes = len(classes)
    total_samples = int(config.get('total_samples', config.get('root_set_size', 200)))
    alpha = float(config.get('dirichlet_alpha', config.get('alpha', 0.1)))
    min_per_class = int(config.get('min_samples_per_class', 0))
    seed = config.get('seed', None)
    rng = np.random.default_rng(None if seed is None else int(seed))

    if total_samples <= 0:
        raise ValueError(f"total_samples must be positive for Dirichlet root sampling; got {total_samples}.")
    if alpha <= 0:
        raise ValueError(f"dirichlet_alpha must be positive; got {alpha}.")
    if min_per_class * num_classes > total_samples:
        raise ValueError(
            f"min_samples_per_class={min_per_class} is too large for "
            f"total_samples={total_samples}, num_classes={num_classes}."
        )

    probs = rng.dirichlet(np.full(num_classes, alpha, dtype=float))
    remaining = total_samples - min_per_class * num_classes
    counts = rng.multinomial(remaining, probs) + min_per_class

    caps = np.array([int(np.sum(labels == k)) for k in classes], dtype=int)
    counts = np.minimum(counts, caps)
    deficit = total_samples - int(np.sum(counts))
    while deficit > 0:
        room = caps - counts
        candidates = np.where(room > 0)[0]
        if candidates.size == 0:
            break
        probs = room[candidates] / float(np.sum(room[candidates]))
        chosen = rng.choice(candidates, p=probs)
        counts[chosen] += 1
        deficit -= 1

    selected_indices = []
    class_counts = {}
    for class_idx, k in enumerate(classes):
        count = int(counts[class_idx])
        idx_k = np.where(labels == k)[0]
        if count > 0:
            selected = rng.choice(idx_k, count, replace=False).tolist()
            selected_indices.extend(selected)
        class_counts[int(k)] = count

    rng.shuffle(selected_indices)
    return selected_indices, class_counts


def create_validation_loader(dataset: Dataset, config: Dict[str, Any]) -> DataLoader:

    sampling = str(config.get('sampling', 'balanced')).lower()
    num_samples_per_class = int(config.get('num_samples_per_class', 20))
    labels = _get_labels(dataset)

    if sampling in {'balanced', 'class_balanced', 'class-balanced'}:
        selected_indices, class_counts = _balanced_indices(labels, num_samples_per_class)
    elif sampling in {'dirichlet', 'imbalanced'}:
        selected_indices, class_counts = _dirichlet_indices(labels, config)
    else:
        raise ValueError(f"Unknown validation/root sampling mode: {sampling}")

    return _make_loader(dataset, selected_indices, class_counts, {**config, 'sampling': sampling})
