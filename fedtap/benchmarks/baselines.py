"""Server-side comparisons, including local FLAME, FoolsGold and FLShield variants."""

from collections import defaultdict, deque
from copy import deepcopy
from math import ceil

import torch
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from fedtap.aggregation import validate_updates


def weighted(updates, weights):
    result = torch.zeros_like(updates[0])
    for u, w in zip(updates, weights):
        result.add_(u * w)
    return result


def similarity(updates):
    norms = torch.stack([u.norm() for u in updates]).clamp_min(1e-12)
    gram = torch.stack([torch.stack([u.dot(v) for v in updates]) for u in updates])
    return (gram / (norms[:, None] * norms[None, :])).clamp(-1, 1)


@torch.no_grad()
def root_loss(model, loader):
    model.eval()
    total = 0.0
    seen = 0
    device = next(model.parameters()).device
    for x, y in loader:
        total += F.cross_entropy(
            model(x.to(device)), y.to(device), reduction="sum"
        ).item()
        seen += len(y)
    if not seen:
        raise ValueError("Empty root")
    return total / seen


class Baseline:
    def __init__(self, cfg):
        self.name = cfg["defense"]
        self.params = cfg["defense_params"]
        if self.name == "foolsgold":
            self.history = defaultdict(lambda: deque(maxlen=self.params["history"]))

    @torch.no_grad()
    def aggregate(self, updates, ids, anchor=None, model=None, root=None):
        validate_updates(updates, ids)
        p = self.params
        n = len(ids)
        if self.name == "trimmedmean":
            k = int(p["trim"] * n)
            # Keep the sort workspace bounded for ResNet-18.
            result = torch.empty_like(updates[0])
            for chunk in result.split(65536):
                start = chunk.storage_offset() - result.storage_offset()
                block = torch.stack([u[start : start + len(chunk)] for u in updates])
                chunk.copy_(block.sort(dim=0).values[k : n - k].mean(0))
            return result, {"trimmed_each_side": k}
        if self.name == "rfa":
            center = sum(updates) / n
            for i in range(p["max_iter"]):
                distances = torch.stack([(u - center).norm() for u in updates])
                inv = distances.clamp_min(p["distance_floor"]).reciprocal()
                new = weighted(updates, inv / inv.sum())
                if (center - new).norm() < p["tolerance"]:
                    return new, {"iterations": i + 1, "converged": True}
                center = new
            return center, {"iterations": i + 1, "converged": False}
        if self.name == "fltrust":
            if anchor is None:
                raise ValueError("FLTrust needs the server update")
            norms = torch.stack([u.norm() for u in updates]).clamp_min(1e-12)
            scores = torch.stack([u.dot(anchor) for u in updates]) / (
                norms * anchor.norm().clamp_min(1e-12)
            )
            scores[scores < p["threshold"]] = 0
            if not scores.sum():
                return anchor, {"root_only": True}
            weights = scores / scores.sum()
            return weighted(updates, weights * anchor.norm() / norms), {
                "weights": weights.tolist(),
                "root_only": False,
            }
        if self.name == "flshield":
            if model is None or root is None:
                raise ValueError("FLShield needs a root set and model")
            params = parameters_to_vector(model.parameters())
            trial = deepcopy(model)
            losses = []
            for update in updates:
                vector_to_parameters(params + update, trial.parameters())
                losses.append(root_loss(trial, root))
            losses = updates[0].new_tensor(losses)
            med = losses.median()
            passed = losses <= med + 2 * (losses - med).abs().median()
            keep = min(ceil(p["keep"] * n), int(passed.sum()))
            chosen = losses.argsort()[:keep].tolist()
            selected = [updates[i] for i in chosen]
            norms = torch.stack([u.norm() for u in selected])
            cap = p["clip"] * norms.median() + 1e-12
            return weighted(selected, (cap / (norms + 1e-12)).clamp(max=1.0) / keep), {
                "kept": [ids[i] for i in chosen]
            }
        if self.name == "flame":
            distance = (1 - similarity(updates)).fill_diagonal_(0).mean(1)
            med = distance.median()
            keep = distance <= med + p["mad_factor"] * (distance - med).abs().median()
            return weighted(updates, keep / keep.sum()), {
                "kept": [c for c, b in zip(ids, keep.tolist()) if b]
            }
        if self.name == "foolsgold":
            # Key history by client, not by the changing order of round participants.
            if model is None:
                raise ValueError("FoolsGold needs classifier dimensions")
            width = sum(v.numel() for v in model.fc.parameters())
            for cid, u in zip(ids, updates):
                self.history[cid].append(u[-width:].clone())
            memory = [sum(self.history[c]) for c in ids]
            maximum = similarity(memory).fill_diagonal_(0).amax(1)
            scores = torch.where(maximum > 0.9, p["learning_rate"], 1.0)
            weights = scores / scores.sum()
            return weighted(updates, weights), {"weights": weights.tolist()}
        raise ValueError(self.name)
