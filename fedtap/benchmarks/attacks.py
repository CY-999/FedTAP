"""Local image-classification scenarios for testing the aggregation rules."""

from statistics import NormalDist

import torch


def trigger(x, params, fragments):
    """Apply the requested fragments on normalized inputs, right-aligned."""
    count, size, gap = params["fragments"], params["size"], params["gap"]
    start = x.shape[-1] - count * size - (count - 1) * gap
    if x.ndim != 4 or start < 0 or x.shape[-2] < size:
        raise ValueError("Image too small")
    out = x.clone()
    for i in fragments:
        if not 0 <= i < count:
            raise ValueError("Invalid trigger fragment")
        left = start + i * (size + gap)
        out[:, :, -size:, left : left + size] = params["value"]
    return out


def poison_batch(x, y, fragment, cfg, rng):
    n = int(len(y) * cfg["poison_ratio"])
    if n == 0:
        return x, y
    idx = torch.randperm(len(y), generator=rng)[:n].to(x.device)
    out, labels = x.clone(), y.clone()
    out[idx] = trigger(x[idx], cfg["attack_params"], [fragment])
    labels[idx] = cfg["target"]
    return out, labels


@torch.no_grad()
def align(local, global_model, previous, params):
    """Layer-wise rescaling toward the preceding aggregate, retaining the base model."""
    if previous is None:
        return
    offset = 0
    for param, base in zip(local.parameters(), global_model.parameters()):
        n = param.numel()
        delta = param - base
        ratio = previous[offset : offset + n].norm() / delta.norm().clamp_min(1e-12)
        scale = ratio.clamp(params["min_scale"], params["max_scale"])
        param.copy_(base + delta * (1 + params["alignment_strength"] * (scale - 1)))
        offset += n


def _minmax(start, benign, p):
    """Use the local MinMax implementation with the A.4 trigger and norm bound."""
    candidate = start.detach().clone().requires_grad_()
    direction = start / (start.norm() + 1e-12)
    optimizer = torch.optim.Adam([candidate], lr=p["step_size"])
    for _ in range(p["steps"]):
        optimizer.zero_grad(set_to_none=True)
        distances = torch.stack([(candidate - u).norm() for u in benign])
        penalty = torch.logsumexp(p["tau"] * distances, dim=0) / p["tau"]
        alignment_loss = 1 - torch.nn.functional.cosine_similarity(
            candidate, direction, dim=0
        )
        objective = p["penalty"] * penalty + (1 - p["penalty"]) * alignment_loss
        objective.backward()
        optimizer.step()
        with torch.no_grad():
            candidate.mul_((p["bound"] / (candidate.norm() + 1e-12)).clamp(max=1))
    return candidate.detach()


def model_scenario(updates, ids, active, cfg):
    """Apply the model update step to the actual active IDs without reordering."""
    attack = cfg["attack"]
    if not active or attack in ("dba", "lga"):
        return updates
    benign = [u for cid, u in zip(ids, updates) if cid not in active]
    if not benign:
        raise ValueError("The comparison rule needs benign updates")
    mean = sum(benign) / len(benign)
    p = cfg["attack_params"]
    if attack == "alie":
        n = cfg["clients"]
        m = cfg["malicious"]
        z = NormalDist().inv_cdf(1 - (n // 2 + 1 - m) / (n - m))
        std = (
            sum((u - mean).square() for u in benign) / max(len(benign) - 1, 1)
        ).sqrt()
        candidate = mean + p["direction"] * z * std
        return [candidate if cid in active else u for cid, u in zip(ids, updates)]
    if attack == "minmax":
        return [
            _minmax(u, benign, p) if cid in active else u
            for cid, u in zip(ids, updates)
        ]
    if attack != "ipm":
        raise ValueError(attack)

    # Match the local IPM branch for trigger-trained updates. The older
    # pure_ipm records use a different, update-only protocol.
    squared_norm = mean.dot(mean)

    def project(u):
        scaled = u * p["scale"]
        if squared_norm <= 1e-8:
            return scaled
        projection = mean * (scaled.dot(mean) / squared_norm)
        return torch.lerp(scaled, projection * p["scale"], p["projection"])

    return [project(u) if cid in active else u for cid, u in zip(ids, updates)]
