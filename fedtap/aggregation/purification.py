"""Purification-Based Aggregation (§3.3, Algorithm 1, lines 15–21)."""

import torch
from torch import Tensor

from fedtap.config import Trust

from .reference import Alignment, Reference
from .trust import TrustEstimate


def purify_and_aggregate(
    updates: list[Tensor],
    frame: Reference,
    estimate: TrustEstimate,
    p: Trust,
    variant: str,
    *,
    trace_axes: Alignment | None = None,
) -> tuple[Tensor, dict]:
    """Gate orthogonal residuals, clip their reconstructed updates, then weight."""
    ref, theta, eps = frame.direction, estimate.theta, p.eps
    denom = ref.dot(ref) + eps
    gate = torch.where(theta < p.isolation, 0.0, theta)

    def purify(i: int, u: Tensor) -> Tensor:
        if variant == "no_purify":
            return u
        projection = ref * (u.dot(ref) / denom)
        return torch.lerp(projection, u, gate[i])

    # Two passes avoid retaining a second full matrix of client updates.
    norms = torch.stack([purify(i, u).norm() for i, u in enumerate(updates)])
    bound = None if variant == "no_clip" else p.kappa * norms.median() + eps
    scales = (
        torch.ones_like(norms)
        if bound is None
        else (bound / (norms + eps)).clamp(max=1.0)
    )
    power = 1.0 if variant == "no_sharpen" else p.gamma
    weights = theta.clamp_min(0).pow(power) + eps
    weights /= weights.sum()

    delta = torch.zeros_like(ref)
    points = []
    for i, u in enumerate(updates):
        v = purify(i, u)
        delta.add_(v * (weights[i] * scales[i]))
        if trace_axes is not None and estimate.contribution is not None:
            temporal, task = trace_axes.measure(v, eps)
            points.append(
                torch.stack(
                    [
                        estimate.alignment[i],
                        estimate.contribution[i],
                        temporal,
                        task,
                    ]
                )
            )
    if not delta.norm().isfinite():
        raise ValueError("Non-finite aggregate")
    stats = {
        "weights": weights.tolist(),
        "clip_bound": None if bound is None else bound.item(),
        "clipped": int((scales < 1).sum()),
    }
    if points:
        stats["projection"] = torch.stack(points).tolist()
    return delta, stats
