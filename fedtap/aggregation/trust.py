"""Credibility and Trust Inference (§3.2, Algorithm 1, lines 4–14)."""

from dataclasses import dataclass

import torch
from torch import Tensor

from fedtap.config import Trust

from .reference import Alignment, Reference


@dataclass(frozen=True)
class TrustEstimate:
    """Per-participant quantities in input order, before committing server state."""

    theta: Tensor
    credibility: Tensor
    risk: Tensor
    alignment: Tensor
    contribution: Tensor | None


def robust_z(x: Tensor, eps: float) -> Tensor:
    """Standardize a deviation within the current cohort (Eq. 12)."""
    center = x.median()
    return (x - center) / (1.4826 * (x - center).abs().median() + eps)


def infer_trust(
    updates: list[Tensor],
    frame: Reference,
    axes: Alignment,
    prior: list[float],
    p: Trust,
    variant: str,
) -> TrustEstimate:
    """Compare updates to the shared trajectory and the clean task direction."""
    ref, idx = frame.direction, frame.salient
    signs = ref[idx].sign()
    temporal, task = zip(*(axes.measure(u, p.eps) for u in updates))
    cos = torch.stack(temporal)
    sign = torch.stack([(u[idx].sign() != signs).to(ref.dtype).mean() for u in updates])
    contrib = torch.stack(task) if axes.task is not None else None

    risk = torch.zeros_like(cos)
    if variant != "no_cos":
        risk.add_(robust_z(1 - cos, p.eps), alpha=p.w_cos)
    if variant != "no_sign":
        risk.add_(robust_z(sign, p.eps), alpha=p.w_sign)
    if contrib is not None:
        risk.add_(robust_z(1 - contrib, p.eps), alpha=p.w_contrib)
    risk.clamp_(-p.z_max, p.z_max)
    cred = torch.sigmoid(-risk / p.temperature)

    # Hysteresis slows recovery only when a low-trust client gains trust.
    old = cred.new_tensor(prior)
    theta = p.beta_theta * old + (1 - p.beta_theta) * cred
    theta = torch.where(
        (old < p.hysteresis) & (theta > old),
        old + p.recovery * (theta - old),
        theta,
    )
    return TrustEstimate(theta, cred, risk, cos, contrib)
