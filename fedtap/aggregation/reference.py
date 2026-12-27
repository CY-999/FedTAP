"""Temporal Reference Anchoring (§3.1, Algorithm 1, lines 1–3 and 22)."""

from dataclasses import dataclass
from math import ceil

from torch import Tensor

from fedtap.config import Trust


def unit(x: Tensor, eps: float) -> Tensor:
    return x / (x.norm() + eps)


@dataclass(frozen=True)
class Alignment:
    """Normalized axes for comparing raw and purified updates (Eqs. 9 and 11)."""

    reference: Tensor
    task: Tensor | None

    def measure(self, update: Tensor, eps: float) -> tuple[Tensor, Tensor | None]:
        direction = unit(update, eps)
        temporal = direction.dot(self.reference).clamp(-1.0, 1.0)
        task = None if self.task is None else direction.dot(self.task).clamp(-1.0, 1.0)
        return temporal, task


@dataclass(frozen=True)
class Reference:
    """Shared frame for scoring and purification, fixed within one round."""

    direction: Tensor
    salient: Tensor

    @classmethod
    def resolve(cls, updates: list[Tensor], previous: Tensor | None, p: Trust):
        ref = previous
        sample = updates[0]
        if ref is not None and (
            ref.shape != sample.shape
            or ref.device != sample.device
            or ref.dtype != sample.dtype
        ):
            raise ValueError("Reinitialize FedTAP for a new model, device or dtype")
        if ref is None or not ref.norm():
            ref = unit(sum(updates) / len(updates), p.eps)
        d = ref.numel()
        k = min(d, max(p.k_min, min(p.k_max, ceil(p.rho * d))))
        return cls(ref, ref.abs().topk(k, sorted=False).indices)

    def axes(self, anchor: Tensor | None, eps: float) -> Alignment:
        """Normalize the two shared axes once for the entire cohort."""
        return Alignment(
            unit(self.direction, eps), None if anchor is None else unit(anchor, eps)
        )

    def advance(self, delta: Tensor, p: Trust) -> Tensor:
        """Update the direction with the normalized final aggregate (Eq. 2)."""
        return unit(
            p.beta_ref * self.direction + (1 - p.beta_ref) * unit(delta, p.eps), p.eps
        )
