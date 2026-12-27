"""Server-side FedTAP, following Algorithm 1, including the seven Table 4 ablations.

Updates are local parameters minus global parameters. The clean anchor points
downhill. No attack identity or ground-truth client labels enter this module.
"""

import torch
from torch import Tensor

from fedtap.config import ABLATIONS, Trust

from .purification import purify_and_aggregate
from .reference import Reference
from .trust import infer_trust


def validate_updates(updates: list[Tensor], ids: list[int]) -> None:
    if not updates or len(updates) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Provide exactly one update per distinct client")
    first = updates[0]
    if (
        first.ndim != 1
        or not first.numel()
        or first.dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Updates must be nonempty float32/float64 vectors")
    if any(
        u.shape != first.shape or u.device != first.device or u.dtype != first.dtype
        for u in updates
    ):
        raise ValueError("All updates must share dimension, dtype and device")
    if not torch.stack([u.norm() for u in updates]).isfinite().all():
        raise ValueError("Non-finite client norm")


class FedTAP:
    """Stateful server aggregation for one federated optimization trajectory.

    Reuse the instance across communication rounds. The server retains one
    reference direction and a scalar trust value for each observed client ID.
    """

    def __init__(self, params: Trust | None = None, variant: str = "full"):
        params = params or Trust()
        if variant not in ABLATIONS:
            raise ValueError(variant)
        self.p = params
        self.variant = variant
        self.reference: Tensor | None = None
        self.trust: dict[int, float] = {}

    @torch.no_grad()
    def aggregate(
        self,
        updates: list[Tensor],
        ids: list[int],
        anchor: Tensor | None,
        scatter: bool = False,
    ) -> tuple[Tensor, dict]:
        """Aggregate one round and advance the temporal reference.

        Supply a list of flattened parameter deltas and their stable client IDs
        in matching order. The anchor is the negative loss gradient on the
        server's clean root set, flattened in the same parameter order.

        Return the global parameter delta and diagnostics in input order.
        With scatter=True the diagnostics also contain cosine coordinates
        before and after purification when contribution scoring is active.
        """
        validate_updates(updates, ids)
        p = self.p

        if anchor is None and self.variant != "no_contrib":
            raise ValueError("FedTAP requires a clean descent anchor")
        if anchor is not None:
            validate_updates([updates[0], anchor], [0, 1])
        if self.variant == "no_contrib":
            anchor = None

        temporal = self.variant != "no_temporal_ref"
        frame = Reference.resolve(updates, self.reference if temporal else None, p)
        axes = frame.axes(anchor, p.eps)
        prior = [self.trust.get(cid, p.initial) for cid in ids]
        estimate = infer_trust(updates, frame, axes, prior, p, self.variant)
        delta, stats = purify_and_aggregate(
            updates,
            frame,
            estimate,
            p,
            self.variant,
            trace_axes=axes if scatter else None,
        )

        # Commit both states only after a valid aggregate. Absent IDs are untouched.
        theta = estimate.theta.tolist()
        if temporal:
            self.reference = frame.advance(delta, p)
        self.trust.update(zip(ids, theta))
        return delta, {
            "theta": theta,
            "cred": estimate.credibility.tolist(),
            "risk": estimate.risk.tolist(),
            "k": frame.salient.numel(),
            **stats,
        }
