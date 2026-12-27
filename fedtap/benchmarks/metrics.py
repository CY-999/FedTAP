"""Evaluate on the complete test split. Only non-target examples enter ASR."""

import torch

from fedtap.benchmarks.attacks import trigger


def rates_from_counts(counts: dict, attack: str) -> dict[str, float]:
    """Use one definition of clean accuracy and targeted ASR for scoring and replay."""
    total, correct = counts["total"], counts["correct"]
    non_target, hits = counts["non_target"], counts["hits"]
    expected = {"dba": {"asr_full", "asr_partial_2of4"}, "lga": {"asr_full"}}.get(
        attack, set()
    )
    if not isinstance(hits, dict) or set(hits) != expected:
        raise ValueError("Unexpected ASR metrics")
    if not all(type(n) is int for n in (total, correct, non_target, *hits.values())):
        raise ValueError("Expected integer counts")
    if total <= 0 or not 0 <= correct <= total:
        raise ValueError("Invalid clean accuracy counts")
    if not expected and non_target != 0:
        raise ValueError("Unexpected ASR denominator")
    if expected and not 0 < non_target <= total:
        raise ValueError("Invalid ASR denominator")
    if any(not 0 <= n <= non_target for n in hits.values()):
        raise ValueError("Invalid ASR hits")
    return {
        "acc_clean": correct / total,
        **{k: v / non_target for k, v in hits.items()},
    }


@torch.no_grad()
def evaluate(model, loader, device, cfg):
    model.eval()
    correct = total = non_target = 0
    p = cfg["attack_params"]
    triggers = {}
    if cfg["attack"] in ("dba", "lga"):
        triggers["asr_full"] = range(p["fragments"])
    if cfg["attack"] == "dba":
        triggers["asr_partial_2of4"] = range(p["partial_count"])
    hits = {k: 0 for k in triggers}
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += int((model(x).argmax(1) == y).sum())
        total += len(y)
        mask = y != cfg["target"]
        if triggers and mask.any():
            non_target += int(mask.sum())
            for name, fragments in triggers.items():
                pred = model(trigger(x[mask], p, fragments)).argmax(1)
                hits[name] += int((pred == cfg["target"]).sum())
    counts = {
        "total": total,
        "correct": correct,
        "non_target": non_target,
        "hits": hits,
    }
    return rates_from_counts(counts, cfg["attack"]), counts
