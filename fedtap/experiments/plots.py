"""Visualize accuracy, attack success, trust and per-client projections from a run."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fedtap.experiments.records import read_run


def plot(folder, round_number=None):
    m, rows = read_run(folder)
    cfg = m["settings"]
    with_trust = cfg["defense"] == "fedtap"
    available = {r["round"]: r for r in rows if "projection" in r["defense_stats"]}
    if round_number is not None and round_number not in available:
        raise ValueError(
            f"No projection for round {round_number}. Recorded rounds: {list(available)}"
        )
    selected = available.get(round_number or max(available, default=0))
    total = 1 + int(with_trust) + 2 * int(bool(selected))
    fig, grid = plt.subplots(
        1 if total <= 2 else 2,
        min(total, 2),
        figsize=(5.5 * min(total, 2), 4 if total <= 2 else 7.2),
        squeeze=False,
        layout="constrained",
    )
    axes = grid.ravel()
    status = "SMOKE TEST ONLY" if cfg["smoke"] else "Single run"
    name = {
        "fedtap": "FedTAP",
        "trimmedmean": "TrimmedMean",
        "flame": "FLAME",
        "fltrust": "FLTrust",
        "rfa": "RFA",
        "foolsgold": "FoolsGold",
        "flshield": "FLShield",
    }[cfg["defense"]]
    dataset = {
        "cifar10": "CIFAR-10",
        "cifar100": "CIFAR-100",
        "tinyimagenet": "Tiny ImageNet",
    }[cfg["dataset"]]
    attack = "Min-Max" if cfg["attack"] == "minmax" else cfg["attack"].upper()
    variant = (
        (" · " + cfg["variant"].replace("_", " ")) if cfg["variant"] != "full" else ""
    )
    title = f"{dataset} · {attack} · {name}{variant} · α={cfg['alpha']:g} · seed {cfg['seed']}"
    fig.suptitle(
        status + ("\n" if total == 1 else "   /   ") + title,
        size=10 if total == 1 else 12,
    )
    times = [r["round"] for r in rows]
    labels = {
        "acc_clean": ("Clean accuracy", "#166984", "-"),
        "asr_full": ("ASR · full", "#b83e24", "--"),
        "asr_partial_2of4": ("ASR · 2 of 4 fragments", "#7c58a2", ":"),
    }
    for metric in rows[0]["metrics"]:
        label, color, style = labels[metric]
        axes[0].plot(
            times,
            [r["metrics"][metric] for r in rows],
            label=label,
            color=color,
            linestyle=style,
            marker="o" if cfg["smoke"] else None,
            ms=4,
            lw=1.4,
        )
    axes[0].set(title="Test metrics", xlabel="Round", ylabel="Rate", ylim=(-0.02, 1.02))
    if with_trust:
        malicious = set(m["malicious_clients"])
        for bad, label, col, marker in [
            (False, "Benign", "#146C83", "o"),
            (True, "Malicious", "#B7462A", "x"),
        ]:
            values = []
            for row in rows:
                group = [
                    v
                    for cid, v in zip(row["clients"], row["defense_stats"]["theta"])
                    if (cid in malicious) == bad
                ]
                values.append(sum(group) / len(group) if group else float("nan"))
            axes[1].plot(
                times,
                values,
                label=label,
                color=col,
                lw=1.4,
                linestyle="--" if bad else "-",
                marker=marker if cfg["smoke"] else None,
                ms=4,
            )
            if selected:
                points = [
                    pt
                    for cid, pt in zip(
                        selected["clients"], selected["defense_stats"]["projection"]
                    )
                    if (cid in malicious) == bad
                ]
                for j, kind in enumerate(("Raw", "Purified")):
                    ax = axes[2 + j]
                    ax.scatter(
                        [v[2 * j] for v in points],
                        [v[2 * j + 1] for v in points],
                        marker=marker,
                        color=col,
                        s=27,
                        label=f"{label} ({len(points)})",
                        alpha=0.8,
                    )
                    ax.set(
                        title=f"{kind} updates · round {selected['round']}",
                        xlabel="Cosine with reference",
                        ylabel="Cosine with root step",
                    )
        axes[1].set(
            title="Mean trust of participating clients",
            xlabel="Round",
            ylabel="Trust",
            ylim=(-0.02, 1.02),
        )
    if selected:
        axes[2].sharex(axes[3])
        axes[2].sharey(axes[3])
        # Explicit union ensures neither group's extrema can be cut off.
        coords = selected["defense_stats"]["projection"]
        for indexes, setter in [((0, 2), axes[2].set_xlim), ((1, 3), axes[2].set_ylim)]:
            values = [point[j] for point in coords for j in indexes]
            pad = max(0.001, (max(values) - min(values)) * 0.08)
            setter(min(values) - pad, max(values) + pad)
    for ax in axes:
        ax.grid(alpha=0.18)
        ax.legend(frameon=False, fontsize=8)
        if cfg["smoke"] and ax in axes[:2]:
            ax.set_xticks(times)
        for edge in ("right", "top"):
            ax.spines[edge].set_visible(False)
    name = f"diagnostics-r{selected['round']}" if selected else "metrics"
    path = Path(folder) / (name + ".png")
    fig.savefig(
        path,
        dpi=180,
        metadata={"Source": m["source_sha256"], "Description": title + " / " + status},
    )
    plt.close(fig)
    return path
