"""Read completed runs, replay client trust and summarize paired seed groups."""

import hashlib
import json
import math
import statistics as st
from pathlib import Path

from fedtap.benchmarks.datasets import expected as expected_files
from fedtap.benchmarks.metrics import rates_from_counts
from fedtap.experiments.protocol import PROTOCOL, SEEDS, Experiment
from fedtap.experiments.schedule import Schedule
from fedtap.simulation.sampling import select


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(file, obj):
    with file.open("x", encoding="utf8") as out:
        json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_trace(s, cfg, ids, history, r):
    """Replay the scalar trust recursion by client ID, including absent clients."""
    params = cfg["defense_params"]
    n = len(ids)
    require(
        all(len(s[k]) == n for k in ("theta", "risk", "cred", "weights")),
        "Missing client traces",
    )
    require(
        0 <= s["clipped"] <= n and 1 <= s["k"] <= params["k_max"],
        "Invalid clipping or top-k data",
    )
    if cfg["variant"] == "no_clip":
        require(s["clip_bound"] is None and s["clipped"] == 0, "Unexpected clipping")
    else:
        require(
            math.isfinite(s["clip_bound"]) and s["clip_bound"] > 0, "Invalid clip bound"
        )
    require(
        all(0 <= v <= 1 for k in ("theta", "cred", "weights") for v in s[k]),
        "Invalid trust or weights",
    )
    power = 1.0 if cfg["variant"] == "no_sharpen" else params["gamma"]
    raw_weights = [v**power + params["eps"] for v in s["theta"]]
    total = sum(raw_weights)
    for i, cid in enumerate(ids):
        z = s["risk"][i]
        require(abs(z) <= params["z_max"] + 1e-6, "Out-of-range risk")
        cred = 1.0 / (1 + math.exp(z / params["temperature"]))
        old = history.get(cid, params["initial"])
        theta = params["beta_theta"] * old + (1 - params["beta_theta"]) * cred
        if old < params["hysteresis"] and theta > old:
            theta = old + params["recovery"] * (theta - old)
        require(
            abs(cred - s["cred"][i]) < 1e-6 and abs(theta - s["theta"][i]) < 1e-6,
            "Trust recursion mismatch",
        )
        history[cid] = s["theta"][i]
        require(abs(raw_weights[i] / total - s["weights"][i]) < 1e-6, "Weight mismatch")
    require(abs(sum(s["weights"]) - 1) < 1e-5, "Unnormalized weights")
    if r % cfg["trace_interval"] == 0 and cfg["variant"] != "no_contrib":
        require(
            "projection" in s
            and len(s["projection"]) == n
            and all(
                len(point) == 4 and all(-1 <= v <= 1 for v in point)
                for point in s["projection"]
            ),
            "Missing or invalid projections",
        )
    else:
        require("projection" not in s, "Unexpected projections")


def read_run(folder):
    folder = Path(folder)
    complete = json.loads((folder / "complete.json").read_text())
    for name in ("manifest.json", "rounds.jsonl"):
        require(complete[name] == checksum(folder / name), f"Checksum mismatch: {name}")
    m = json.loads((folder / "manifest.json").read_text())
    require(m["protocol"] == PROTOCOL, "Unknown run protocol")
    require(
        m["split_sha256"] == checksum(folder / "split.json"), "Split checksum mismatch"
    )
    cfg = m["settings"]
    exp = Experiment(**{k: cfg[k] for k in Experiment.__dataclass_fields__})
    schedule = None if exp.smoke else Schedule.from_manifest(cfg)
    require(
        exp.settings(schedule) == cfg, "Settings do not match the resolved protocol"
    )
    require(
        m["data_sha256"] == expected_files(exp.dataset), "Dataset identity mismatch"
    )
    require(
        len(m["source_sha256"]) == 64
        and all(c in "0123456789abcdef" for c in m["source_sha256"]),
        "Invalid source digest",
    )
    split = json.loads((folder / "split.json").read_text())
    members = split["root"] + [i for group in split["clients"] for i in group]
    require(
        len(members) == len(set(members))
        and len(split["root"]) == cfg["root_size"]
        and len(split["clients"]) == cfg["clients"]
        and all(split["clients"])
        and m["root_source"] == "train",
        "Invalid partition or root overlap",
    )
    expected = 100000 if exp.dataset == "tinyimagenet" else 50000
    require(
        all(type(i) is int and 0 <= i < expected for i in members),
        "Invalid training index",
    )
    if exp.smoke:
        require(
            m["test_size"] == cfg["max_test_samples"]
            and all(len(b) <= cfg["max_client_samples"] for b in split["clients"]),
            "Bad smoke split",
        )
    else:
        require(
            set(members) == set(range(expected)) and m["test_size"] == 10000,
            "Incomplete dataset",
        )
    assigned, schedule = select(cfg)
    require(
        assigned == m["malicious_clients"], "Malicious assignment does not match seed"
    )
    history = {}
    malicious = set(m["malicious_clients"])
    require(
        len(malicious) == cfg["malicious"] and malicious <= set(range(cfg["clients"])),
        "Bad malicious IDs",
    )
    rows = [
        json.loads(line) for line in (folder / "rounds.jsonl").read_text().splitlines()
    ]
    require(len(rows) == cfg["rounds"], "Incomplete communication rounds")
    for r, row in enumerate(rows, 1):
        ids = row["clients"]
        require(
            ids == schedule[r - 1]
            and row["round"] == r
            and len(ids) == len(set(ids)) == cfg["per_round"]
            and set(ids) <= set(range(cfg["clients"])),
            "Bad client sampling or round order",
        )
        require(
            row["active"]
            == (sorted(set(ids) & malicious) if r >= cfg["start"] else []),
            "Active ID mismatch",
        )
        require(
            math.isfinite(row["seconds"]) and row["seconds"] > 0, "Invalid round time"
        )
        counts = row["counts"]
        metrics = rates_from_counts(counts, cfg["attack"])
        require(counts["total"] == m["test_size"], "Incomplete test split")
        if counts["hits"] and not exp.smoke:
            require(
                counts["non_target"]
                == counts["total"] - counts["total"] // cfg["classes"],
                "Test target class was not excluded",
            )
        require(
            counts["non_target"] == rows[0]["counts"]["non_target"],
            "ASR denominator changed",
        )
        require(row["metrics"] == metrics, "Metrics disagree with counts")
        if exp.defense == "fedtap":
            check_trace(row["defense_stats"], cfg, ids, history, r)
    return m, rows


def summarize(folders):
    loaded = [read_run(path) for path in folders]
    require(
        len(loaded) == len(SEEDS), "Supply exactly three completed seed directories"
    )
    configs = [m["settings"] for m, _ in loaded]
    require(
        not any(c["smoke"] for c in configs),
        "Diagnostic runs cannot become experiment results",
    )
    require(
        sorted(c["seed"] for c in configs) == list(SEEDS),
        "Need distinct seeds 1, 12 and 123",
    )
    require(
        len({m["source_sha256"] for m, _ in loaded}) == 1, "Cannot mix implementations"
    )
    for key in ("device", "python", "torch", "torchvision", "numpy"):
        require(
            len({m[key] for m, _ in loaded}) == 1, f"Cannot mix environments: {key}"
        )
    require(
        len({m["split_sha256"] for m, _ in loaded}) == len(SEEDS),
        "Identical splits across seeds",
    )
    common = [{k: v for k, v in c.items() if k != "seed"} for c in configs]
    require(
        all(c == common[0] for c in common), "Cannot mix scenarios or configurations"
    )
    report = {
        "settings": common[0],
        "source_sha256": loaded[0][0]["source_sha256"],
        "metrics": {},
    }
    for key in [*loaded[0][1][0]["metrics"], "seconds"]:
        per_seed = {}
        for m, rows in loaded:
            values = [
                row["seconds"] if key == "seconds" else row["metrics"][key]
                for row in rows
            ]
            window = values if key == "seconds" else values[-common[0]["window"] :]
            per_seed[m["settings"]["seed"]] = {
                "mean": st.fmean(window),
                "rounds_std": st.pstdev(window),
                "n": len(window),
            }
        means = [item["mean"] for item in per_seed.values()]
        report["metrics"][key] = {
            "mean": st.fmean(means),
            "seed_sample_std": st.stdev(means),
            "mean_rounds_std": st.fmean(v["rounds_std"] for v in per_seed.values()),
            "per_seed": per_seed,
        }
    return report
