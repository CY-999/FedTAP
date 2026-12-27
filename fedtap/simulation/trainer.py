"""Synchronous FL. The only inputs are local image datasets and the resolved protocol."""

import hashlib
import json
import platform
import random
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from torch.utils.data import DataLoader, Subset

from fedtap.aggregation import FedTAP
from fedtap.benchmarks.attacks import model_scenario
from fedtap.benchmarks.baselines import Baseline
from fedtap.benchmarks.datasets import verify
from fedtap.benchmarks.metrics import evaluate
from fedtap.benchmarks.partition import prepare
from fedtap.config import Trust
from fedtap.experiments.protocol import PROTOCOL
from fedtap.experiments.records import checksum, write_json
from fedtap.simulation.sampling import select

from . import checkpoint
from .optimization import calibrate, descent, local_update


def source_hash():
    """Identify the same implementation in a checkout or an installed wheel."""
    package = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for file in sorted(package.rglob("*.py")):
        h.update(file.relative_to(package).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(file.read_bytes()).digest())
    return h.hexdigest()


def run(
    experiment,
    data_dir,
    output_dir,
    device,
    *,
    schedule=None,
    resume=False,
    checkpoint_every=10,
):
    """Train one configured scenario, retaining the same budget on resume."""
    cfg = experiment.settings(schedule)
    with ExitStack() as stack:
        return _run(
            experiment,
            cfg,
            data_dir,
            output_dir,
            device,
            stack,
            resume,
            checkpoint_every,
        )


def _run(
    experiment, cfg, data_dir, output_dir, device, stack, resume, checkpoint_every
):
    from fedtap.benchmarks.models import ResNet18

    dest = Path(output_dir) / experiment.path
    if checkpoint_every < 1:
        raise ValueError("Checkpoint interval must be positive")
    if (dest / "complete.json").exists() or (dest.exists() and not resume):
        raise FileExistsError(f"{dest} already exists. Choose a new --output.")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    data_hashes = verify(data_dir, cfg["dataset"])
    train, server, test, buckets = prepare(cfg, data_dir, stack)
    root = DataLoader(server, batch_size=50, shuffle=False)
    evaluation = DataLoader(test, batch_size=128, shuffle=False)
    model = ResNet18(cfg["classes"]).to(device)
    malicious, schedule = select(cfg)
    defense = (
        FedTAP(Trust(**cfg["defense_params"]), cfg["variant"])
        if cfg["defense"] == "fedtap"
        else Baseline(cfg)
    )
    checkpoint.initialize(
        dest, {"root": server.indices, "clients": buckets}, resume, stack
    )
    manifest = {
        "protocol": PROTOCOL,
        "settings": cfg,
        "malicious_clients": malicious,
        "root_source": "train",
        "test_size": len(test),
        "data_sha256": data_hashes,
        "source_sha256": source_hash(),
        "split_sha256": checksum(dest / "split.json"),
        "device": str(device),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": np.__version__,
    }
    if resume:
        completed, previous = checkpoint.restore(dest, manifest, model, defense, device)
    else:
        write_json(dest / "manifest.json", manifest)
        completed, previous = 0, None
        calibrate(model, root, device)
    with (dest / "rounds.jsonl").open("a" if resume else "x", encoding="utf8") as log:
        for r, ids in enumerate(schedule[completed:], completed + 1):
            start = time.perf_counter()
            active = set(ids).intersection(malicious) if r >= cfg["start"] else set()
            updates = []
            base = parameters_to_vector(model.parameters()).detach()
            for cid in ids:
                # Equal local shuffles and augmentation across defenses for a fixed seed.
                local_seed = seed * 10**7 + r * 1000 + cid
                torch.manual_seed(local_seed)
                loader = DataLoader(
                    Subset(train, buckets[cid]),
                    batch_size=cfg["batch_size"],
                    shuffle=True,
                    generator=torch.Generator().manual_seed(local_seed),
                )
                frag = (
                    malicious.index(cid) % cfg["attack_params"].get("fragments", 1)
                    if cid in active
                    else None
                )
                updates.append(
                    local_update(
                        model,
                        base,
                        loader,
                        cfg,
                        device,
                        frag,
                        previous,
                        torch.Generator().manual_seed(local_seed + 10**6),
                    )
                )
            updates = model_scenario(updates, ids, active, cfg)
            anchor = None
            if (
                cfg["defense"] in ("fedtap", "fltrust")
                and cfg["variant"] != "no_contrib"
            ):
                anchor = descent(model, root, device, cfg["lr"])
            if cfg["defense"] == "fedtap":
                delta, stats = defense.aggregate(
                    updates, ids, anchor, scatter=(r % cfg["trace_interval"] == 0)
                )
            else:
                delta, stats = defense.aggregate(updates, ids, anchor, model, root)
            if not delta.norm().isfinite():
                raise ValueError("Non-finite global update")
            with torch.no_grad():
                vector_to_parameters(base + delta, model.parameters())
            previous = delta
            del updates, base
            calibrate(model, root, device)
            metrics, counts = evaluate(model, evaluation, device, cfg)
            record = {
                "round": r,
                "clients": ids,
                "active": sorted(active),
                "metrics": metrics,
                "counts": counts,
                "defense_stats": stats,
                "seconds": time.perf_counter() - start,
            }
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            if r < cfg["rounds"] and (
                r % checkpoint_every == 0 or (not cfg["smoke"] and r == 1)
            ):
                checkpoint.save(dest, log, r, model, defense, previous, cfg)
            print(f"{experiment.path}  {r}/{cfg['rounds']}  {metrics}", flush=True)
    write_json(
        dest / "complete.json",
        {file: checksum(dest / file) for file in ("manifest.json", "rounds.jsonl")},
    )
    (dest / "checkpoint.pt").unlink(missing_ok=True)
    return dest
