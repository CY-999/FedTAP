"""Resume interrupted local runs only at validated round boundaries."""

import fcntl
import hashlib
import json
import os
import tempfile
import time

import torch

from fedtap.experiments.records import checksum, require, write_json


def initialize(dest, split, resume, stack):
    if not resume:
        dest.mkdir(parents=True, exist_ok=False)
        write_json(dest / "split.json", split)
    file = stack.enter_context((dest / "split.json").open())
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another process is writing this run") from exc
    require(not (dest / "complete.json").exists(), "Run already complete")
    if resume:
        require(json.load(file) == split, "Data split changed since checkpoint")


def save(dest, log, r, model, defense, previous, cfg):
    """The training loop reseeds each local client and recreates its optimizer."""
    log.flush()
    os.fsync(log.fileno())
    state = {
        "round": r,
        "manifest": checksum(dest / "manifest.json"),
        "rounds": checksum(dest / "rounds.jsonl"),
        "model": model.state_dict(),
        "previous": previous if cfg["attack"] == "lga" else None,
    }
    if cfg["defense"] == "fedtap":
        state.update(reference=defense.reference, trust=defense.trust)
    elif cfg["defense"] == "foolsgold":
        state["history"] = {
            cid: list(history) for cid, history in defense.history.items()
        }
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as out:
        try:
            torch.save(state, out)
            out.flush()
            os.fsync(out.fileno())
            os.replace(out.name, dest / "checkpoint.pt")
        finally:
            if os.path.exists(out.name):
                os.unlink(out.name)


def restore(dest, manifest, model, defense, device):
    cfg = manifest["settings"]
    require(
        json.loads((dest / "manifest.json").read_text()) == manifest,
        "Protocol, environment, source or data changed since checkpoint",
    )
    file = dest / "checkpoint.pt"
    if not file.exists():
        raise FileNotFoundError(
            "No saved checkpoint. Use a new --output to start over."
        )
    state = torch.load(file, weights_only=True, map_location=device)
    require(
        state["manifest"] == checksum(dest / "manifest.json"), "Mismatched checkpoint"
    )
    r = state["round"]
    require(0 < r < cfg["rounds"], "Invalid checkpoint round")
    log = dest / "rounds.jsonl"
    lines = log.read_bytes().splitlines(keepends=True)
    prefix = b"".join(lines[:r])
    require(
        len(lines) >= r and hashlib.sha256(prefix).hexdigest() == state["rounds"],
        "Checkpoint log prefix changed",
    )
    model.load_state_dict(state["model"])
    model.eval()
    if cfg["defense"] == "fedtap":
        defense.reference = state["reference"]
        defense.trust = state["trust"]
    elif cfg["defense"] == "foolsgold":
        for cid, history in state["history"].items():
            defense.history[cid].extend(history)
    # Preserve any uncheckpointed tail separately before replaying it.
    if lines[r:]:
        with (dest / f"interrupted-after-{r}-{time.time_ns()}.jsonl").open(
            "xb"
        ) as tail:
            tail.writelines(lines[r:])
            tail.flush()
            os.fsync(tail.fileno())
        with log.open("r+b") as stream:
            stream.truncate(len(prefix))
    return r, state["previous"]
