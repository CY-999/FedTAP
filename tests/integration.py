"""Exercise the real CPU pipeline in temporary directories, without storing results."""

import argparse
import tempfile
from collections import Counter
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from fedtap.benchmarks.datasets import verify
from fedtap.benchmarks.partition import prepare
from fedtap.experiments.plots import plot
from fedtap.experiments.protocol import (
    ABLATIONS,
    ATTACKS,
    CLASSES,
    DEFENSES,
    SEEDS,
    Experiment,
)
from fedtap.experiments.records import read_run, summarize
from fedtap.simulation import checkpoint
from fedtap.simulation.trainer import run, source_hash


def rejected(call, error):
    try:
        call()
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def resume_check(exp, data, output, uninterrupted):
    class Interrupted(Exception):
        pass

    save = checkpoint.save

    def stop_after_save(*args):
        save(*args)
        raise Interrupted

    dest = output / exp.path
    with patch.object(checkpoint, "save", stop_after_save):
        rejected(lambda: run(exp, data, output, "cpu", checkpoint_every=1), Interrupted)
    rejected(lambda: read_run(dest), FileNotFoundError)
    original = (dest / "rounds.jsonl").read_bytes()
    (dest / "rounds.jsonl").write_bytes(original[:-1])
    rejected(lambda: run(exp, data, output, "cpu", resume=True), ValueError)
    (dest / "rounds.jsonl").write_bytes(original + b"\n")
    resumed = run(exp, data, output, "cpu", resume=True)
    _, rows = read_run(resumed)
    for a, b in zip(uninterrupted, rows, strict=True):
        if {k: v for k, v in a.items() if k != "seconds"} != {
            k: v for k, v in b.items() if k != "seconds"
        }:
            raise AssertionError(f"Resume mismatch for {exp.path}")
    if (
        not list(dest.glob("interrupted-after-1-*.jsonl"))
        or (dest / "checkpoint.pt").exists()
    ):
        raise AssertionError("Unexpected files after resumption")
    print("PASS interrupted/resumed", exp.path, flush=True)


def integrity_check(exp, data, out, dest):
    rejected(lambda: run(exp, data, out, "cpu"), FileExistsError)
    rejected(
        lambda: run(exp, data, out, "cpu", resume=True),
        FileExistsError,
    )
    rejected(lambda: summarize([dest] * 3), ValueError)
    rejected(lambda: plot(dest, 123), ValueError)
    source = dest / "rounds.jsonl"
    original = source.read_bytes()
    source.write_bytes(original[:-1])
    rejected(lambda: read_run(dest), ValueError)
    rejected(lambda: plot(dest), ValueError)
    source.write_bytes(original)
    read_run(dest)
    print(
        "PASS overwrite, smoke exclusion, missing rounds and file integrity",
        flush=True,
    )


def check_inputs(root):
    """Verify all training splits and decode every image in the official archive."""
    for name, nlabels in CLASSES.items():
        verify(root, name)
        for alpha in [0.1, 0.5, 1.0] if name == "cifar10" else [0.5]:
            for seed in SEEDS:
                exp = Experiment(dataset=name, seed=seed, alpha=alpha)
                with ExitStack() as stack:
                    train, server, test, buckets = prepare(
                        exp.partition_settings(), root, stack
                    )
                    members = server.indices + [i for bucket in buckets for i in bucket]
                    if (
                        len(train) != (100000 if nlabels == 200 else 50000)
                        or len(test) != 10000
                    ):
                        raise AssertionError("Wrong dataset size")
                    if (
                        len(buckets) != 100
                        or not all(buckets)
                        or sorted(members) != list(range(len(train)))
                    ):
                        raise AssertionError("Partition is incomplete or overlaps")
                    if len(server) != 200:
                        raise AssertionError("Wrong root size")
                    for labels in (
                        train.targets,
                        test.targets,
                        [train.targets[i] for i in server.indices],
                    ):
                        if Counter(map(int, labels)) != {
                            i: len(labels) // nlabels for i in range(nlabels)
                        }:
                            raise AssertionError("Unexpected class distribution")
        print("PASS full splits", name, flush=True)
    with ZipFile(Path(root) / "tiny-imagenet-200.zip") as z:
        sizes = Counter()
        for name in z.namelist():
            if name.endswith(".JPEG"):
                with Image.open(BytesIO(z.read(name))) as image:
                    image.load()
                    sizes[image.size] += 1
        if sizes != {(64, 64): 120000}:
            raise AssertionError("Unexpected image dimensions or count")
    print("PASS 120000 Tiny ImageNet JPEGs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument(
        "--data-only",
        action="store_true",
        help="Check all 15 full partitions and the JPEG archive without training",
    )
    args = parser.parse_args()
    if args.data_only:
        check_inputs(args.data)
        return
    cases = [Experiment(attack=a, smoke=True) for a in ATTACKS]
    cases.extend(Experiment(defense=d, smoke=True) for d in DEFENSES[1:])
    cases.extend(Experiment(variant=v, smoke=True) for v in ABLATIONS[1:])
    cases.extend(
        Experiment(dataset=d, smoke=True) for d in ("cifar100", "tinyimagenet")
    )
    print("Implementation", source_hash(), flush=True)
    with tempfile.TemporaryDirectory(prefix="fedtap-check-") as root:
        out = Path(root)
        for i, exp in enumerate(cases):
            dest = run(exp, args.data, out, "cpu")
            _, rows = read_run(dest)
            if len(rows) != 2:
                raise AssertionError("Incomplete two-round test")
            if i == 0 or exp.defense == "flame" or exp.variant == "no_contrib":
                image = plot(dest)
                if not image.read_bytes().startswith(b"\x89PNG"):
                    raise AssertionError("Plot missing")
            if i == 0:
                integrity_check(exp, args.data, out, dest)
            if exp.attack == "lga" or exp.defense == "foolsgold":
                resume_check(exp, args.data, out / "resumed", rows)
            print("PASS", exp.path, flush=True)
    print(
        f"Completed {len(cases)} real-data smoke configurations. No performance claim."
    )


if __name__ == "__main__":
    main()
