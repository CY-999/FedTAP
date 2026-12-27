"""Verify the exact dataset files before loading, or explicitly fetch missing data."""

import argparse
import hashlib
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

SOURCES = {
    "cifar10": (
        "cifar-10-batches-py/",
        "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    ),
    "cifar100": (
        "cifar-100-python/",
        "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
    ),
    "tinyimagenet": (
        "tiny-imagenet-200.zip",
        "https://cs231n.stanford.edu/tiny-imagenet-200.zip",
    ),
}


def expected(name):
    prefix = SOURCES[name][0]
    lines = Path(__file__).with_suffix(".sha256").read_text().splitlines()
    files = {
        key: digest
        for digest, key in (s.split("  ", 1) for s in lines)
        if key.startswith(prefix)
    }
    if len(files) != {"cifar10": 7, "cifar100": 3, "tinyimagenet": 1}[name]:
        raise ValueError("Incomplete dataset manifest")
    return files


def verify(root, name):
    files = expected(name)
    for key, digest in files.items():
        path = Path(root) / key
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Use --fetch to retrieve the official {name} files."
            )
        h = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(
                f"Unexpected data in {path}. Existing files are never overwritten."
            )
    return files


def fetch(root, name):
    """Use private staging and copy only manifest entries after SHA-256 verification."""
    root = Path(root)
    files = expected(name)
    missing = [key for key in files if not (root / key).exists()]
    if not missing:
        return verify(root, name)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as staging:
        stage = Path(staging)
        with urllib.request.urlopen(SOURCES[name][1], timeout=90) as response:
            archive = stage / (
                "tiny-imagenet-200.zip" if name == "tinyimagenet" else "cifar.tar.gz"
            )
            with archive.open("xb") as dest:
                shutil.copyfileobj(response, dest)
        if name != "tinyimagenet":
            found = set()
            with tarfile.open(archive, "r|gz") as tar:
                for member in tar:
                    key = member.name.removeprefix("./")
                    if key not in files:
                        continue
                    if not member.isfile() or key in found or member.size > 160_000_000:
                        raise ValueError(f"Unexpected archive entry {key}")
                    found.add(key)
                    dest = stage / key
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    with tar.extractfile(member) as incoming, dest.open("xb") as out:
                        shutil.copyfileobj(incoming, out)
        verify(stage, name)
        for key in missing:
            dest = root / key
            dest.parent.mkdir(exist_ok=True, parents=True)
            with (stage / key).open("rb") as incoming, dest.open("xb") as out:
                shutil.copyfileobj(incoming, out)
    return verify(root, name)


def add_arguments(parser):
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="Dataset root (default: data)"
    )
    parser.add_argument(
        "--dataset", choices=SOURCES, help="Limit the operation to one dataset"
    )
    parser.add_argument(
        "--fetch", action="store_true", help="Download missing official data files"
    )


def execute(args, parser):
    action = fetch if args.fetch else verify
    try:
        for name in [args.dataset] if args.dataset else SOURCES:
            files = action(args.data, name)
            print(f"{name}: verified {len(files)} files")
    except (OSError, ValueError, tarfile.TarError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    execute(args, parser)
