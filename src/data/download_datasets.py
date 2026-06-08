#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Auto-download & extract datasets into ./data

- Tiny-ImageNet-200 (zip): http://cs231n.stanford.edu/tiny-imagenet-200.zip
- CIFAR-100 (tar.gz): https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz

Usage:
  python data/download_datasets.py                     # download both
  python data/download_datasets.py --only tinyimagenet # only tiny-imagenet
  python data/download_datasets.py --only cifar100     # only cifar-100
  python data/download_datasets.py --force             # re-download & re-extract
"""
from __future__ import annotations

import argparse
import os
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Optional

try:
    import requests
except ImportError as e:
    raise SystemExit("Missing dependency: requests. Install with: pip install requests") from e


TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"

# expected extracted directories (relative to data dir)
TINY_DIRNAME = "tiny-imagenet-200"
CIFAR100_DIRNAME = "cifar-100-python"


def _download(url: str, dst_path: Path, force: bool = False, chunk_size: int = 1024 * 1024) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    if dst_path.exists() and not force:
        print(f"[SKIP] already downloaded: {dst_path}")
        return

    tmp_path = dst_path.with_suffix(dst_path.suffix + ".part")

    # remove old partial if forcing
    if force and tmp_path.exists():
        tmp_path.unlink(missing_ok=True)

    print(f"[DOWN] {url}")
    try:
        with requests.get(url, stream=True, timeout=(30, 300)) as r:
            r.raise_for_status()
            total = int(r.headers.get("Content-Length") or 0)
            downloaded = 0

            with open(tmp_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if not chunk:
                        continue
                    f.write(chunk)
                    downloaded += len(chunk)

                    if total > 0:
                        pct = downloaded * 100.0 / total
                        bar = int(pct // 2)  # 50 chars
                        sys.stdout.write(
                            f"\r      {pct:6.2f}% |" + "#" * bar + "-" * (50 - bar) + f"|  {downloaded/1e6:.1f}/{total/1e6:.1f} MB"
                        )
                        sys.stdout.flush()

        if total > 0:
            sys.stdout.write("\n")
        tmp_path.replace(dst_path)
        print(f"[OK ] saved: {dst_path}")
    except Exception as e:
        print(f"[ERR] download failed: {e}")
        if tmp_path.exists():
            print(f"      partial file kept at: {tmp_path}")
        raise


def _extract_zip(zip_path: Path, out_dir: Path, force: bool = False) -> None:
    print(f"[EXT] unzip: {zip_path.name}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        # If not forcing and folder already exists, skip extraction
        if (out_dir / TINY_DIRNAME).exists() and not force:
            print(f"[SKIP] already extracted: {(out_dir / TINY_DIRNAME)}")
            return
        zf.extractall(out_dir)
    print(f"[OK ] extracted to: {out_dir}")


def _extract_targz(tgz_path: Path, out_dir: Path, force: bool = False) -> None:
    print(f"[EXT] untar: {tgz_path.name}")
    # If not forcing and folder already exists, skip extraction
    if (out_dir / CIFAR100_DIRNAME).exists() and not force:
        print(f"[SKIP] already extracted: {(out_dir / CIFAR100_DIRNAME)}")
        return

    with tarfile.open(tgz_path, "r:gz") as tf:
        tf.extractall(out_dir)
    print(f"[OK ] extracted to: {out_dir}")


def ensure_tiny_imagenet(data_dir: Path, force: bool = False) -> None:
    out_dir = data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "tiny-imagenet-200.zip"

    _download(TINY_URL, zip_path, force=force)
    _extract_zip(zip_path, out_dir, force=force)

    expected = out_dir / TINY_DIRNAME
    if not expected.exists():
        raise RuntimeError(f"Tiny-ImageNet extraction failed: missing {expected}")
    print(f"[DONE] Tiny-ImageNet ready at: {expected}")


def ensure_cifar100(data_dir: Path, force: bool = False) -> None:
    out_dir = data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tgz_path = out_dir / "cifar-100-python.tar.gz"

    _download(CIFAR100_URL, tgz_path, force=force)
    _extract_targz(tgz_path, out_dir, force=force)

    expected = out_dir / CIFAR100_DIRNAME
    if not expected.exists():
        raise RuntimeError(f"CIFAR-100 extraction failed: missing {expected}")
    print(f"[DONE] CIFAR-100 ready at: {expected}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data",
        help="Where to save datasets (default: ./data)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="all",
        choices=["all", "tinyimagenet", "cifar100"],
        help="Download only one dataset (default: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if files already exist",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.only in ("all", "tinyimagenet"):
        ensure_tiny_imagenet(data_dir, force=args.force)
    if args.only in ("all", "cifar100"):
        ensure_cifar100(data_dir, force=args.force)

    print(f"\nAll done. Data dir: {data_dir.resolve()}")


if __name__ == "__main__":
    main()
