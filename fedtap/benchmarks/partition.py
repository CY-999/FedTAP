"""Separate a class-balanced server root from training before partitioning."""

from collections import Counter
from copy import copy
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

NORMALIZATION = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    "tinyimagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


class TinyImageNet(Dataset):
    """Read the unmodified Stanford archive directly with no extraction or relabeling."""

    def __init__(self, archive, train, transform):
        self.transform = transform
        self.archive = archive
        base = "tiny-imagenet-200/"
        classes = archive.read(base + "wnids.txt").decode().split()
        if len(set(classes)) != 200 or len(classes) != 200:
            raise ValueError("Invalid Tiny-ImageNet wnids.txt")
        ids = {name: i for i, name in enumerate(classes)}
        self.samples = []
        if train:
            for path in archive.namelist():
                if path.startswith(base + "train/") and path.endswith(".JPEG"):
                    _, _, name, subdir, _ = path.split("/")
                    if subdir != "images":
                        raise ValueError(f"Unexpected image path {path}")
                    self.samples.append((path, ids[name]))
            self.samples.sort(key=lambda sample: (sample[1], sample[0]))
        else:
            rows = archive.read(base + "val/val_annotations.txt").decode().splitlines()
            for row in rows:
                filename, name, *_ = row.split()
                path = base + "val/images/" + filename
                archive.getinfo(path)
                self.samples.append((path, ids[name]))
        self.targets = [label for _, label in self.samples]
        if len({path for path, _ in self.samples}) != len(self.samples) or Counter(
            self.targets
        ) != {i: (500 if train else 50) for i in range(200)}:
            raise ValueError("Incomplete or duplicated Tiny-ImageNet images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(BytesIO(self.archive.read(path))) as image:
            return self.transform(image.convert("RGB")), label


def partition(labels, clients, alpha, root_size, seed):
    labels = np.asarray(labels)
    classes = np.unique(labels)
    if (
        clients < 1
        or not np.isfinite(alpha)
        or alpha <= 0
        or not len(classes)
        or labels.ndim != 1
        or root_size % len(classes)
        or root_size < len(classes)
        or len(labels) < clients + root_size
    ):
        raise ValueError("Need a balanced root and one or more samples per client")
    rng = np.random.default_rng(seed)
    root = []
    rest = []
    for label in classes:
        indices = rng.permutation(np.flatnonzero(labels == label))
        cut = root_size // len(classes)
        if len(indices) <= cut:
            raise ValueError("Insufficient training samples per class")
        root.extend(indices[:cut].tolist())
        rest.append(indices[cut:])
    # Resample a complete split if any client has no data. Never duplicate examples.
    for _ in range(1000):
        buckets = [[] for _ in range(clients)]
        for indices in rest:
            proportions = rng.dirichlet(np.full(clients, alpha))
            counts = rng.multinomial(len(indices), proportions)
            for bucket, part in zip(buckets, np.split(indices, counts.cumsum()[:-1])):
                bucket.extend(part.tolist())
        if all(buckets):
            for bucket in buckets:
                rng.shuffle(bucket)
            rng.shuffle(root)
            return root, buckets
    raise ValueError("Unable to sample a nonempty partition")


def prepare(cfg, root, stack):
    name = cfg["dataset"]
    cls = {
        "cifar10": datasets.CIFAR10,
        "cifar100": datasets.CIFAR100,
        "tinyimagenet": TinyImageNet,
    }[name]
    if name == "tinyimagenet":
        root = stack.enter_context(ZipFile(Path(root) / "tiny-imagenet-200.zip"))
    side = 64 if name == "tinyimagenet" else 32
    normalize = [transforms.ToTensor(), transforms.Normalize(*NORMALIZATION[name])]
    aug = [
        transforms.RandomCrop(side, padding=side // 8),
        transforms.RandomHorizontalFlip(),
    ]
    train = cls(root, train=True, transform=transforms.Compose(aug + normalize))
    test = cls(root, train=False, transform=transforms.Compose(normalize))
    clean = copy(train)
    clean.transform = transforms.Compose(normalize)
    server, buckets = partition(
        train.targets, cfg["clients"], cfg["alpha"], cfg["root_size"], cfg["seed"]
    )
    if cfg["smoke"]:
        test = Subset(test, range(cfg["max_test_samples"]))
        buckets = [b[: cfg["max_client_samples"]] for b in buckets]
    return train, Subset(clean, server), test, buckets
