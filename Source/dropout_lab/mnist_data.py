"""MNIST data adapter, separate from the CIFAR preprocessing pipeline.

Only training images are instantiated in tune/sanity/supplementary phases.
Final training merges train+validation; the test dataset is opened afterwards.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST


def split_indices(labels, directory, seed=1729, val_size=10000):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"mnist_seed{seed}_val{val_size}.npz"
    labels = np.asarray(labels)
    if not 0 < val_size < len(labels):
        raise ValueError("validation size must be between 0 and dataset length")
    if path.exists():
        with np.load(path) as saved:
            train, val = saved["train"], saved["val"]
    else:
        # Random holdout matches Appendix B.1 (not a stratified replacement).
        order = np.random.default_rng(seed).permutation(len(labels))
        val, train = order[:val_size], order[val_size:]
        np.savez(path, train=train, val=val)
    joined = np.concatenate([train, val])
    if (len(val) != val_size or len(joined) != len(labels)
            or not np.array_equal(np.sort(joined), np.arange(len(labels)))):
        raise ValueError(f"Invalid or overlapping saved split: {path}")
    audit = {"path": str(path), "seed": seed,
             "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
             "train_count": len(train), "val_count": len(val), "overlap": 0,
             "train_class_counts": np.bincount(labels[train], minlength=10).tolist(),
             "val_class_counts": np.bincount(labels[val], minlength=10).tolist()}
    return train, val, audit


def _loader(images, labels, indices, batch_size, shuffle, generator, device):
    x = images[indices].unsqueeze(1).to(device=device, dtype=torch.float32).div_(255)
    y = labels[indices].to(device)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size,
                      shuffle=shuffle, generator=generator, num_workers=0)


def training_loaders(config, root, generator):
    root = Path(root)
    raw = MNIST(str(root / "data"), train=True, download=config.get("download", True))
    train_idx, val_idx, audit = split_indices(
        raw.targets.numpy(), root / "splits", config.get("split_seed", 1729))
    if config.get("phase", "tune") == "final":
        train_idx = np.arange(len(raw))
    # Nested subsets, independent of model seed: fair size comparisons.
    order = np.random.default_rng(config.get("subset_seed", 2718)).permutation(train_idx)
    size = config.get("train_size", len(order))
    if not 0 < size <= len(order):
        raise ValueError("train_size exceeds the available training split")
    train_idx = order[:size]
    device = config.get("data_device", "cpu")
    batch = config.get("batch_size", 128)
    train = _loader(raw.data, raw.targets, train_idx, batch, True, generator, device)
    val = None if config.get("phase", "tune") == "final" else _loader(
        raw.data, raw.targets, val_idx, batch, False, None, device)
    return train, val, audit


def test_loader(config, root):
    if config.get("phase") != "final":
        raise ValueError("Test data may only be opened in the final phase")
    raw = MNIST(str(Path(root) / "data"), train=False, download=config.get("download", True))
    return _loader(raw.data, raw.targets, np.arange(len(raw)),
                   config.get("batch_size", 128), False, None, config.get("data_device", "cpu"))
