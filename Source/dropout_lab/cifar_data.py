"""CIFAR-10 data adapter with GCN (Global Contrast Normalization) and ZCA whitening.

Paper Appendix B.2:
- 50K train / 10K test; 5K held out for validation (45K train / 5K val).
- Each image preprocessed by subtracting the mean of each channel (GCN).
- Whitened using ZCA (whitening transform fitted strictly on the training partition).
- No data augmentation.
"""

from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR10


def split_indices(labels, directory, seed=1729, val_size=5000):
    """Create or load reproducible train/val split indices for CIFAR-10."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"cifar10_seed{seed}_val{val_size}.npz"
    labels = np.asarray(labels)
    if not 0 < val_size < len(labels):
        raise ValueError("validation size must be between 0 and dataset length")

    if path.exists():
        with np.load(path) as saved:
            train, val = saved["train"], saved["val"]
    else:
        order = np.random.default_rng(seed).permutation(len(labels))
        val, train = order[:val_size], order[val_size:]
        np.savez(path, train=train, val=val)

    joined = np.concatenate([train, val])
    if (len(val) != val_size or len(joined) != len(labels)
            or not np.array_equal(np.sort(joined), np.arange(len(labels)))):
        raise ValueError(f"Invalid or overlapping saved split: {path}")

    audit = {
        "path": str(path),
        "seed": seed,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "train_count": len(train),
        "val_count": len(val),
        "overlap": 0,
        "train_class_counts": np.bincount(labels[train], minlength=10).tolist(),
        "val_class_counts": np.bincount(labels[val], minlength=10).tolist(),
    }
    return train, val, audit


def apply_gcn(images):
    """Per-image, per-channel mean subtraction.

    Parameters
    ----------
    images : torch.Tensor of shape (N, 3, 32, 32) in float32
    """
    # Channel mean per image: shape (N, 3, 1, 1)
    mean = images.mean(dim=(2, 3), keepdim=True)
    return images - mean


def fit_zca(train_images_flat, epsilon=1e-4):
    """Compute ZCA whitening transform from centered/GCN training images.

    Parameters
    ----------
    train_images_flat : torch.Tensor of shape (N_train, 3072)
    epsilon : float, regularization added to eigenvalues

    Returns
    -------
    mean_vec : torch.Tensor of shape (1, 3072)
    w_zca : torch.Tensor of shape (3072, 3072)
    """
    mean_vec = train_images_flat.mean(dim=0, keepdim=True)
    centered = train_images_flat - mean_vec
    n = centered.shape[0]

    # Covariance matrix: (3072, 3072)
    cov = (centered.T @ centered) / (n - 1)

    # Eigendecomposition: cov = U @ diag(eigenvalues) @ U.T
    eigenvalues, u = torch.linalg.eigh(cov)
    eigenvalues = eigenvalues.clamp_min(0.0)

    # W_zca = U @ diag(1 / sqrt(eigenvalues + epsilon)) @ U.T
    scale = 1.0 / torch.sqrt(eigenvalues + epsilon)
    w_zca = u @ torch.diag(scale) @ u.T
    return mean_vec, w_zca


def apply_zca(images_flat, mean_vec, w_zca):
    """Apply pre-fitted ZCA whitening transform to flat images."""
    centered = images_flat - mean_vec
    return centered @ w_zca


def get_preprocessed_cifar(root, split_seed=1729, val_size=5000, epsilon=1e-4, download=True):
    """Load or compute GCN + ZCA preprocessed CIFAR-10 datasets."""
    root = Path(root)
    cache_dir = root / "splits"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"cifar10_preprocessed_seed{split_seed}_val{val_size}_eps{epsilon:.1e}.pt"

    raw_train = CIFAR10(str(root / "data"), train=True, download=download)
    targets_train = torch.tensor(raw_train.targets, dtype=torch.long)
    train_idx, val_idx, audit = split_indices(targets_train.numpy(), cache_dir, split_seed, val_size)

    if cache_file.exists():
        data = torch.load(cache_file, weights_only=False)
        return data["train_images"], targets_train, train_idx, val_idx, audit, data["mean_vec"], data["w_zca"]

    # Convert uint8 (N, 32, 32, 3) to float32 (N, 3, 32, 32)
    images_raw = torch.tensor(raw_train.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    # 1. Per-channel GCN
    images_gcn = apply_gcn(images_raw)

    # 2. Fit ZCA strictly on the training partition (train_idx)
    images_flat = images_gcn.reshape(len(images_gcn), -1)
    mean_vec, w_zca = fit_zca(images_flat[train_idx], epsilon=epsilon)

    # 3. Apply ZCA to all images (train + val)
    images_zca = apply_zca(images_flat, mean_vec, w_zca).reshape(-1, 3, 32, 32)

    torch.save({
        "train_images": images_zca,
        "mean_vec": mean_vec,
        "w_zca": w_zca,
        "split_seed": split_seed,
        "val_size": val_size,
        "epsilon": epsilon,
    }, cache_file)

    return images_zca, targets_train, train_idx, val_idx, audit, mean_vec, w_zca


def _loader(images, labels, indices, batch_size, shuffle, generator, device):
    x = images[indices].to(device=device, dtype=torch.float32)
    y = labels[indices].to(device)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size,
                      shuffle=shuffle, generator=generator, num_workers=0)


def training_loaders(config, root, generator):
    """Build train and val DataLoaders matching the project's standard interface."""
    root = Path(root)
    split_seed = config.get("split_seed", 1729)
    val_size = config.get("val_size", 5000)
    epsilon = config.get("zca_epsilon", 1e-4)
    download = config.get("download", True)

    images, targets, train_idx, val_idx, audit, _, _ = get_preprocessed_cifar(
        root, split_seed=split_seed, val_size=val_size, epsilon=epsilon, download=download)

    if config.get("phase", "tune") == "final":
        train_idx = np.arange(len(images))

    order = np.random.default_rng(config.get("subset_seed", 2718)).permutation(train_idx)
    size = config.get("train_size", len(order))
    if not 0 < size <= len(order):
        raise ValueError("train_size exceeds available training split")
    train_idx = order[:size]

    device = config.get("data_device", "cpu")
    batch = config.get("batch_size", 128)
    train = _loader(images, targets, train_idx, batch, True, generator, device)
    val = None if config.get("phase", "tune") == "final" else _loader(
        images, targets, val_idx, batch, False, None, device)
    return train, val, audit


def test_loader(config, root):
    """Build test DataLoader, transformed using the train-fitted ZCA whitening."""
    if config.get("phase") != "final":
        raise ValueError("Test data may only be opened in the final phase")

    root = Path(root)
    split_seed = config.get("split_seed", 1729)
    val_size = config.get("val_size", 5000)
    epsilon = config.get("zca_epsilon", 1e-4)
    download = config.get("download", True)

    _, _, _, _, _, mean_vec, w_zca = get_preprocessed_cifar(
        root, split_seed=split_seed, val_size=val_size, epsilon=epsilon, download=download)

    raw_test = CIFAR10(str(root / "data"), train=False, download=download)
    targets_test = torch.tensor(raw_test.targets, dtype=torch.long)
    images_raw = torch.tensor(raw_test.data, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0

    images_gcn = apply_gcn(images_raw)
    images_flat = images_gcn.reshape(len(images_gcn), -1)
    images_zca = apply_zca(images_flat, mean_vec, w_zca).reshape(-1, 3, 32, 32)

    return _loader(images_zca, targets_test, np.arange(len(raw_test)),
                   config.get("batch_size", 128), False, None, config.get("data_device", "cpu"))
