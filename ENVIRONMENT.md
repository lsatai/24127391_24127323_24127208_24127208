# GPU
NVIDIA-SMI 617.14
KMD Version: 617.14
CUDA UMD Version: 13.4

# Python
Python 3.14.0

# Datasets
| Dataset | Source | How obtained | Train / test size |
|---|---|---|---|
| MNIST | torchvision `datasets.MNIST` (downloads the original MNIST files) | `python scripts/download_data.py` | 60,000 / 10,000 |
| CIFAR-10 | torchvision `datasets.CIFAR10` (official Krizhevsky archive, https://www.cs.toronto.edu/~kriz/cifar.html) | same script | 50,000 / 10,000 |
| CIFAR-100 (optional) | torchvision `datasets.CIFAR100` (same page) | same script | 50,000 / 10,000 |

- Data folder: `./data` (not committed to Git; listed in `.gitignore`).
- Downloaded on: <date>, on <machine or Colab>; torchvision version: <version>.
- Splits (to be filled when the loaders are written):
  - MNIST: 50,000 train / 10,000 validation, indices saved in `splits/mnist_val_idx.npy`; test set untouched until final runs.
  - CIFAR: 45,000 train / 5,000 validation, indices saved in `splits/cifar_val_idx.npy`.
- Preprocessing (fill in on Day 3):
  - MNIST: <scaling, flattening>
  - CIFAR: per-channel mean subtraction (global contrast normalization), then ZCA whitening, ZCA epsilon <value>.
- Reference: Krizhevsky, A. (2009). Learning Multiple Layers of Features from Tiny Images. Tech report.
