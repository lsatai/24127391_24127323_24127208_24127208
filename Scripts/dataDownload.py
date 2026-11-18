"""Download MNIST, CIFAR-10, and CIFAR-100 datasets into <project_root>/data/."""

from pathlib import Path
from torchvision import datasets

# Resolve project root (one level up from Scripts/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

DATASETS = [
    ("MNIST", datasets.MNIST),
    ("CIFAR10", datasets.CIFAR10),
    ("CIFAR100", datasets.CIFAR100),
]

for name, cls in DATASETS:
    for train in (True, False):
        split = "train" if train else "test"
        ds = cls(str(DATA_DIR), train=train, download=True)
        print(f"[OK] {name} ({split}): {len(ds)} samples")
