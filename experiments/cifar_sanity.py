"""CIFAR Sanity Checks: real-CIFAR batch overfit, exact p=1 check, and smoke training."""

import argparse
from pathlib import Path
import sys
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.models import build_model
from dropout_lab.cifar_data import training_loaders
from dropout_lab.train import fit, atomic_json, set_all_seeds


def run(root, epochs=3):
    """Run CIFAR sanity checks on real data."""
    root = Path(root)
    cfg = {
        "dataset": "cifar10",
        "model": "convnet",
        "architecture": {
            "conv_filters": [32, 64, 128],  # compact sanity architecture for quick execution
            "fc_units": [256, 256],
            "conv_kernel": 5,
            "pool_kernel": 3,
            "pool_stride": 2,
        },
        "activation": "relu",
        "phase": "sanity",
        "arm": "none",
        "dropout": False,
        "seed": 1,
        "epochs": epochs,
        "batch_size": 128,
        "learning_rate": 0.05,
        "lr_schedule": "constant",
        "momentum": 0.9,
        "momentum_start": 0.9,
        "momentum_ramp_epochs": 0,
        "init_std": 0.02,
        "train_size": 1024,  # fast subset for sanity timing
        "num_threads": 4,
    }

    torch.set_num_threads(4)
    loader, _, audit = training_loaders(cfg, root, torch.Generator().manual_seed(1))
    x, y = next(iter(loader))

    # 1. Exact p=1 equivalence check
    set_all_seeds(11)
    a = build_model(cfg)
    set_all_seeds(11)
    b = build_model(dict(
        cfg,
        dropout=True,
        dropout_p_input=1.0,
        dropout_p_conv=[1.0, 1.0, 1.0],
        dropout_p_fc=[1.0, 1.0, 1.0],
    ))

    oa = torch.optim.SGD(a.parameters(), lr=0.01)
    ob = torch.optim.SGD(b.parameters(), lr=0.01)
    for _ in range(5):
        for model, opt in ((a, oa), (b, ob)):
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()

    equal = all(torch.equal(u, v) for u, v in zip(a.parameters(), b.parameters()))

    # 2. Single-batch overfitting verification
    from dropout_lab.layers import max_norm_
    overfit_opt = torch.optim.Adam(a.parameters(), lr=0.001)
    for _ in range(150):
        overfit_opt.zero_grad()
        loss = F.cross_entropy(a(x), y)
        loss.backward()
        overfit_opt.step()
        max_norm_(a, 4.0)
    overfit_loss = F.cross_entropy(a(x), y).item()

    # 3. Short training run
    baseline = fit(cfg, root)

    result = {
        "p1_exact": equal,
        "single_batch_loss": overfit_loss,
        "validation_accuracy": baseline["results"]["validation"]["accuracy"],
        "mean_train_epoch_seconds": baseline["results"]["train_seconds"] / epochs,
        "parameter_count": baseline["parameter_count"],
        "split": audit,
        "test_accessed": False,
        "baseline_run": baseline["fingerprint"],
        "architecture_deviation": "Compact sanity ConvNet: [32, 64, 128] + [256, 256]",
        "passed": bool(equal and overfit_loss < 0.1),
    }

    atomic_json(root / "results" / "cifar_sanity.json", result)
    print("\nCIFAR Sanity Check Summary:")
    print(f"  p=1 exact equivalence: {equal}")
    print(f"  Single batch overfit loss: {overfit_loss:.4f} (target < 0.1)")
    print(f"  Parameter count: {baseline['parameter_count']}")
    print(f"  Mean seconds/epoch: {result['mean_train_epoch_seconds']:.2f}s")
    print(f"  All sanity checks passed: {result['passed']}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--epochs", type=int, default=3)
    args = p.parse_args()
    if not run(args.output_root, args.epochs)["passed"]:
        raise SystemExit(1)
