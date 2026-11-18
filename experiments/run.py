"""
Experiment launcher: reads a YAML config, computes a fingerprint,
skips finished runs, sets seeds, and calls the training function.

Usage:
    python experiments/run.py configs/mnist_baseline.yaml
    python experiments/run.py configs/cifar10_dropout_all.yaml
"""

import argparse
import hashlib
import json
import os
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml

# ---------------------------------------------------------------------------
# Paths – always relative to the project root
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
LOGS_DIR = PROJECT_ROOT / "logs"


# ---------------------------------------------------------------------------
# Seed utilities
# ---------------------------------------------------------------------------
def set_all_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic algorithms (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Config fingerprint
# ---------------------------------------------------------------------------
def compute_fingerprint(config_text: str) -> str:
    """Return the first 8 hex characters of the SHA-256 hash of *config_text*."""
    return hashlib.sha256(config_text.encode("utf-8")).hexdigest()[:8]


# ---------------------------------------------------------------------------
# CSV logger
# ---------------------------------------------------------------------------
class CSVLogger:
    """Append per-epoch metrics to a CSV file."""

    def __init__(self, path: Path, fieldnames: list[str]) -> None:
        self.path = path
        self.fieldnames = fieldnames
        self._file = open(path, "w", encoding="utf-8", newline="")
        self._file.write(",".join(fieldnames) + "\n")
        self._file.flush()

    def log(self, row: dict) -> None:
        values = [str(row.get(f, "")) for f in self.fieldnames]
        self._file.write(",".join(values) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


# ---------------------------------------------------------------------------
# Stub training function (to be replaced with real training later)
# ---------------------------------------------------------------------------
def train(config: dict, logger: CSVLogger) -> dict:
    """
    Training function stub.

    Parameters
    ----------
    config : dict
        The full experiment configuration.
    logger : CSVLogger
        Logger for per-epoch metrics.

    Returns
    -------
    dict
        A dictionary of results (test_loss, test_accuracy, etc.).
    """
    # TODO: implement real training loop
    print(f"  [STUB] Training with config: {config}")

    # Simulate a few epochs of logging so the CSV isn't empty
    for epoch in range(1, min(config.get("epochs", 3), 3) + 1):
        logger.log({
            "epoch": epoch,
            "train_loss": 0.0,
            "train_acc": 0.0,
            "val_loss": 0.0,
            "val_acc": 0.0,
        })

    return {
        "test_loss": 0.0,
        "test_accuracy": 0.0,
        "status": "stub",
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Run one experiment from a YAML config.")
    parser.add_argument("config", type=str, help="Path to the YAML config file.")
    parser.add_argument("--force", action="store_true", help="Re-run even if results exist.")
    args = parser.parse_args()

    # --- 1. Read config -------------------------------------------------------
    config_path = Path(args.config).resolve()
    if not config_path.exists():
        print(f"[ERROR] Config file not found: {config_path}")
        sys.exit(1)

    config_text = config_path.read_text(encoding="utf-8")
    config = yaml.safe_load(config_text)
    print(f"[INFO] Loaded config: {config_path.name}")

    # --- 2. Compute fingerprint -----------------------------------------------
    fingerprint = compute_fingerprint(config_text)
    print(f"[INFO] Config fingerprint: {fingerprint}")

    # --- 3. Check for existing results ----------------------------------------
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    result_file = RESULTS_DIR / f"{fingerprint}.json"
    if result_file.exists() and not args.force:
        print(f"[SKIP] Already done – results at {result_file}")
        sys.exit(0)

    # --- 4. Set seeds ---------------------------------------------------------
    seed = config.get("seed", 42)
    set_all_seeds(seed)
    print(f"[INFO] Seeds set to {seed}")

    # --- 5. Run training ------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config["device"] = device
    print(f"[INFO] Using device: {device}")

    csv_path = LOGS_DIR / f"{fingerprint}.csv"
    logger = CSVLogger(csv_path, ["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])

    print("[INFO] Starting training...")
    results = train(config, logger)
    logger.close()

    # --- 6. Save results ------------------------------------------------------
    output = {
        "fingerprint": fingerprint,
        "config": config,
        "results": results,
        "csv_log": str(csv_path),
        "started_at": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "device": device,
        "pytorch_version": torch.__version__,
    }

    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"[DONE] Results saved to {result_file}")
    print(f"[DONE] Epoch log saved to {csv_path}")


if __name__ == "__main__":
    main()
