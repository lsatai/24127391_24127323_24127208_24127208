"""Tests for CIFAR-10 tuning, selection manifests, and final run execution."""

import json
from pathlib import Path
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from dropout_lab.cifar_tune import cifar_arm_config, cifar_tune, cifar_final_runs, CIFAR_ARMS
import dropout_lab.train as training


def tiny_cifar_loaders(config, root, generator):
    """Fast synthetic 2-sample fixture for workflow testing without network access."""
    x = torch.randn(4, 3, 32, 32)
    y = torch.tensor([0, 1, 2, 3])
    ds = TensorDataset(x, y)
    loader = DataLoader(ds, batch_size=2)
    audit = {"path": "test", "seed": 1, "train_count": 4, "val_count": 2, "overlap": 0}
    return loader, loader, audit


BASE_CIFAR = {
    "dataset": "cifar10",
    "model": "convnet",
    "architecture": {
        "conv_filters": [8, 16, 32],
        "fc_units": [32, 32],
        "conv_kernel": 3,
        "pool_kernel": 2,
        "pool_stride": 2,
    },
    "activation": "relu",
    "batch_size": 2,
    "num_threads": 1,
}


def test_cifar_arm_config():
    """Verify that cifar_arm_config sets correct flags for all CIFAR arms."""
    for arm in CIFAR_ARMS:
        cfg = cifar_arm_config(BASE_CIFAR, arm)
        assert cfg["arm"] == arm
        assert cfg["dataset"] == "cifar10"
        assert cfg["model"] == "convnet"
        if arm == "none":
            assert not cfg["dropout"]
            assert not cfg["max_norm"]
        elif arm == "dropout_fc":
            assert cfg["dropout"]
            assert cfg["dropout_p_input"] == 1.0
            assert cfg["dropout_p_conv"] == [1.0, 1.0, 1.0]
            assert cfg["dropout_p_fc"] == [0.5, 0.5, 0.5]
            assert cfg["max_norm"]
            assert cfg["max_norm_c"] == 4.0
        elif arm == "dropout_all":
            assert cfg["dropout"]
            assert cfg["dropout_p_input"] == 0.9
            assert cfg["max_norm"]
            assert cfg["max_norm_c"] == 4.0


def test_cifar_tune_and_final_workflow(tmp_path, monkeypatch):
    """Verify CIFAR tuning runs proxy trials and finals evaluate test once."""
    monkeypatch.setattr(training, "training_loaders", tiny_cifar_loaders)

    test_calls = []

    def mock_test(config, root):
        test_calls.append(config["phase"])
        return tiny_cifar_loaders(config, root, None)[1]

    monkeypatch.setattr(training, "test_loader", mock_test)

    # 1. Run 1-trial x 1-epoch tuning
    selection = cifar_tune(
        BASE_CIFAR,
        tmp_path,
        trials=1,
        epochs=1,
        arms=("none", "dropout_fc"),
        search_seed=42,
    )

    manifest_path = tmp_path / "results" / "cifar_selection.json"
    assert manifest_path.exists()
    assert not selection["test_accessed"]
    assert "none" in selection["winners"]
    assert "dropout_fc" in selection["winners"]

    # 2. Run final runs
    outputs = cifar_final_runs(selection, tmp_path, epochs=1, seeds=[1, 2], group="table4")
    assert len(outputs) == 4  # 2 arms x 2 seeds
    assert len(test_calls) == 4  # exactly 1 test evaluation per final run
    assert all(p == "final" for p in test_calls)
