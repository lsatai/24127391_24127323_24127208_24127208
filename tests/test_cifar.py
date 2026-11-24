"""Tests for CIFAR ConvNet, GCN, ZCA whitening, and pipeline integration."""

import numpy as np
import pytest
import torch
from torch import nn

from dropout_lab.cifar_data import apply_gcn, fit_zca, apply_zca, split_indices
from dropout_lab.cifar_models import ConvNet, build_convnet
from dropout_lab.models import build_model
from dropout_lab.layers import Dropout, max_norm_


def test_convnet_forward_shape():
    """Verify ConvNet produces (B, 10) logits for (B, 3, 32, 32) inputs."""
    model = ConvNet(
        conv_filters=(32, 64, 128),  # smaller filters for fast unit test
        fc_units=(128, 128),
        num_classes=10,
        p_input=0.9,
        p_conv=(0.75, 0.75, 0.75),
        p_fc=(0.5, 0.5, 0.5),
    )
    x = torch.randn(4, 3, 32, 32)
    model.train()
    out_train = model(x)
    assert out_train.shape == (4, 10)

    model.eval()
    out_eval = model(x)
    assert out_eval.shape == (4, 10)


def test_convnet_eval_deterministic():
    """Eval mode with paper weight scaling must be deterministic."""
    model = ConvNet(
        conv_filters=(16, 32, 64),
        fc_units=(64, 64),
        p_input=0.8,
        p_conv=(0.7, 0.7, 0.7),
        p_fc=(0.5, 0.5, 0.5),
        convention="paper",
    )
    model.eval()
    x = torch.randn(2, 3, 32, 32)
    out1 = model(x)
    out2 = model(x)
    torch.testing.assert_close(out1, out2)


def test_build_convnet_arms():
    """Check that build_convnet configures keep probabilities matching each arm."""
    # 1. Baseline: all keep_p == 1.0
    cfg_base = {"dataset": "cifar10", "model": "convnet", "arm": "none", "dropout": False}
    m_base = build_convnet(cfg_base)
    for m in m_base.modules():
        if isinstance(m, Dropout):
            assert m.p == 1.0

    # 2. FC-only dropout
    cfg_fc = {
        "dataset": "cifar10",
        "model": "convnet",
        "arm": "dropout_fc",
        "dropout": True,
        "dropout_p_fc": [0.5, 0.5, 0.5],
    }
    m_fc = build_convnet(cfg_fc)
    assert m_fc.drop_in.p == 1.0
    assert m_fc.drop_conv2.p == 1.0
    assert m_fc.drop_conv3.p == 1.0
    assert m_fc.drop_fc1.p == 0.5
    assert m_fc.drop_fc2.p == 0.5
    assert m_fc.drop_out.p == 0.5

    # 3. All-layer dropout
    cfg_all = {
        "dataset": "cifar10",
        "model": "convnet",
        "arm": "dropout_all",
        "dropout": True,
        "dropout_p_input": 0.9,
        "dropout_p_conv": [0.9, 0.75, 0.75],
        "dropout_p_fc": [0.5, 0.5, 0.5],
    }
    m_all = build_convnet(cfg_all)
    assert m_all.drop_in.p == 0.9
    assert m_all.drop_conv2.p == 0.75
    assert m_all.drop_conv3.p == 0.75
    assert m_all.drop_fc1.p == 0.5
    assert m_all.drop_fc2.p == 0.5
    assert m_all.drop_out.p == 0.5


def test_build_model_routing():
    """Verify build_model routes correctly between MLP and ConvNet."""
    m_mnist = build_model({"dataset": "mnist", "model": "mlp"})
    assert not isinstance(m_mnist, ConvNet)

    m_cifar = build_model({"dataset": "cifar10", "model": "convnet"})
    assert isinstance(m_cifar, ConvNet)


def test_convnet_max_norm():
    """Verify max_norm_ projects incoming filter weights of Conv2d and Linear."""
    model = ConvNet(
        conv_filters=(16, 32, 64),
        fc_units=(64, 64),
        init_std=5.0,  # deliberately large weights
    )
    c = 4.0
    max_norm_(model, c=c)
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            norms = m.weight.flatten(1).norm(2, dim=1)
            assert (norms <= c + 1e-5).all(), f"Norm exceeded c: {norms.max().item()}"


def test_gcn_zero_mean_per_channel():
    """Per-image, per-channel mean after GCN must be zero."""
    images = torch.randn(8, 3, 32, 32) * 50 + 128
    gcn = apply_gcn(images)
    channel_means = gcn.mean(dim=(2, 3))  # shape (8, 3)
    torch.testing.assert_close(channel_means, torch.zeros_like(channel_means), atol=1e-4, rtol=1e-4)


def test_zca_whitening_covariance():
    """Covariance of whitened data should be approximately identity on small epsilon."""
    n_samples = 500
    dim = 15
    torch.manual_seed(42)
    data = torch.randn(n_samples, dim)
    mean_vec, w_zca = fit_zca(data, epsilon=1e-7)
    whitened = apply_zca(data, mean_vec, w_zca)

    # Covariance of whitened data:
    centered = whitened - whitened.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / (n_samples - 1)
    eye = torch.eye(dim)
    torch.testing.assert_close(cov, eye, atol=1e-3, rtol=1e-3)


def test_cifar_split_indices(tmp_path):
    """Check reproducible 45K/5K split with zero overlap."""
    labels = np.random.randint(0, 10, size=50000)
    train, val, audit = split_indices(labels, tmp_path, seed=1729, val_size=5000)
    assert len(train) == 45000
    assert len(val) == 5000
    assert len(set(train).intersection(set(val))) == 0
    assert audit["overlap"] == 0
    assert len(audit["train_class_counts"]) == 10
    assert len(audit["val_class_counts"]) == 10
