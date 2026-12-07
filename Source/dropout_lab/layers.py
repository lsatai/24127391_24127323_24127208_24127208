from contextlib import contextmanager
import math

import torch
from torch import nn


class Dropout(nn.Module):
    def __init__(self, p=0.5, convention="paper"):
        super().__init__()
        if not math.isfinite(p) or not 0 < p <= 1:
            raise ValueError("keep probability must be in (0, 1]")
        if convention not in {"paper", "inverted"}:
            raise ValueError("convention must be paper or inverted")
        self.p = float(p)
        self.convention = convention

    def forward(self, x):
        if self.p == 1:
            return x  # also avoids consuming RNG in the p=1 baseline check
        if self.training:
            mask = torch.empty_like(x).bernoulli_(self.p)
            return x * mask / (self.p if self.convention == "inverted" else 1)
        return x * self.p if self.convention == "paper" else x

    def extra_repr(self):
        return f"keep_p={self.p}, convention={self.convention}"


@torch.no_grad()
def max_norm_(model, c):
    if not math.isfinite(c) or c <= 0:
        raise ValueError("max-norm c must be positive and finite")
    for layer in model.modules():
        if isinstance(layer, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
            w = layer.weight
            norms = w.flatten(1).norm(2, dim=1)
            scale = (c / norms.clamp_min(torch.finfo(w.dtype).tiny)).clamp(max=1)
            w.mul_(scale.reshape(-1, *([1] * (w.ndim - 1))))


@contextmanager
def mc_dropout(model):
    states = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        for m in model.modules():
            if isinstance(m, Dropout):
                m.train()
        yield
    finally:
        for module, training in states:
            module.training = training
