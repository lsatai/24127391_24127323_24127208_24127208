"""Deterministic weight scaling and Monte-Carlo prediction averaging."""
import torch
from torch.nn import functional as F
from .layers import mc_dropout


@torch.no_grad()
def evaluate(model, loader, device="cpu", samples=0, averaging="arithmetic"):
    if samples < 0 or int(samples) != samples:
        raise ValueError("samples must be a nonnegative integer")
    if averaging not in {"arithmetic", "geometric"}:
        raise ValueError("averaging must be arithmetic or geometric")
    states = [(m, m.training) for m in model.modules()]
    loss, correct, count = 0.0, 0, 0
    try:
        model.eval()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if samples:
                with mc_dropout(model):
                    # Streaming sum avoids storing k full prediction tensors.
                    total = None
                    for _ in range(samples):
                        logits = model(x)
                        value = logits.softmax(1) if averaging == "arithmetic" else logits.log_softmax(1)
                        total = value if total is None else total + value
                    mean = total / samples
                    log_probs = (mean.clamp_min(torch.finfo(mean.dtype).tiny).log()
                                 if averaging == "arithmetic" else mean.log_softmax(1))
            else:
                log_probs = model(x).log_softmax(1)
            loss += F.nll_loss(log_probs, y, reduction="sum").item()
            correct += (log_probs.argmax(1) == y).sum().item()
            count += y.numel()
    finally:
        for module, state in states:
            module.training = state
    if not count:
        raise ValueError("Cannot evaluate an empty loader")
    return {"loss": loss / count, "accuracy": correct / count,
            "error_pct": 100 * (1 - correct / count), "count": count,
            "samples": samples, "averaging": averaging if samples else "weight_scaling"}
