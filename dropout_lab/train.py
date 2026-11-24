"""Fixed-budget SGD, post-step max-norm, atomic checkpoints and CPU resume."""
from pathlib import Path
import hashlib
import csv
import io
import json
import math
import platform
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from .eval import evaluate
from .layers import max_norm_
from .models import build_model


def training_loaders(config, root, generator):
    dataset = config.get("dataset", "mnist").lower()
    if dataset == "mnist":
        from .mnist_data import training_loaders as mnist_loaders
        return mnist_loaders(config, root, generator)
    elif dataset in {"cifar", "cifar10", "cifar-10"}:
        from .cifar_data import training_loaders as cifar_loaders
        return cifar_loaders(config, root, generator)
    else:
        raise NotImplementedError(f"Unsupported dataset: {dataset}")


def test_loader(config, root):
    dataset = config.get("dataset", "mnist").lower()
    if dataset == "mnist":
        from .mnist_data import test_loader as mnist_test_loader
        return mnist_test_loader(config, root)
    elif dataset in {"cifar", "cifar10", "cifar-10"}:
        from .cifar_data import test_loader as cifar_test_loader
        return cifar_test_loader(config, root)
    else:
        raise NotImplementedError(f"Unsupported dataset: {dataset}")


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fingerprint(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def save_history(root, run_id, history):
    path = Path(root) / 'logs' / f'{run_id}.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=['epoch','train_loss','train_acc',
                            'val_loss','val_acc','learning_rate','momentum','seconds'])
    writer.writeheader()
    writer.writerows(history)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(stream.getvalue(), encoding='utf-8')
    tmp.replace(path)


def schedule(config, epoch):
    """Zero-based epoch; linear momentum ramp and explicit LR schedule."""
    lr = config.get("learning_rate", 0.1)
    kind = config.get("lr_schedule", "decay")
    if kind == "decay":
        lr /= 1 + epoch / config.get("lr_decay_epochs", 10)
    elif kind == "step":
        lr *= config.get("lr_gamma", 0.1) ** (epoch // config.get("lr_step_epochs", 30))
    elif kind != "constant":
        raise ValueError("Unknown lr_schedule")
    target, start = config.get("momentum", .95), config.get("momentum_start", .5)
    ramp = config.get("momentum_ramp_epochs", 10)
    return lr, target if ramp == 0 else start + (target - start) * min(epoch / ramp, 1)


def validate_config(config):
    if config.get("phase", "tune") not in {"tune", "sanity", "supplementary", "final"}:
        raise ValueError("Invalid experiment phase")
    for key, default in (("epochs", 70), ("batch_size", 128)):
        if not isinstance(config.get(key, default), int) or config.get(key, default) <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key, default in (("learning_rate", .1), ("lr_decay_epochs", 10), ("lr_step_epochs", 30)):
        if not math.isfinite(config.get(key, default)) or config.get(key, default) <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key, default in (("momentum", .95), ("momentum_start", .5)):
        if not 0 <= config.get(key, default) < 1:
            raise ValueError(f"{key} must be in [0,1)")
    if config.get("momentum_ramp_epochs", 10) < 0 or config.get("l2_lambda", 0) < 0:
        raise ValueError("ramp duration and L2 must be nonnegative")
    if config.get("phase") == "final" and "train_size" in config:
        raise ValueError("Final runs must retrain on all training images")
    schedule(config, 0)


def train_epoch(model, loader, optimizer, device, max_norm_c=None):
    model.train()
    loss_sum, correct, count = 0.0, 0, 0
    start = time.perf_counter()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss; record trial as failed")
        loss.backward()
        optimizer.step()
        if max_norm_c is not None:
            max_norm_(model, max_norm_c)
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        count += len(y)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    return {"train_loss": loss_sum / count, "train_acc": correct / count,
            "seconds": time.perf_counter() - start}


def rng_state(generator):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "loader": generator.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state, generator):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    generator.set_state(state["loader"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def fit(config, root, run_id=None, logger=None, force=False, loaders=None, stop_after=None):
    """Resume at epoch boundaries. stop_after is an interruption-test hook.

    Checkpoints are trusted local pickle files; never load untrusted .pt files.
    Non-final runs NEVER instantiate MNIST's test partition.
    """
    config = dict(config)
    config.setdefault("phase", "tune")
    validate_config(config)
    root = Path(root)
    run_id = run_id or fingerprint(config)
    result_path = root / "results" / f"{run_id}.json"
    checkpoint = root / "checkpoints" / f"{run_id}.pt"
    config_hash = fingerprint(config)
    if force:
        # Remove stale completion markers BEFORE restarting. Otherwise a crash
        # during --force could make the next invocation skip the interrupted run.
        result_path.unlink(missing_ok=True)
        checkpoint.unlink(missing_ok=True)
    if result_path.exists() and not force:
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        if saved.get("config_hash") != config_hash:
            raise ValueError("Existing run id belongs to a different configuration")
        if saved.get("results", {}).get("status") == "complete":
            if logger:
                for row in saved["history"]:
                    logger.log(row)
            else:
                save_history(root, run_id, saved['history'])
            return saved
    torch.set_num_threads(config.get("num_threads", 4))
    set_all_seeds(config.get("seed", 1))
    device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(config.get("seed", 1))
    model = build_model(config).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.get("learning_rate", .1),
                                momentum=config.get("momentum_start", .5),
                                weight_decay=config.get("l2_lambda", 0))
    train_loader, val_loader, audit = loaders if loaders is not None else training_loaders(config, root, generator)
    history, start_epoch = [], 0
    if checkpoint.exists() and not force:
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved["config_hash"] != config_hash:
            raise ValueError("Checkpoint configuration mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, start_epoch = saved["history"], saved["epoch"]
        restore_rng(saved["rng"], generator)
    for epoch in range(start_epoch, config.get("epochs", 70)):
        lr, momentum = schedule(config, epoch)
        for group in optimizer.param_groups:
            group.update(lr=lr, momentum=momentum)
        row = train_epoch(model, train_loader, optimizer, device,
                          config.get("max_norm_c", 2) if config.get("max_norm", False) else None)
        val = evaluate(model, val_loader, device) if val_loader is not None else None
        row.update(epoch=epoch + 1, learning_rate=lr, momentum=momentum,
                   val_loss=val["loss"] if val else None, val_acc=val["accuracy"] if val else None)
        history.append(row)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tmp = checkpoint.with_suffix(".tmp")
        torch.save({"config": config, "config_hash": config_hash, "epoch": epoch + 1,
                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history, "rng": rng_state(generator)}, tmp)
        tmp.replace(checkpoint)
        if logger is None:
            save_history(root, run_id, history)
        print(f"[{run_id}] epoch {epoch+1}: loss={row['train_loss']:.4f} "
              f"val_acc={row['val_acc']} seconds={row['seconds']:.2f}", flush=True)
        if stop_after is not None and epoch + 1 >= stop_after:
            return {"results": {"status": "interrupted"}, "history": history}
    if logger:
        for row in history:
            logger.log(row)
    metrics = {"status": "complete", "validation": evaluate(model, val_loader, device) if val_loader else None,
               "test_accessed": False, "train_seconds": sum(r["seconds"] for r in history),
               "updates": len(train_loader) * len(history),
               "train_eval": evaluate(model, train_loader, device)}
    if config["phase"] == "final":
        metrics["test"] = evaluate(model, test_loader(config, root), device)
        metrics["test_accessed"] = True
    output = {"fingerprint": run_id, "config_hash": config_hash, "config": config,
              "results": metrics, "history": history, "split": audit,
              "checkpoint": str(checkpoint), "parameter_count": sum(p.numel() for p in model.parameters()),
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "numpy": np.__version__, "device": str(device),
                              "hardware": torch.cuda.get_device_name() if str(device).startswith("cuda") else platform.processor()}}
    atomic_json(result_path, output)
    return output
