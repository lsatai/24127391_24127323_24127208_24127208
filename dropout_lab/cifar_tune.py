"""Equal-budget, validation-only CIFAR-10 hyperparameter tuning and final runs."""

from copy import deepcopy
from pathlib import Path
import json
import numpy as np

from .train import fit, atomic_json, fingerprint

CIFAR_ARMS = ("none", "dropout_fc", "dropout_all")


def cifar_arm_config(base, arm):
    """Build base configuration for a specific CIFAR regularization arm."""
    if arm not in CIFAR_ARMS:
        raise ValueError(f"Unknown CIFAR arm: {arm}; must be one of {CIFAR_ARMS}")
    cfg = deepcopy(base)
    cfg.update(
        dataset="cifar10",
        model="convnet",
        arm=arm,
        dropout=arm.startswith("dropout"),
        max_norm=arm.startswith("dropout") or cfg.get("max_norm", False),
        max_norm_c=4.0,
    )

    if arm == "none":
        cfg.update(
            dropout=False,
            dropout_p_input=1.0,
            dropout_p_conv=[1.0, 1.0, 1.0],
            dropout_p_fc=[1.0, 1.0, 1.0],
            max_norm=False,
        )
    elif arm == "dropout_fc":
        cfg.update(
            dropout=True,
            dropout_p_input=1.0,
            dropout_p_conv=[1.0, 1.0, 1.0],
            dropout_p_fc=[0.5, 0.5, 0.5],
            max_norm=True,
            max_norm_c=4.0,
        )
    elif arm == "dropout_all":
        cfg.update(
            dropout=True,
            dropout_p_input=0.9,
            dropout_p_conv=[0.75, 0.75, 0.5],
            dropout_p_fc=[0.5, 0.5, 0.5],
            max_norm=True,
            max_norm_c=4.0,
        )
    return cfg


def cifar_tune(base, root, trials=6, epochs=30, arms=CIFAR_ARMS, search_seed=31415):
    """Equal-budget random search across CIFAR arms on the 5K validation holdout."""
    if trials < 1 or epochs < 1:
        raise ValueError("Positive tuning budget required")

    root = Path(root)
    winners, records = {}, []

    for arm in arms:
        rng = np.random.default_rng(search_seed)
        candidates = []
        for trial in range(trials):
            cfg = cifar_arm_config(base, arm)
            # Paper: learning rate for dropout models should be 10-100x higher than baseline
            lr_exp = rng.uniform(-1.8, -0.6) if cfg["dropout"] else rng.uniform(-2.5, -1.3)
            lr = float(10 ** lr_exp)
            decay_epochs = float(rng.choice([10, 15, 20]))

            cfg.update(
                phase="tune",
                epochs=epochs,
                seed=1,
                learning_rate=lr,
                lr_decay_epochs=decay_epochs,
                momentum=0.95,
                momentum_start=0.5,
                momentum_ramp_epochs=10,
            )

            run_id = fingerprint({**cfg, "search_trial": trial})
            record = {
                "dataset": "cifar10",
                "arm": arm,
                "trial": trial,
                "run_id": run_id,
                "config": cfg,
                "test_accessed": False,
            }

            try:
                result = fit(cfg, root, run_id=run_id)
                score = result["results"]["validation"]["error_pct"]
                record.update(status="complete", validation_error_pct=score)
                candidates.append((score, trial, cfg, run_id))
            except FloatingPointError as exc:
                record.update(status="failed", reason=str(exc))

            records.append(record)
            atomic_json(root / "results" / "cifar_tuning_trials.json", records)

        if not candidates:
            raise RuntimeError(f"All {trials} trials failed for CIFAR arm {arm}; inspect trial logs")

        score, trial, cfg, run_id = min(candidates, key=lambda c: (c[0], c[1]))
        winners[arm] = {
            "config": cfg,
            "run_id": run_id,
            "validation_error_pct": score,
            "trial": trial,
            "trial_budget": trials,
        }

    selection = {
        "dataset": "cifar10",
        "selection_rule": "lowest last-epoch validation error; ties broken by trial index",
        "search_seed": search_seed,
        "test_accessed": False,
        "trials_per_arm": trials,
        "proxy_epochs": epochs,
        "winners": winners,
    }
    atomic_json(root / "results" / "cifar_selection.json", selection)
    return selection


def cifar_final_runs(selection, root, epochs=80, seeds=range(1, 4), group="table4"):
    """Retrain winning configurations on all 50K images and evaluate test set once per run."""
    root = Path(root)
    outputs = []
    for arm, winner in selection["winners"].items():
        for seed in seeds:
            cfg = dict(winner["config"])
            cfg.pop("train_size", None)
            cfg.update(
                phase="final",
                epochs=epochs,
                seed=int(seed),
                group=group,
                selected_from=winner["run_id"],
            )
            outputs.append(fit(cfg, root))
    return outputs
