"""Equal-budget, validation-only MNIST random search."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
from .train import fit, atomic_json, fingerprint

ARMS = ("none", "l2", "maxnorm", "dropout_l2", "dropout_maxnorm")


def arm_config(base, arm):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    cfg = deepcopy(base)
    cfg.update(arm=arm, dropout=arm.startswith("dropout"),
               max_norm="maxnorm" in arm, max_norm_c=2.0,
               l2_lambda=1e-4 if "l2" in arm else 0.0,
               dropout_p_input=0.8 if arm.startswith("dropout") else 1.0,
               dropout_p_hidden=0.5 if arm.startswith("dropout") else 1.0)
    return cfg


def tune(base, root, trials=8, epochs=20, arms=ARMS, search_seed=31415):
    if trials < 1 or epochs < 1:
        raise ValueError("Positive tuning budget required")
    winners, records = {}, []
    for arm in arms:
        rng = np.random.default_rng(search_seed)  # same relative search coverage per arm
        candidates = []
        for trial in range(trials):
            cfg = arm_config(base, arm)
            cfg.update(phase="tune", epochs=epochs, seed=1,
                       learning_rate=float(10 ** rng.uniform(-1.5, -.5) * (10 if cfg["dropout"] else 1)),
                       lr_decay_epochs=float(rng.choice([5, 10, 20])),
                       momentum_start=0.5, momentum_ramp_epochs=10)
            if "l2" in arm:
                cfg["l2_lambda"] = float(10 ** rng.uniform(-6, -3))
            run_id = fingerprint({**cfg, "search_trial": trial})
            record = {"arm": arm, "trial": trial, "run_id": run_id, "config": cfg,
                      "test_accessed": False}
            try:
                result = fit(cfg, root, run_id=run_id)
                score = result["results"]["validation"]["error_pct"]
                record.update(status="complete", validation_error_pct=score)
                candidates.append((score, trial, cfg, run_id))
            except FloatingPointError as exc:
                record.update(status="failed", reason=str(exc))
            records.append(record)
            atomic_json(Path(root) / "results" / "mnist_tuning_trials.json", records)
        if not candidates:
            raise RuntimeError(f"All {trials} trials failed for {arm}; inspect trial logs")
        score, trial, cfg, run_id = min(candidates, key=lambda c: (c[0], c[1]))
        winners[arm] = {"config": cfg, "run_id": run_id, "validation_error_pct": score,
                        "trial": trial, "trial_budget": trials}
    selection = {"selection_rule": "lowest last-epoch validation error; ties by trial index",
                 "search_seed": search_seed, "test_accessed": False,
                 "trials_per_arm": trials, "proxy_epochs": epochs, "winners": winners}
    atomic_json(Path(root) / "results" / "mnist_selection.json", selection)
    return selection


def final_runs(selection, root, epochs=70, seeds=range(1, 6), group="table9"):
    outputs = []
    for arm, winner in selection["winners"].items():
        for seed in seeds:
            cfg = dict(winner["config"])
            cfg.pop("train_size", None)
            cfg.update(phase="final", epochs=epochs, seed=int(seed), group=group,
                       selected_from=winner["run_id"])
            outputs.append(fit(cfg, root))
    return outputs
