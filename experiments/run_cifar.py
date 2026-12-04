"""One-command CIFAR-10 reproduction pipeline (Member B track).

Stages:
  tune:    Equal-budget validation-only random search (default 6 trials, 30 proxy epochs)
  finals:  Multi-seed full-scale training on all 50K images (default 3 seeds, 80 epochs)
  report:  Export side-by-side comparison tables against paper Table 4 and gate checks

Usage:
  python experiments/run_cifar.py --smoke
  python experiments/run_cifar.py --stages tune
  python experiments/run_cifar.py --stages finals report
  python experiments/run_cifar.py  # full workflow
"""

import argparse
import json
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.cifar_tune import cifar_tune, cifar_final_runs
from experiments.cifar_sanity import run as cifar_sanity
from experiments.report import export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--config", type=Path,
                   default=Path(__file__).resolve().parents[1] / "configs" / "cifar10_baseline.yaml")
    p.add_argument("--stages", nargs="+", choices=["tune", "finals", "report"],
                   default=["tune", "finals", "report"])
    p.add_argument("--trials", type=int, default=6,
                   help="Number of random hyperparameter trials per arm (default: 6)")
    p.add_argument("--proxy-epochs", type=int, default=30,
                   help="Epochs per tuning proxy run (default: 30)")
    p.add_argument("--epochs", type=int, default=80,
                   help="Epochs for final full-dataset runs (default: 80)")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3],
                   help="Seeds for final runs (default: 1 2 3)")
    p.add_argument("--smoke", action="store_true",
                   help="Run sanity check and report export only, avoiding long training")
    args = p.parse_args()

    if len(set(args.seeds)) != len(args.seeds):
        p.error("Seeds must be unique")

    if args.smoke:
        print("[SMOKE] Running CIFAR sanity check...")
        sanity_res = cifar_sanity(args.output_root)
        if not sanity_res["passed"]:
            print("[ERROR] CIFAR sanity check failed!")
            raise SystemExit(1)
        print("[SMOKE] Exporting reports...")
        export(args.output_root)
        print("[SMOKE] CIFAR smoke verification completed successfully.")
        return

    base = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    manifest = args.output_root / "results" / "cifar_selection.json"

    if "tune" in args.stages:
        print(f"[STAGE: tune] Launching {args.trials} trials x {args.proxy_epochs} epochs per arm...")
        selection = cifar_tune(base, args.output_root, trials=args.trials, epochs=args.proxy_epochs)
    elif "finals" in args.stages:
        if not manifest.exists():
            raise FileNotFoundError(
                f"Tuning manifest not found at {manifest}. Run '--stages tune' first."
            )
        selection = json.loads(manifest.read_text(encoding="utf-8"))

    if "finals" in args.stages:
        print(f"[STAGE: finals] Retraining winners for {args.epochs} epochs across seeds {args.seeds}...")
        cifar_final_runs(selection, args.output_root, epochs=args.epochs, seeds=args.seeds)

    if "report" in args.stages:
        print("[STAGE: report] Exporting comparison tables and gates...")
        export(args.output_root)


if __name__ == "__main__":
    main()
