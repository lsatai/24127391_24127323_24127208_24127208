"""One-command MNIST pipeline. --smoke avoids tuning/finals and test access."""
import argparse
import json
from pathlib import Path
import sys
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.tune import tune, final_runs
from dropout_lab.train import atomic_json
from experiments.sanity import run as sanity
from experiments.theory_check import check
from experiments.supplementary import run as supplementary
from experiments.report import export


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'configs/mnist_baseline.yaml')
    p.add_argument('--stages',nargs='+',choices=['tune','finals','supplementary','report'],
                   default=['tune','finals','supplementary','report'])
    p.add_argument('--trials',type=int,default=8)
    p.add_argument('--proxy-epochs',type=int,default=20)
    p.add_argument('--epochs',type=int,default=70)
    p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3,4,5])
    p.add_argument('--headline',action='store_true',help='Also tune/run the optional 2x1024, 10-seed pair')
    p.add_argument('--smoke',action='store_true')
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error('Seeds must be unique')
    if args.smoke:
        theory = check()
        atomic_json(args.output_root/'results'/'theory_check.json',theory)
        if not theory['passed'] or not sanity(args.output_root)['passed']:
            raise SystemExit(1)
        export(args.output_root)
        return
    base = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    manifest = args.output_root/'results'/'mnist_selection.json'
    if 'tune' in args.stages:
        selection = tune(base,args.output_root,args.trials,args.proxy_epochs)
    elif 'finals' in args.stages or 'supplementary' in args.stages:
        selection = json.loads(manifest.read_text(encoding='utf-8'))
    if 'finals' in args.stages:
        final_runs(selection,args.output_root,args.epochs,args.seeds)
    if 'supplementary' in args.stages:
        supplementary(selection['winners']['dropout_maxnorm']['config'],args.output_root,
                      epochs=args.epochs)
    if args.headline:
        # Separate tuning: a different architecture must not reuse Table 9's winner.
        headline_root = args.output_root/'headline'
        # Independent output/data directory prevents overwriting the Table 9 selection.
        headline = tune(dict(base,architecture=[784,1024,1024,10]),headline_root,
                        args.trials,args.proxy_epochs,arms=('none','dropout_maxnorm'))
        final_runs(headline,headline_root,args.epochs,range(1,11),group='table10')
        export(headline_root)
    if 'report' in args.stages:
        export(args.output_root)


if __name__ == '__main__':
    main()
