"""M7 retention, nested-size, MC averaging, and momentum ablations.

Use validation throughout; this is an explicit deviation from paper test curves.
Never infer paper reproduction from short smoke results.
"""
import argparse
from pathlib import Path
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.eval import evaluate
from dropout_lab.models import build_model
from dropout_lab.mnist_data import training_loaders
from dropout_lab.train import fit, atomic_json, set_all_seeds, fingerprint


def run(base, root, seeds=(1,2), epochs=70, probabilities=(.2,.4,.5,.6,.8,1.),
        sizes=(100,500,1000,5000,10000,50000), mc_samples=(1,5,10,20,50,100)):
    root = Path(root)
    rows = []

    def train(cfg, kind, value):
        cfg = dict(cfg, phase='supplementary', epochs=epochs, analysis=kind, analysis_value=value)
        result = fit(cfg, root)
        rows.append({'analysis':kind, 'value':value, 'seed':cfg['seed'],
                     'run_id':result['fingerprint'], 'test_accessed':False,
                     'train_error_pct':result['results']['train_eval']['error_pct'],
                     'validation_error_pct':result['results']['validation']['error_pct']})
        atomic_json(root/'results'/'mnist_supplementary.json', rows)
        return result

    for seed in seeds:
        cfg = dict(base, seed=seed)
        for p in probabilities:
            train(dict(cfg, dropout=True, dropout_p_hidden=p, dropout_p_input=.8), 'retention', p)
        for n in sizes:
            for enabled in (False, True):
                train(dict(cfg, train_size=n, dropout=enabled,
                           dropout_p_input=.8 if enabled else 1.,
                           dropout_p_hidden=.5 if enabled else 1.),
                      'size_dropout' if enabled else 'size_baseline', n)
        # Change ONLY momentum ramp, keeping all other recipe fields fixed.
        for ramp in (0, base.get('momentum_ramp_epochs',10)):
            train(dict(cfg, momentum_ramp_epochs=ramp), 'momentum_ramp', ramp)
        trained = train(cfg, 'mc_checkpoint', 0)
        checkpoint = torch.load(trained['checkpoint'], map_location='cpu', weights_only=False)
        model = build_model(checkpoint['config'])
        model.load_state_dict(checkpoint['model'])
        device = cfg.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        _, val, _ = training_loaders(dict(cfg, phase='supplementary'), root,
                                     torch.Generator().manual_seed(seed))
        # Reset RNG per k for repeatability; also restore outer RNG afterwards.
        for mode in ('arithmetic', 'geometric'):
            for k in (0, *mc_samples):
                set_all_seeds(seed+10000)
                metrics = evaluate(model, val, device, samples=k, averaging=mode)
                rows.append({'analysis':'mc_'+mode, 'value':k, 'seed':seed,
                             'run_id':trained['fingerprint'], 'test_accessed':False,
                             'validation_error_pct':metrics['error_pct']})
                atomic_json(root/'results'/'mnist_supplementary.json', rows)
    return rows


if __name__ == '__main__':
    import yaml
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=Path('configs/mnist_dropout_maxnorm.yaml'))
    p.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--epochs', type=int, default=70)
    p.add_argument('--seeds', type=int, nargs='+', default=[1,2])
    args = p.parse_args()
    run(yaml.safe_load(args.config.read_text(encoding='utf-8')), args.output_root,
        seeds=args.seeds, epochs=args.epochs)
