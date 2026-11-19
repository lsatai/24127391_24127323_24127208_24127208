"""M3: real-MNIST batch overfit, exact p=1 check, accuracy and epoch timing."""
import argparse
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.models import build_model
from dropout_lab.mnist_data import training_loaders
from dropout_lab.train import fit, atomic_json, set_all_seeds


def run(root, epochs=5):
    cfg = dict(dataset='mnist', model='mlp', architecture=[784,256,128,10],
               activation='relu', phase='sanity', arm='none', dropout=False,
               seed=1, epochs=epochs, batch_size=128, learning_rate=.1,
               lr_schedule='constant', momentum=.9, momentum_start=.9,
               momentum_ramp_epochs=0, init_std=.05, num_threads=4)
    torch.set_num_threads(4)
    loader, _, audit = training_loaders(cfg, root, torch.Generator().manual_seed(1))
    x, y = next(iter(loader))
    set_all_seeds(11)
    a = build_model(cfg)
    set_all_seeds(11)
    b = build_model(dict(cfg, dropout=True, dropout_p_input=1., dropout_p_hidden=1.))
    oa, ob = [torch.optim.SGD(m.parameters(), lr=.1) for m in (a,b)]
    for _ in range(5):
        for model, opt in ((a,oa),(b,ob)):
            opt.zero_grad()
            F.cross_entropy(model(x),y).backward()
            opt.step()
    equal = all(torch.equal(u,v) for u,v in zip(a.parameters(), b.parameters()))
    for _ in range(300):
        oa.zero_grad()
        loss = F.cross_entropy(a(x),y)
        loss.backward()
        oa.step()
    overfit_loss = F.cross_entropy(a(x),y).item()
    baseline = fit(cfg, root)
    result = {'p1_exact': equal, 'single_batch_loss': overfit_loss,
              'validation_accuracy': baseline['results']['validation']['accuracy'],
              'mean_train_epoch_seconds': baseline['results']['train_seconds']/epochs,
              'parameter_count': baseline['parameter_count'], 'split': audit,
              'test_accessed': False, 'baseline_run': baseline['fingerprint'],
              'architecture_deviation': 'Small M3 sanity model only: 784-256-128-10',
              'passed': equal and overfit_loss < .02 and baseline['results']['validation']['accuracy'] >= .97}
    atomic_json(Path(root)/'results'/'mnist_sanity.json', result)
    print(result)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--epochs', type=int, default=5)
    args = p.parse_args()
    if not run(args.output_root, args.epochs)['passed']:
        raise SystemExit(1)
