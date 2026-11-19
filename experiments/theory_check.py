"""Numerical Section 9.1 check: expected objective AND minimizer."""
from pathlib import Path
import argparse
import sys
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dropout_lab.train import atomic_json


def check(samples=20000, seed=7):
    if samples < 2:
        raise ValueError("At least two Monte-Carlo samples required")
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(32, 6, generator=g, dtype=torch.float64)
    x *= torch.arange(1, 7, dtype=x.dtype)
    y = torch.randn(32, generator=g, dtype=x.dtype)
    w = torch.randn(6, generator=g, dtype=x.dtype)
    p = 0.6
    gram = x.T @ x
    penalty = torch.diag(torch.diag(gram))
    normal = p*p*gram + p*(1-p)*penalty
    closed_w = torch.linalg.solve(normal, p*x.T@y)
    expected = ((y-p*x@w)**2).sum() + p*(1-p)*(torch.diag(gram)*w*w).sum()
    losses, sample_gram, sample_xy = [], torch.zeros_like(gram), torch.zeros(6, dtype=x.dtype)
    for start in range(0, samples, 500):
        n = min(500, samples-start)
        masked = x * (torch.rand(n, *x.shape, generator=g, dtype=x.dtype) < p)
        losses.append(((y-masked@w)**2).sum(1))
        sample_gram += torch.einsum('sni,snj->ij', masked, masked)
        sample_xy += torch.einsum('sni,n->i', masked, y)
    losses = torch.cat(losses)
    se = (losses.std()/samples**0.5).item()
    mc_w = torch.linalg.solve(sample_gram, sample_xy)
    relative = ((mc_w-closed_w).norm()/closed_w.norm()).item()
    return {"seed": seed, "samples": samples, "keep_p": p,
            "expected_objective": expected.item(), "mc_objective": losses.mean().item(),
            "mc_standard_error": se, "objective_z_score": abs(losses.mean().item()-expected.item())/se,
            "minimizer_relative_l2_error": relative,
            "passed": abs(losses.mean().item()-expected.item()) < 5*se and relative < .05}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=Path('results/theory_check.json'))
    p.add_argument('--samples', type=int, default=20000)
    args = p.parse_args()
    result = check(args.samples)
    atomic_json(args.output, result)
    print(result)
    if not result['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
