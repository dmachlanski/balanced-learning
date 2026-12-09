"""Mechanism check: covariate imbalance (|SMD|) between arms after each resampling scheme."""
import sys
import numpy as np
from common import BalancedResamplingLearner, SLearner, base_model
from run_synthetic import simulate
from run_ihdp import load


def smd(X, t):
    a, b = X[t == 1], X[t == 0]
    return np.abs(a.mean(0) - b.mean(0)) / np.sqrt((a.var(0) + b.var(0)) / 2 + 1e-12)


def report(name, X, t, runs=200):
    print(f'\n{name}: n={len(t)}, treated={t.mean():.2f}')
    print(f'  {"sampler":10s} {"mean|SMD|":>10s} {"max|SMD|":>9s} {"P(T)":>6s} {"uniq n":>7s}')
    s = smd(X, t)
    print(f'  {"none":10s} {s.mean():10.3f} {s.max():9.3f} {t.mean():6.2f} {len(t):7d}')
    for sampler in ('count', 'ipw', 'overlap'):
        est = BalancedResamplingLearner(SLearner(base_model('ridge')), sampler=sampler, random_state=0)
        e = est._propensity(X, t) if sampler != 'count' else None
        rng = np.random.default_rng(0)
        S, P, U = [], [], []
        for _ in range(runs):
            idx = est._draw(rng, t, e)
            S.append(smd(X[idx], t[idx])); P.append(t[idx].mean()); U.append(len(np.unique(idx)))
        S = np.mean(S, 0)
        print(f'  {sampler:10s} {S.mean():10.3f} {S.max():9.3f} {np.mean(P):6.2f} {np.mean(U):7.0f}')


if __name__ == '__main__':
    X, t, _, _ = simulate(2000, 2.0, np.random.default_rng(0))
    report('Synthetic kappa=2', X, t)
    X, t, _, _ = load(sys.argv[1], 'train', 0)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    report('IHDP rep 1', X, t)
