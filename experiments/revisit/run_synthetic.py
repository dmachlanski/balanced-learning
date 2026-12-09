"""Synthetic study: vary confounding strength kappa, known ground truth."""
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import evaluate_all, configs

D = 10


def mu0(X):
    return 2 * X[:, 0] + X[:, 0] ** 2 + np.sin(2 * X[:, 1]) + X[:, 1] ** 2 + 0.5 * X[:, 2]


def tau(X):
    return 1 + X[:, 0] + 0.5 * np.maximum(X[:, 1], 0)


def propensity(X, kappa):
    # offset gives ~25-30% treated -> arms are imbalanced in counts too
    return 1 / (1 + np.exp(-(kappa * (X[:, 0] + X[:, 1]) / np.sqrt(2) - 1.0)))


def simulate(n, kappa, rng):
    X = rng.normal(size=(n, D))
    e = propensity(X, kappa)
    t = (rng.random(n) < e).astype(int)
    y = mu0(X) + t * tau(X) + rng.normal(size=n)
    return X, t, y, e


def one_rep(kappa, rep, n_train, n_test):
    rng = np.random.default_rng(1000 * rep + int(10 * kappa))
    X, t, y, _ = simulate(n_train, kappa, rng)
    Xte, _, _, _ = simulate(n_test, kappa, rng)
    res = evaluate_all(X, t, y, tau(X), Xte, tau(Xte), configs(), seed=rep)
    for r in res:
        r['kappa'] = kappa
    return res


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--reps', type=int, default=20)
    p.add_argument('--n_train', type=int, default=2000)
    p.add_argument('--n_test', type=int, default=5000)
    p.add_argument('--kappas', type=float, nargs='+', default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    p.add_argument('-o', default='results/synthetic.csv')
    a = p.parse_args()
    jobs = [(k, r) for k in a.kappas for r in range(a.reps)]
    res = Parallel(n_jobs=-1, verbose=5)(delayed(one_rep)(k, r, a.n_train, a.n_test) for k, r in jobs)
    df = pd.DataFrame([x for rr in res for x in rr])
    df.to_csv(a.o, index=False)
    print(df.groupby(['base', 'meta', 'sampler', 'kappa'])[['pehe_out', 'ate_err_out']].mean().unstack('kappa').round(3).to_string())
