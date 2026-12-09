"""IHDP-100 benchmark (Shalit et al. 2017 splits)."""
import argparse
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import evaluate_all, configs


def load(path, split, i):
    d = np.load(f'{path}/ihdp_npci_1-100.{split}.npz')
    X = d['x'][:, :, i].copy()
    X[:, 13] -= 1
    return X, d['t'][:, i].astype(int), d['yf'][:, i], d['mu1'][:, i] - d['mu0'][:, i]


def one_rep(path, i):
    X, t, y, tau = load(path, 'train', i)
    Xte, _, _, tau_te = load(path, 'test', i)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    X, Xte = (X - mu) / sd, (Xte - mu) / sd
    return evaluate_all(X, t, y, tau, Xte, tau_te, configs(), seed=i)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data_path', required=True)
    p.add_argument('--reps', type=int, default=100)
    p.add_argument('-o', default='results/ihdp.csv')
    a = p.parse_args()
    res = Parallel(n_jobs=-1, verbose=5)(delayed(one_rep)(a.data_path, i) for i in range(a.reps))
    df = pd.DataFrame([x for rr in res for x in rr])
    df.to_csv(a.o, index=False)
    print(df.groupby(['base', 'meta', 'sampler'])[['pehe_in', 'pehe_out', 'ate_err_in']].agg(['mean', 'sem']).round(3).to_string())
