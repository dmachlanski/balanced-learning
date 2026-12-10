"""Neural CATE models (TARNet, S-net) trained with treatment-aware minibatch sampling vs loss weighting.

Each method gets the same SGD budget; 30% of the training data is held out and every method is
early-stopped on its own (weighted) factual validation loss. PEHE is logged every eval_every steps.
Causal selection criteria (DR pseudo-outcome risk, R-loss) with cross-fitted nuisances are logged too.
"""
import os
import sys
import argparse
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from models.estimators.batch_sampling import TreatmentAwareBatchSampler, balancing_weights  # noqa
from models.estimators.balanced_sampling import default_propensity_model  # noqa

warnings.filterwarnings('ignore')

# method -> (batch sampling scheme, loss weighting scheme)
METHODS = {
    'uniform':        ('uniform', 'uniform'),
    'ipw-sample':     ('ipw', 'uniform'),
    'overlap-sample': ('overlap', 'uniform'),
    'ipw-weight':     ('uniform', 'ipw'),
    'overlap-weight': ('uniform', 'overlap'),
}


def mlp(d_in, width, depth, d_out=None):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ELU()]
        d = width
    if d_out is not None:
        layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class TARNet(nn.Module):
    def __init__(self, d, width=64):
        super().__init__()
        self.phi = mlp(d, width, 2)
        self.h0, self.h1 = mlp(width, width, 2, 1), mlp(width, width, 2, 1)

    def forward(self, x, t):
        r = self.phi(x)
        return torch.where(t[:, None] == 1, self.h1(r), self.h0(r)).squeeze(1)

    def mu(self, x):
        r = self.phi(x)
        return self.h0(r).squeeze(1), self.h1(r).squeeze(1)


class SNet(nn.Module):
    def __init__(self, d, width=64):
        super().__init__()
        self.f = mlp(d + 1, width, 4, 1)

    def forward(self, x, t):
        return self.f(torch.cat([x, t[:, None]], 1)).squeeze(1)

    def mu(self, x):
        z, o = torch.zeros(len(x)), torch.ones(len(x))
        return self.forward(x, z), self.forward(x, o)


def train_eval(arch, method, X, t, y, e, val, evalsets, steps, checkpoints, seed, bs=64, lr=1e-3, wd=1e-4):
    torch.manual_seed(seed)
    ys_mu, ys_sd = y.mean(), y.std()
    Xt = torch.tensor(X, dtype=torch.float32)
    tt = torch.tensor(t, dtype=torch.float32)
    yt = torch.tensor((y - ys_mu) / ys_sd, dtype=torch.float32)
    samp, wkind = METHODS[method]
    sampler = TreatmentAwareBatchSampler(t, samp, propensity=e, batch_size=bs, random_state=seed)
    w = torch.tensor(balancing_weights(t, e, wkind), dtype=torch.float32)
    # validation loss uses the same objective the method optimises (sampling weights or loss weights)
    Xv, tv, yv, ev, mu0v, mu1v = val
    # causal selection targets on the validation split (cross-fitted nuisances, original y units)
    phi_v = mu1v - mu0v + tv * (yv - mu1v) / ev - (1 - tv) * (yv - mu0v) / (1 - ev)  # DR pseudo-outcome
    ry_v, rt_v = yv - (ev * mu1v + (1 - ev) * mu0v), tv - ev                            # R-loss residuals
    vkind = wkind if wkind != 'uniform' else samp
    wv = torch.tensor(balancing_weights(tv, ev, vkind), dtype=torch.float32)
    Xv, tv_t = torch.tensor(Xv, dtype=torch.float32), torch.tensor(tv, dtype=torch.float32)
    yv_t = torch.tensor((yv - ys_mu) / ys_sd, dtype=torch.float32)
    net = {'tarnet': TARNet, 'snet': SNet}[arch](X.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    out = []
    for step in range(1, steps + 1):
        idx = torch.as_tensor(next(sampler))
        loss = (w[idx] * (net(Xt[idx], tt[idx]) - yt[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in checkpoints:
            with torch.no_grad():
                vloss = (wv * (net(Xv, tv_t) - yv_t) ** 2).mean().item()
                m0v, m1v = net.mu(Xv)
                tau_v = (m1v - m0v).numpy() * ys_sd
                dr_risk = np.mean((tau_v - phi_v) ** 2)
                r_loss = np.mean((ry_v - rt_v * tau_v) ** 2)
                for name, (Xe, tau) in evalsets.items():
                    m0, m1 = net.mu(torch.tensor(Xe, dtype=torch.float32))
                    pred = (m1 - m0).numpy() * ys_sd
                    out.append(dict(arch=arch, method=method, step=step, split=name, val_loss=vloss,
                                    dr_risk=dr_risk, r_loss=r_loss,
                                    pehe=np.sqrt(np.mean((pred - tau) ** 2)), ate_err=pred.mean() - tau.mean()))
    return out


def crossfit_outcomes(X, t, y, seed, k=5):
    """Out-of-fold LightGBM T-learner predictions of mu0, mu1 (nuisances for causal model selection)."""
    from sklearn.model_selection import StratifiedKFold
    from lightgbm import LGBMRegressor
    mu = np.zeros((len(t), 2))
    for fit_idx, pred_idx in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, t):
        for arm in (0, 1):
            j = fit_idx[t[fit_idx] == arm]
            m = LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=10,
                              n_jobs=1, verbose=-1).fit(X[j], y[j])
            mu[pred_idx, arm] = m.predict(X[pred_idx])
    return mu[:, 0], mu[:, 1]


def run_rep(X, t, y, tau, Xte, tau_te, steps, checkpoints, seed, archs, val_frac=0.3):
    from sklearn.model_selection import train_test_split
    torch.set_num_threads(1)
    tr, va = train_test_split(np.arange(len(t)), test_size=val_frac, stratify=t, random_state=seed)
    pm = default_propensity_model().fit(X[tr], t[tr])
    e = np.clip(pm.predict_proba(X)[:, 1], 0.01, 0.99)
    mu0, mu1 = crossfit_outcomes(X, t, y, seed)
    val = (X[va], t[va], y[va], e[va], mu0[va], mu1[va])
    ev = {'in': (X, tau), 'out': (Xte, tau_te)}
    res = []
    for arch in archs:
        for m in METHODS:
            res += train_eval(arch, m, X[tr], t[tr], y[tr], e[tr], val, ev, steps, checkpoints, seed)
    for r in res:
        r['seed'] = seed
    return res


def synthetic_job(kappa, rep, steps, checkpoints, archs):
    from run_synthetic import simulate, tau
    rng = np.random.default_rng(1000 * rep + int(10 * kappa))
    X, t, y, _ = simulate(2000, kappa, rng)
    Xte, _, _, _ = simulate(5000, kappa, rng)
    res = run_rep(X, t, y, tau(X), Xte, tau(Xte), steps, checkpoints, rep, archs)
    for r in res:
        r['kappa'] = kappa
    return res


def ihdp_job(path, i, steps, checkpoints, archs):
    from run_ihdp import load
    X, t, y, tau = load(path, 'train', i)
    Xte, _, _, tau_te = load(path, 'test', i)
    mu, sd = X.mean(0), X.std(0) + 1e-8
    return run_rep((X - mu) / sd, t, y, tau, (Xte - mu) / sd, tau_te, steps, checkpoints, i, archs)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['synthetic', 'ihdp'], required=True)
    p.add_argument('--data_path')
    p.add_argument('--reps', type=int, default=10)
    p.add_argument('--kappas', type=float, nargs='+', default=[0.0, 1.0, 2.0, 3.0])
    p.add_argument('--steps', type=int, default=4000)
    p.add_argument('--eval_every', type=int, default=100)
    p.add_argument('--archs', nargs='+', default=['tarnet', 'snet'])
    p.add_argument('-o', required=True)
    a = p.parse_args()
    cps = set(range(a.eval_every, a.steps + 1, a.eval_every))
    if a.dataset == 'synthetic':
        jobs = [delayed(synthetic_job)(k, r, a.steps, cps, a.archs) for k in a.kappas for r in range(a.reps)]
    else:
        jobs = [delayed(ihdp_job)(a.data_path, i, a.steps, cps, a.archs) for i in range(a.reps)]
    res = Parallel(n_jobs=-1, verbose=5)(jobs)
    df = pd.DataFrame([x for rr in res for x in rr])
    df.to_csv(a.o, index=False)
    out = df[df.split == 'out']
    g = ['arch', 'method', 'seed'] + (['kappa'] if 'kappa' in out else [])
    keys = ['arch', 'method'] + (['kappa'] if a.dataset == 'synthetic' else [])
    for crit in ('val_loss', 'dr_risk', 'r_loss'):
        best = out.loc[out.groupby(g)[crit].idxmin()]
        print(f'Out-of-sample sqrt(PEHE), checkpoint selected by {crit}')
        print(best.groupby(keys)['pehe'].mean().unstack(keys[-1] if a.dataset == 'synthetic' else 'arch').round(3).to_string())
