import os
import sys
import warnings
import numpy as np
from sklearn.linear_model import RidgeCV
from lightgbm import LGBMRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
from models.estimators.balanced_sampling import BalancedResamplingLearner, SLearner, TLearner, SAMPLERS  # noqa

warnings.filterwarnings('ignore')


def base_model(name):
    if name == 'ridge':
        return RidgeCV(alphas=np.logspace(-3, 3, 13))
    if name == 'lgbm':
        return LGBMRegressor(n_estimators=100, learning_rate=0.1, num_leaves=15, min_child_samples=10,
                             subsample=1.0, n_jobs=1, verbose=-1)
    raise ValueError(name)


def meta(name, base):
    return {'S': SLearner, 'T': TLearner}[name](base_model(base))


def evaluate_all(X_tr, t_tr, y_tr, tau_tr, X_te, tau_te, configs, seed, propensity=None):
    """Fit every (meta, base, sampler) config; return list of result dicts."""
    out = []
    for (m, b, s, n_runs) in configs:
        est = BalancedResamplingLearner(meta(m, b), sampler=s, n_runs=n_runs, propensity=propensity,
                                        random_state=seed)
        est.fit(X_tr, t_tr, y_tr)
        p_tr, p_te = est.effect(X_tr), est.effect(X_te)
        out.append(dict(meta=m, base=b, sampler=s, seed=seed,
                        pehe_in=np.sqrt(np.mean((p_tr - tau_tr) ** 2)),
                        pehe_out=np.sqrt(np.mean((p_te - tau_te) ** 2)),
                        ate_err_in=np.mean(p_tr) - np.mean(tau_tr),
                        ate_err_out=np.mean(p_te) - np.mean(tau_te),
                        avg_n=np.mean(est.sample_sizes_)))
    return out


def configs(bases=('ridge', 'lgbm'), metas=('S', 'T'), samplers=SAMPLERS, runs=None):
    runs = runs or {'ridge': 50, 'lgbm': 30}
    return [(m, b, s, runs[b]) for b in bases for m in metas for s in samplers]
