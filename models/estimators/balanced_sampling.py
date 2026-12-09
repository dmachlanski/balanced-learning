"""Resampling-based balancing for CATE estimation.

A CATE meta-learner (S- or T-learner) is fitted repeatedly on resampled versions
of the observational data and the per-run CATE predictions are averaged
(i.e. bagging with a non-uniform sampling scheme).

Sampling schemes
----------------
none        : single fit on the full data (reference).
bootstrap   : uniform bootstrap; isolates the plain bagging effect.
count       : the original OLearner idea. Draw the same number of treated and
              control units, uniformly *within* each arm. This equalises P(T)
              but leaves p(x | t) untouched, so covariate imbalance (the source
              of confounding bias) is unchanged.
ipw         : draw n units with replacement with probability proportional to
              inverse propensity weights (normalised per arm). Each resample is
              a pseudo-RCT on the original population: X independent of T.
overlap     : rejection sampling. Keep a treated unit w.p. (1 - e(x)) and a
              control unit w.p. e(x) (rescaled so max acceptance is 1). The
              accepted sample has p(x | t=1) = p(x | t=0) with density
              proportional to p(x) e(x) (1 - e(x)); acceptance probabilities are
              bounded, so there are no extreme weights. This is "costing"
              (Zadrozny et al., 2003) applied to overlap weights.
ipw-weight /
overlap-weight : no sampling, a single weighted fit (sample_weight). Same
              target as ipw / overlap in expectation; used as a baseline.
"""
import numpy as np
from sklearn import clone
from sklearn.linear_model import LogisticRegressionCV

SAMPLERS = ('none', 'bootstrap', 'count', 'ipw', 'overlap', 'ipw-weight', 'overlap-weight')


class SLearner:
    def __init__(self, model):
        self.model = model

    def fit(self, X, t, y, sample_weight=None):
        self.m_ = clone(self.model)
        kw = {} if sample_weight is None else {'sample_weight': sample_weight}
        self.m_.fit(np.column_stack([X, t]), y, **kw)
        return self

    def effect(self, X):
        n = X.shape[0]
        return self.m_.predict(np.column_stack([X, np.ones(n)])) - self.m_.predict(np.column_stack([X, np.zeros(n)]))


class TLearner:
    def __init__(self, model):
        self.model = model

    def fit(self, X, t, y, sample_weight=None):
        self.m0_, self.m1_ = clone(self.model), clone(self.model)
        for m, arm in ((self.m0_, 0), (self.m1_, 1)):
            idx = t == arm
            kw = {} if sample_weight is None else {'sample_weight': sample_weight[idx]}
            m.fit(X[idx], y[idx], **kw)
        return self

    def effect(self, X):
        return self.m1_.predict(X) - self.m0_.predict(X)


def default_propensity_model():
    return LogisticRegressionCV(Cs=10, cv=5, scoring='neg_log_loss', max_iter=5000)


class BalancedResamplingLearner:
    """Bagged CATE learner with treatment-aware resampling.

    Parameters
    ----------
    cate_learner : SLearner / TLearner instance (anything with fit(X, t, y, sample_weight) and effect(X)).
    sampler : one of SAMPLERS.
    n_runs : number of resamples (ignored for 'none' and '*-weight').
    propensity : None (estimate with propensity_model), or an array of known propensities for the training data.
    clip : propensity clipping for numerical stability.
    """

    def __init__(self, cate_learner, sampler='overlap', n_runs=50, propensity=None,
                 propensity_model=None, clip=0.01, t_frac=1.0, random_state=None):
        if sampler not in SAMPLERS:
            raise ValueError(f'Unknown sampler {sampler}')
        self.cate_learner = cate_learner
        self.sampler = sampler
        self.n_runs = n_runs
        self.propensity = propensity
        self.propensity_model = propensity_model
        self.clip = clip
        self.t_frac = t_frac
        self.random_state = random_state

    # -- propensity ----------------------------------------------------------
    def _propensity(self, X, t):
        if self.propensity is not None:
            e = np.asarray(self.propensity, dtype=float)
        else:
            pm = self.propensity_model if self.propensity_model is not None else default_propensity_model()
            self.propensity_model_ = clone(pm).fit(X, t)
            e = self.propensity_model_.predict_proba(X)[:, 1]
        return np.clip(e, self.clip, 1 - self.clip)

    @staticmethod
    def ipw_weights(t, e):
        w = np.where(t == 1, 1.0 / e, 1.0 / (1.0 - e))
        # Normalise per arm so both arms carry equal total mass.
        for arm in (0, 1):
            w[t == arm] /= w[t == arm].sum()
        return w / w.sum()

    @staticmethod
    def overlap_weights(t, e):
        return np.where(t == 1, 1.0 - e, e)

    # -- sampling ------------------------------------------------------------
    def _draw(self, rng, t, e):
        n = len(t)
        if self.sampler == 'bootstrap':
            return rng.integers(0, n, size=n)
        if self.sampler == 'count':
            c_idx, t_idx = np.where(t == 0)[0], np.where(t == 1)[0]
            m = int(min(len(c_idx), len(t_idx)) * self.t_frac)
            return np.concatenate([rng.choice(c_idx, m, replace=False), rng.choice(t_idx, m, replace=False)])
        if self.sampler == 'ipw':
            return rng.choice(n, size=n, replace=True, p=self.ipw_weights(t, e))
        if self.sampler == 'overlap':
            a = self.overlap_weights(t, e)
            a = a / a.max()
            while True:
                idx = np.where(rng.random(n) < a)[0]
                if (t[idx] == 0).sum() >= 2 and (t[idx] == 1).sum() >= 2:
                    return idx
        raise ValueError(self.sampler)

    def fit(self, X, t, y):
        t = np.asarray(t).astype(int).ravel()
        y = np.asarray(y, dtype=float).ravel()
        rng = np.random.default_rng(self.random_state)
        needs_e = self.sampler in ('ipw', 'overlap', 'ipw-weight', 'overlap-weight')
        e = self._propensity(X, t) if needs_e else None
        self.learners_ = []
        self.sample_sizes_ = []

        if self.sampler in ('none', 'ipw-weight', 'overlap-weight'):
            sw = None
            if self.sampler == 'ipw-weight':
                sw = self.ipw_weights(t, e) * len(t)
            elif self.sampler == 'overlap-weight':
                sw = self.overlap_weights(t, e)
                sw = sw / sw.mean()
            self.learners_.append(clone_learner(self.cate_learner).fit(X, t, y, sample_weight=sw))
            self.sample_sizes_.append(len(t))
            return self

        for _ in range(self.n_runs):
            idx = self._draw(rng, t, e)
            self.learners_.append(clone_learner(self.cate_learner).fit(X[idx], t[idx], y[idx]))
            self.sample_sizes_.append(len(np.unique(idx)))
        return self

    def effect(self, X):
        return np.mean([lrn.effect(X) for lrn in self.learners_], axis=0)


def clone_learner(learner):
    return type(learner)(clone(learner.model))
