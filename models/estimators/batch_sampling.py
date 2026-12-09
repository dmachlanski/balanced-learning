"""Treatment-aware minibatch sampling for models trained with SGD (e.g. neural CATE models).

The sampler only yields index arrays, so it works with any framework. Sampling unit i with
probability proportional to w_i gives the same *expected* gradient as weighting its loss by w_i
under uniform sampling, but the optimisation dynamics and implicit bias can differ.

schemes
-------
uniform : standard minibatches.
count   : half of each batch from each arm, uniform within arm (the original "balanced" idea).
ipw     : P(i) proportional to inverse propensity weights, normalised so each arm has mass 1/2.
overlap : P(i) proportional to overlap weights, (1 - e) for treated and e for controls.
"""
import numpy as np

SCHEMES = ('uniform', 'count', 'ipw', 'overlap')


def balancing_weights(t, e, kind):
    """Per-unit weights, normalised to mean 1. kind in {'uniform', 'count', 'ipw', 'overlap'}."""
    t = np.asarray(t).astype(int)
    if kind == 'uniform':
        w = np.ones(len(t), dtype=float)
    elif kind == 'count':
        w = np.where(t == 1, 1.0 / t.sum(), 1.0 / (1 - t).sum())
    elif kind == 'ipw':
        w = np.where(t == 1, 1.0 / e, 1.0 / (1.0 - e))
        for arm in (0, 1):
            w[t == arm] /= w[t == arm].sum()
    elif kind == 'overlap':
        w = np.where(t == 1, 1.0 - e, e).astype(float)
    else:
        raise ValueError(kind)
    return w / w.mean()


class TreatmentAwareBatchSampler:
    """Infinite iterator of minibatch index arrays (drawn with replacement)."""

    def __init__(self, t, scheme='overlap', propensity=None, batch_size=64, random_state=None):
        if scheme not in SCHEMES:
            raise ValueError(scheme)
        if scheme in ('ipw', 'overlap') and propensity is None:
            raise ValueError('propensity required for ' + scheme)
        self.t = np.asarray(t).astype(int)
        self.scheme = scheme
        self.batch_size = batch_size
        self.rng = np.random.default_rng(random_state)
        w = balancing_weights(self.t, propensity, scheme)
        self.p = w / w.sum()
        self.arms = (np.where(self.t == 0)[0], np.where(self.t == 1)[0])

    def __iter__(self):
        return self

    def __next__(self):
        if self.scheme == 'count':  # exact half/half split per batch
            h = self.batch_size // 2
            return np.concatenate([self.rng.choice(self.arms[0], h), self.rng.choice(self.arms[1], self.batch_size - h)])
        return self.rng.choice(len(self.t), size=self.batch_size, p=self.p)
