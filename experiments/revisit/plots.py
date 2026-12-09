import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

STYLE = {  # reference palette slots + neutral for the no-resampling baseline
    'none':    dict(color='#666666', marker='o', label='no resampling'),
    'count':   dict(color='#f47230', marker='s', label='count-balanced (original idea)'),
    'ipw':     dict(color='#257de0', marker='^', label='propensity resampling (IPW)'),
    'overlap': dict(color='#00b894', marker='D', label='propensity resampling (overlap)'),
}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#999999', 'axes.labelcolor': '#191919', 'xtick.color': '#666666',
                     'ytick.color': '#666666', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8})
PANELS = [('ridge', 'S'), ('ridge', 'T'), ('lgbm', 'S'), ('lgbm', 'T')]
NAMES = {'ridge': 'linear (ridge)', 'lgbm': 'LightGBM'}


def synthetic(df, metric, ylabel, fname, absval=False):
    if absval:
        df = df.assign(**{metric: df[metric].abs()})
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
    for ax, (b, m) in zip(axes, PANELS):
        sub = df[(df.base == b) & (df.meta == m)]
        for s, st in STYLE.items():
            g = sub[sub.sampler == s].groupby('kappa')[metric]
            mu, se = g.mean(), g.sem()
            ax.fill_between(mu.index, mu - se, mu + se, color=st['color'], alpha=0.12, lw=0)
            ax.plot(mu.index, mu.values, lw=2, ms=6, color=st['color'], marker=st['marker'], label=st['label'])
        ax.set_title(f'{m}-learner, {NAMES[b]}', color='#191919')
        ax.set_xlabel('confounding strength κ')
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=8.5, loc='upper left')
    fig.tight_layout()
    fig.savefig(fname, dpi=150)


def ihdp(df, fname):
    order = ['none', 'bootstrap', 'count', 'ipw', 'ipw-weight', 'overlap', 'overlap-weight']
    lab = {'none': 'no resampling', 'bootstrap': 'bootstrap bagging', 'count': 'count-balanced (original)',
           'ipw': 'IPW resampling', 'ipw-weight': 'IPW weighted fit', 'overlap': 'overlap resampling',
           'overlap-weight': 'overlap weighted fit'}
    col = {'count': STYLE['count']['color'], 'ipw': STYLE['ipw']['color'], 'overlap': STYLE['overlap']['color']}
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.4), sharey=True)
    for ax, (b, m) in zip(axes, PANELS):
        sub = df[(df.base == b) & (df.meta == m)]
        g = sub.groupby('sampler')['pehe_out']
        mu, se = g.mean().reindex(order), g.sem().reindex(order)
        y = np.arange(len(order))[::-1]
        for yi, s in zip(y, order):
            c = col.get(s, '#666666')
            ax.errorbar(mu[s], yi, xerr=1.96 * se[s], fmt='o', color=c, ms=7, lw=2, capsize=0)
        ax.axvline(mu['none'], color='#999999', lw=1, ls='--')
        ax.set_yticks(y)
        ax.set_yticklabels([lab[s] for s in order])
        ax.set_title(f'{m}-learner, {NAMES[b]}', color='#191919')
        ax.set_xlabel('out-of-sample √PEHE (lower is better)')
    fig.tight_layout()
    fig.savefig(fname, dpi=150)


if __name__ == '__main__':
    syn = pd.read_csv('results/synthetic.csv')
    synthetic(syn, 'pehe_out', 'out-of-sample √PEHE', 'results/synthetic_pehe.png')
    synthetic(syn, 'ate_err_out', '|ATE error|', 'results/synthetic_ate.png', absval=True)
    ihdp(pd.read_csv('results/ihdp.csv'), 'results/ihdp_pehe.png')
