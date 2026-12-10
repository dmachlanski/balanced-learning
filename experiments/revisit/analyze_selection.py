"""Model selection for balanced neural training: factual vs causal (DR risk, R-loss) vs oracle."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from plots import NSTYLE, ANAMES

CRITS = {'val_loss': 'factual loss', 'dr_risk': 'DR risk', 'r_loss': 'R-loss', 'oracle': 'oracle'}
METHODS = ['uniform', 'ipw-sample', 'ipw-weight', 'overlap-sample', 'overlap-weight']


def select(out, crit, keys):
    col = 'pehe' if crit == 'oracle' else crit
    return out.loc[out.groupby(keys)[col].idxmin()]


def per_method(out, extra):
    keys = ['arch', 'method', 'seed'] + extra
    rows = []
    for c in CRITS:
        s = select(out, c, keys).assign(criterion=c)
        rows.append(s)
    return pd.concat(rows)


def joint(out, extra, scope):
    """Pick (method, step) jointly per rep by a causal criterion. scope: 'arch' or 'all'."""
    keys = ['seed'] + extra + (['arch'] if scope == 'arch' else [])
    rows = []
    for c in ('dr_risk', 'r_loss', 'oracle'):
        rows.append(select(out, c, keys).assign(criterion=c))
    return pd.concat(rows)


def report(df, extra, name):
    out = df[df.split == 'out']
    pm = per_method(out, extra)
    idx = ['arch'] + extra + ['method']
    print(f'\n=== {name}: mean out-of-sample sqrt(PEHE) by selection criterion ===')
    t = pm.groupby(idx + ['criterion'])['pehe'].mean().unstack('criterion')[list(CRITS)].round(3)
    print(t.to_string())
    # paired ratio vs uniform, per criterion
    print(f'\n--- {name}: geo-mean ratio vs uniform (same criterion), win rate ---')
    p = pm.pivot_table(index=['arch', 'criterion', 'seed'] + extra, columns='method', values='pehe')
    r = np.log(p.div(p['uniform'], axis=0)).drop(columns='uniform')
    lv = ['arch', 'criterion'] + extra
    print(pd.concat({'ratio': np.exp(r.groupby(level=lv).mean()), 'win': (r < 0).groupby(level=lv).mean()}, axis=1).round(2).to_string())
    for scope in ('arch', 'all'):
        j = joint(out, extra, scope)
        lv2 = ['criterion'] + extra + (['arch'] if scope == 'arch' else [])
        print(f'\n--- {name}: joint (method, step) selection within {scope} ---')
        print(j.groupby(lv2)['pehe'].mean().unstack('criterion').round(3).to_string())
        print('share of chosen methods:')
        print(j.groupby(lv2)['method'].value_counts(normalize=True).unstack().fillna(0).round(2).to_string())
        if scope == 'all':
            print('share of chosen archs:')
            print(j.groupby(lv2)['arch'].value_counts(normalize=True).unstack().fillna(0).round(2).to_string())
    return pm


def plot(panels, fname):
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.6), sharey=False)
    xs = np.arange(len(CRITS))
    for ax, (title, pm) in zip(axes, panels):
        for k, m in enumerate(METHODS):
            st = NSTYLE[m]
            g = pm[pm.method == m].groupby('criterion')['pehe']
            mu, se = g.mean().reindex(list(CRITS)), g.sem().reindex(list(CRITS))
            off = (k - 2) * 0.09
            ax.errorbar(xs + off, mu.values, yerr=se.values, fmt=st['marker'], color=st['color'], ms=6,
                        mfc=st.get('mfc', st['color']), lw=1.5, label=st['label'])
        ax.set_xticks(xs)
        ax.set_xticklabels(list(CRITS.values()), rotation=20)
        ax.set_title(title, color='#191919', fontsize=10)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel('out-of-sample √PEHE')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, ncol=5, loc='lower center', fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(fname, dpi=150)


if __name__ == '__main__':
    syn = pd.read_csv('results/neural_sel_synthetic.csv')
    pm_s = report(syn, ['kappa'], 'synthetic')
    panels = [(f'{ANAMES[a]}, synthetic κ={k:g}', pm_s[(pm_s.arch == a) & (pm_s.kappa == k)])
              for a in ('tarnet', 'snet') for k in (2.0, 3.0)]
    if len(sys.argv) > 1 or True:
        try:
            ih = pd.read_csv('results/neural_sel_ihdp.csv')
            pm_i = report(ih, [], 'IHDP')
            panels += [(f'{ANAMES[a]}, IHDP', pm_i[pm_i.arch == a]) for a in ('tarnet', 'snet')]
        except FileNotFoundError:
            pass
    plot(panels, 'results/neural_selection.png')
