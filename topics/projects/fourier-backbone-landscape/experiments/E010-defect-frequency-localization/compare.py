"""Paired low-mid minus low contrasts, with both datasets from each run kept separate."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot import COLORS, INK, MUTED, NAMES, MODELS

if __name__ == '__main__':
    all_data = pd.concat([pd.read_csv(f'results/{d}contrasts.csv') for d in ('', 'extra/')])
    data = all_data[(all_data['product'] == 'ALL') & (all_data.band == '5-9')]
    ds = ['VisA', 'MVTec', 'KSDD2', 'GoodsAD', 'MVTec-LOCO', 'Real-IAD']
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2))
    fig.subplots_adjust(left=.16, right=.975, bottom=.14, top=.745, wspace=.13)
    fig.text(.035, .91, 'Does the low-mid band improve localization over the low band?',
             weight='bold', size=16)
    fig.text(.035, .842, 'Paired difference    /    k = 5–9 minus k = 1–4    /    95% bootstrap intervals',
             color=MUTED, size=10)
    for j, key in enumerate(('auc', 'ap')):
        ax = axes[j]
        ax.set_title(['Change in Token-AUROC', 'Change in AP'][j], size=11, weight='bold', color=INK)
        ax.axvline(0, color=INK, lw=1.1)
        ax.axhline(1.5, color='#bfcbd5', ls='--', lw=.9)
        ax.grid(axis='x', color='#e4eaef')
        ax.set(ylim=(5.5, -.55), xlim=(-.38, .16 if not j else .07))
        ax.set_yticks(np.arange(6), ['VisA', 'MVTec AD', 'KSDD2', 'GoodsAD', 'MVTec LOCO', 'Real-IAD']
                      if not j else [])
        for m, model in enumerate(MODELS):
            a = data[data.model == model].set_index('dataset').loc[ds]
            assert len(a) == 6 and a.reference.eq('1-4').all()
            ax.errorbar(a[key], np.arange(6) + (2*m-1)*.135,
                        xerr=[a[key]-a[key+'_lo'], a[key+'_hi']-a[key]],
                        fmt=('o', 'D')[m], color=COLORS[m], markersize=5, capsize=3,
                        lw=1.8, label=NAMES[m])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right',
               bbox_to_anchor=(.985, .906), ncol=2, frameon=False, fontsize=10)
    fig.text(.035, .033, 'Negative values favor the low band. The dashed divider separates the original datasets from the extension.',
             color=MUTED, size=10)
    fig.savefig('figures/paired.png', dpi=145)
