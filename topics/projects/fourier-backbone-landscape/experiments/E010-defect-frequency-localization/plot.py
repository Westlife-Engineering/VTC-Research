"""Draw the summary from compact tables, and the fixed-seed atlas from local evidence."""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata

from score import BANDS, MODELS, load

INK = '#172d42'
MUTED = '#50687b'
COLORS = ['#007a77', '#c85326']
NAMES = ['DINOv2', 'CLIP']
LABELS = ['Low', 'Low-mid', 'Mid', 'Mid-high', 'High']
OUT = Path('figures')
plt.rcParams.update({'text.color': INK, 'axes.labelcolor': INK, 'xtick.color': MUTED,
                     'ytick.color': INK, 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False,
                     'axes.spines.bottom': False, 'xtick.major.size': 0, 'ytick.major.size': 0})


def intervals(datasets, suffix):
    table = pd.read_csv('results/summary.csv')
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.1))
    fig.subplots_adjust(left=.20, right=.975, bottom=.10, top=.81, hspace=.44, wspace=.18)
    fig.text(.035, .936, 'Defect localization by spatial frequency', size=19, weight='bold')
    fig.text(.035, .89, 'Image-level estimates with 95% bootstrap intervals', color=MUTED, size=11)
    for row, ds in enumerate(datasets):
        data = table[table.dataset == ds]
        label = 'MVTec AD' if ds == 'MVTec' else ds
        fig.text(.035, .825-row*.418, label, weight='bold', size=13)
        fig.text(.035, .797-row*.418, f'{data.images.iloc[0]:,} images', color=MUTED)
        for j, (key, name, limits, base) in enumerate([
            ('auc', 'Mean Token-AUROC', (.392, .81), .5),
            ('ap', 'Mean AP', (0, .26), data.positive.iloc[0]),
            ('ratio', 'Median RMS ratio', (.72, 1.64), 1)]):
            ax = axes[row, j]
            ax.set_title(name, size=11, weight='bold')
            if suffix:
                limits = [(.30, .92), (0, .48), (.60, 2.15)][j]
            assert data[key+'_lo'].min() >= limits[0] and data[key+'_hi'].max() <= limits[1]
            ax.set(xlim=limits, ylim=(4.55, -.55))
            if suffix:
                ax.set_xticks([[.3, .4, .5, .6, .7, .8, .9], [0, .1, .2, .3, .4],
                               [.75, 1., 1.25, 1.5, 1.75, 2.]][j])
            ax.set_yticks(range(5), [f'{t}   {k.replace("-", "–")}' for t, k in zip(LABELS, BANDS)]
                          if j == 0 else [])
            ax.grid(axis='x', color='#e4eaef')
            ax.axvline(base, ls='--', color='#7f91a3', lw=1.4)
            for m, model in enumerate(MODELS):
                a = data[data.model == model].set_index('band').loc[list(BANDS)]
                ax.errorbar(a[key], np.arange(5) + (2*m-1)*.135,
                            xerr=[a[key]-a[key+'_lo'], a[key+'_hi']-a[key]],
                            fmt=('o', 'D')[m], color=COLORS[m], markersize=5, capsize=3,
                            lw=1.8, label=NAMES[m])
    if not suffix:
        for ax in axes[:, 0]:
            ax.set_xticks([.4, .5, .6, .7, .8])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper right',
               bbox_to_anchor=(.98, .955), ncol=2, frameon=False, fontsize=11)
    fig.text(.035, .027, 'Dashed lines mark AUROC 0.5, mean positive fraction for AP, and equal RMS (1).'
             '    k = max(u, v), excluding DC.', size=10, color=MUTED)
    fig.savefig(OUT / f'intervals{suffix}.png', dpi=175)
    plt.close(fig)


def products(datasets, suffix):
    data = pd.read_csv('results/products.csv')
    sizes = [data[data.dataset == ds]['product'].nunique() for ds in datasets]
    total = sum(sizes)
    fig, axes = plt.subplots(1, 2, figsize=(11, max(7, total*.4)))
    fig.subplots_adjust(left=.20, right=.97, wspace=.07, top=.86, bottom=.11)
    cmap = LinearSegmentedColormap.from_list('association', ['#aa412b', '#fff8ef', '#137977', '#054347'])
    vmin = min(.35, np.floor(data.auc.min()*10)/10) if suffix else .35
    vmax = max(.95, np.ceil(data.auc.max()*10)/10) if suffix else .95
    norm = TwoSlopeNorm(vmin=vmin, vcenter=.50, vmax=vmax)
    fig.text(.035, .95, 'Product-level Token-AUROC', size=19, weight='bold')
    fig.text(.035, .913, 'Each cell is an equal-image mean. Orange indicates a mean below 0.50.',
             size=11, color=MUTED)
    for j, model in enumerate(MODELS):
        ax = axes[j]
        part = data[data.model == model]
        a = part.pivot(index=['dataset', 'product'], columns='band', values='auc')
        a = a.loc[list(datasets), list(BANDS)]
        im = ax.imshow(a, aspect='auto', cmap=cmap, norm=norm)
        ax.set_title(NAMES[j], fontsize=13, weight='bold', pad=10)
        ax.set_xticks(range(5), [b.replace('-', '–') for b in BANDS])
        ax.set_yticks(range(len(a)), a.index.get_level_values(1) if not j else [])
        ax.axhline(sizes[0]-.5, color='white', lw=4)
        for (y, x), val in np.ndenumerate(a.to_numpy()):
            color = 'white' if norm(val) > .685 or norm(val) < .19 else INK
            ax.text(x, y, f'{val:.3f}', ha='center', va='center', color=color, size=9)
    for i, ds in enumerate(datasets):
        y = .86 - .75*(sum(sizes[:i])+sizes[i]/2)/total
        if ds == 'MVTec':
            ds = 'MVTec AD'
        fig.text(.018, y, ds, rotation=90 if sizes[i] > 2 else 0, va='center', weight='bold', color=MUTED)
    bar = fig.colorbar(im, cax=fig.add_axes([.28, .045, .56, .012]), orientation='horizontal',
                       ticks=[vmin, (vmin+.5)/2, .5, .6, .7, .8, .9])
    bar.outline.set_visible(False)
    fig.savefig(OUT / f'products{suffix}.png', dpi=150)
    plt.close(fig)


def atlas(root):
    rows, grids, maps = load(root)
    rng = np.random.default_rng(42)
    samples = []
    for ds in dict.fromkeys(s['dataset'] for s in rows):
        chosen = []
        for product in sorted({s['category'] for s in rows if s['dataset'] == ds}):
            candidates = sorted([i for i, s in enumerate(rows)
                                 if (s['dataset'], s['category']) == (ds, product)],
                                key=lambda i: rows[i]['id'])
            chosen.append(rng.choice(candidates))
        for start in range(0, len(chosen), 3):
            file = f'{ds}-{1+start//3}.png'
            n = min(3, len(chosen)-start)
            fig, axes = plt.subplots(n*2, 7, figsize=(13.4, 2.3+n*3.25))
            fig.subplots_adjust(left=.163, right=.989, top=1-1.5/fig.get_figheight(), bottom=.55/fig.get_figheight(),
                                hspace=.055, wspace=.035)
            title = 'MVTec AD' if ds == 'MVTec' else ds
            fig.text(.025, .955, f'{title}   /   {start//3+1:02}', weight='bold', size=19)
            fig.text(.025, 1-1./fig.get_figheight(), 'GT shows the original mask above and positive grid cells below.'
                     '    Each map ranks its own 576 responses.', size=11, color=MUTED)
            for col, label in enumerate(['RGB', 'GT'] + [f'k = {k.replace("-", "–")}' for k in BANDS]):
                axes[0, col].set_title(label, weight='bold', size=11)
            for j, ix in enumerate(chosen[start:start+3]):
                row = rows[ix]
                sid = row['id']
                samples.append(dict(dataset=ds, product=row['category'], id=sid, sheet=file))
                from io import BytesIO
                from extension import read, union
                with Image.open(BytesIO(read(row['image_path']))) as img:
                    rgb = np.array(img.convert('RGB').resize((336, 336), Image.Resampling.BICUBIC))
                    raw = union(row['masks'] if 'masks' in row else [row['mask_path']])
                for m, model in enumerate(MODELS):
                    cells = axes[2*j+m]
                    cells[0].imshow(rgb)
                    cells[0].text(-.09, .5, NAMES[m], ha='right', color=COLORS[m],
                                  transform=cells[0].transAxes, size=11, weight='bold')
                    if not m:
                        cells[0].text(-.09, .81, row['category'], weight='bold',
                                      ha='right', transform=cells[0].transAxes, size=11)
                    cells[1].imshow(raw if not m else grids[ix], cmap='gray', vmin=0, vmax=1,
                                    aspect='auto', interpolation='hanning' if not m else 'nearest')
                    for ax, a in zip(cells[2:], maps[sid, model], strict=True):
                        pct = (rankdata(a).reshape(24, 24)-1)/575
                        im = ax.imshow(pct, cmap='inferno', interpolation='nearest', vmin=0, vmax=1)
                    for ax in cells:
                        ax.set_axis_off()
                        ax.set_box_aspect(1)
            bar = fig.colorbar(im, cax=fig.add_axes([.64, .95, .33, .013]), orientation='horizontal',
                               ticks=[0, .25, .5, .75, 1])
            bar.set_ticklabels(['0', '25', '50', '75', '100'])
            bar.outline.set_visible(False)
            fig.text(.625, .951, 'Percentile', ha='right', size=10)
            fig.text(.025, .019, 'Fixed sample per product   /   seed 42', color=MUTED)
            fig.savefig(OUT / file, dpi=125)
            plt.close(fig)
    assert len(samples) == len(set((r['dataset'], r['category']) for r in rows))
    pd.DataFrame(samples).to_csv('results/examples.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--atlas', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if Path('results/summary.csv').is_file():
        names = list(pd.read_csv('results/summary.csv').dataset.unique())
        for i in range(0, len(names), 2):
            suffix = '' if len(names) == 2 else f'-{i//2+1}'
            intervals(names[i:i+2], suffix)
            products(names[i:i+2], suffix)
    if args.atlas:
        atlas(Path(os.environ['R']))
