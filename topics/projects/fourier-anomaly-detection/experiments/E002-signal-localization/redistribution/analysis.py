"""Exploratory P2b tables for the 32 methods. Run after quality, score and timing acceptance."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import fcntl
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from additional import resample
from expansion.interpret import PAIR, contrasts, read_csv
from expansion.tables import summary
from signalops import statistics as st
from signalops.provenance import ARMS, ROOT, checked, elapsed, new_id, read, sha, t0, write
from . import local
from .catalog import BASE, CONTROLS, METHODS, NORMAL, PAIRS, PRIMARY
from .score import packet

FAMILY = {m: ('K16' if s['k'] else 'Q') for m, s in METHODS.items()}
RANK = ['win', 'tie', 'auc', 'top01']
KEY = ['arm', 'method']
EPS = st.EPSILON


def local_stats(jobs, cert, roster, out):
    raw = []
    for job in jobs:
        if job['op'] not in ('DPhaseLow', 'DLapLow'):
            continue
        _, req, records = packet(job, cert)
        tag = job['op'][1:-3]
        prefix = 'd_' + tag.lower() + '_'
        w, h = req['size']
        count = max(1, (w+15)//16-1)*max(1, (h+15)//16-1)
        for i, row in enumerate(records):
            u = row['uid']
            if i < len(req['support']):
                group, subset = u, 'cal'
            else:
                group, subset = roster.at[u, 'group'], roster.at[u, 'kind']
            d = row['meta']['diagnostics']
            info = {k: d[prefix+k] for k in local.DIAG_FIELDS}
            assert np.isfinite(list(info.values())).all() and info['windows'] == count
            assert 0 <= info['nonzero'] <= count and info['corr_valid'] in (0, 1)
            if not info['corr_valid']:
                info['corr_rms_fraction'] = np.nan
            raw.append(dict(arm=job['arm'], source=tag, category=job['cat'], uid=u, group=group,
                            subset=subset, **info))
    frame = pd.DataFrame(raw)
    assert len(frame) == 2*4*(926+234) and not frame.duplicated(['source', 'arm', 'uid']).any()
    keys = ['arm', 'source', 'category', 'subset']
    counts = frame.groupby(keys).agg(images=('uid', 'size'), groups=('group', 'nunique'),
        valid_corr=('corr_valid', 'sum'), windows=('windows', 'sum'), nonzero=('nonzero', 'sum'),
        parseval_max_rel=('parseval_max_rel', 'max'))
    fields = [k for k in local.DIAG_FIELDS if k not in counts and k != 'corr_valid']
    avg = frame.groupby(keys+['group'])[fields].mean().groupby(keys).mean()
    counts.join(avg).reset_index().to_csv(out/'local.csv', index=False)


def rank_summary(rank, roster, out):
    per_image = rank.groupby(KEY+['uid'])[RANK].mean().reset_index()
    info = per_image.join(roster[['db', 'category', 'group', 'regions']], on='uid', validate='many_to_one')
    keys = KEY+['db', 'category']
    counts = info.groupby(keys).agg(images=('uid', 'size'), groups=('group', 'nunique'), regions=('regions', 'sum'))
    by_class = info.groupby(keys+['group'])[RANK].mean().groupby(keys).mean()
    assert len(by_class) == 7*len(ARMS)*len(METHODS)
    counts.join(by_class).reset_index().to_csv(out/'ranking_class.csv', index=False)
    by_db = by_class.groupby(KEY+['db']).mean()
    pooled = by_db.groupby(KEY).mean().assign(db='equal-db').set_index('db', append=True)
    tables = [counts.groupby(KEY+['db']).sum().join(by_db),
              counts.groupby(KEY).sum().assign(db='equal-db').set_index('db', append=True).join(pooled)]
    macro = pd.concat(tables).reset_index()
    assert macro.loc[macro.db.eq('equal-db'), ['images', 'groups', 'regions']].eq([388, 212, 784]).all().all()
    macro.to_csv(out/'ranking_macro.csv', index=False)
    return per_image


def transitions(x, y):
    """Each paired domain contributes to exactly one of four counts."""
    assert x.shape == y.shape and np.isin(x, (0, 1)).all() and np.isin(y, (0, 1)).all()
    return dict(gains=int((x > y).sum()), losses=int((x < y).sum()),
                retained=int(((x == 1) & (y == 1)).sum()), missed_both=int(((x == 0) & (y == 0)).sum()))


def movement(x, y):
    """Count unordered changes separately from swapping the same two windows."""
    coords = ['x1', 'y1', 'x2', 'y2']
    assert x.index.equals(y.index) and x.side.equals(y.side)
    a, b = x[coords].to_numpy(), y[coords].to_numpy()
    same = (a == b).all(1)
    swapped = (a == b[:, [2, 3, 0, 1]]).all(1)
    assert not (same & swapped).any()
    moved = ~(same | swapped)
    # A tie on either side marks possible key sensitivity. It does not establish causation.
    tied = ((x.ties1 > 1) | (x.ties2 > 1) | (y.ties1 > 1) | (y.ties2 > 1)).to_numpy()
    summary = dict(same_order=int(same.sum()), swapped=int(swapped.sum()), different_windows=int(moved.sum()),
                   tied_images=int(tied.sum()), moved_tied=int((moved & tied).sum()),
                   moved_unique=int((moved & ~tied).sum()), groups_moved=x.loc[moved, 'group'].nunique())
    return summary, moved, tied


def paired_rank(roster, x, y):
    tiny = roster.kind.eq('tiny')
    result, weak = st.paired_metric(roster, x, y, tiny)
    assert (result['paired_images'], result['paired_groups'], result['bootstrap_valid']) == (388, 212, 2000)
    assert len(weak) == 1 and weak[0]['category'] == 'vial'
    means = (x-y).where(tiny).groupby([roster[k] for k in ('db', 'category', 'group')]).mean()
    db = means.groupby(level=[0, 1]).mean().groupby(level=0).mean()
    assert abs(db.mean()-result['delta']) < EPS
    return dict(**result, a2=db.a2, real=db.real, without_vial=weak[0]['without_class_delta'])


def compare_arm(args):
    arm, images, rank, roster = args
    tiny = roster.index[roster.kind.eq('tiny')]
    panels = {m: rows.set_index('uid', verify_integrity=True).loc[tiny] for m, rows in images.groupby('method')}
    assert set(panels) == set(METHODS)
    data = rank.set_index(['uid', 'component', 'method'], verify_integrity=True).sort_index()
    regions = data[['ge50', 'auc', 'top01']].unstack('method')
    assert len(regions) == 784 and not regions.isna().any().any()
    image_idx = tiny.get_indexer(regions.index.get_level_values('uid'))
    assert image_idx.min() >= 0
    image_ranks = regions.groupby(level='uid').mean().reindex(roster.index)
    changes, estimates = [], []
    for method, control in PAIRS:
        key = dict(arm=arm, method=method, control=control)
        x, y = panels[method], panels[control]
        moved_stats, moved, tied = movement(x, y)
        a, b = (regions['ge50', m].to_numpy() for m in (method, control))
        assert np.array_equal(a[~moved[image_idx]], b[~moved[image_idx]])
        gains, losses = a > b, a < b
        gates = transitions(a*x.opened.to_numpy()[image_idx], b*y.opened.to_numpy()[image_idx])
        stats = dict(**key, images=len(tiny), groups=x.group.nunique(), regions=len(regions), **moved_stats,
            **transitions(a, b), groups_gained=x.group.iloc[image_idx[gains]].nunique(),
            groups_lost=x.group.iloc[image_idx[losses]].nunique(),
            gains_tied=int((gains & tied[image_idx]).sum()), losses_tied=int((losses & tied[image_idx]).sum()),
            **{'gated_'+k: v for k, v in gates.items()})
        for metric in ('auc', 'top01'):
            p, q = (image_ranks[metric, m] for m in (method, control))
            estimates.append(dict(**key, metric=metric, **paired_rank(roster, p, q)))
            diff = (regions[metric, method] - regions[metric, control]).to_numpy()
            for direction, mask in [('up', diff > EPS), ('down', diff < -EPS), ('same', abs(diff) <= EPS)]:
                label = metric+'_'+direction
                stats[label] = int(mask.sum())
                stats[label+'_gains'] = int((mask & gains).sum())
                stats[label+'_losses'] = int((mask & losses).sum())
        changes.append(stats)
    return changes, estimates


def diagnostics(images, stage, out, roster):
    rank = pd.read_pickle(stage/'scored/ranking.pkl')
    regions = pd.read_pickle(stage/'scored/regions.pkl')
    main = regions[regions.area.eq(10) & regions.hot.eq(1) & regions.method.isin(METHODS) &
                   regions.uid.isin(roster.index[roster.kind.eq('tiny')])]
    keys = [*KEY, 'uid', 'component', 'pixels']
    joined = rank.merge(main[keys+['ge50']], on=keys, validate='one_to_one')
    assert len(joined) == len(main) == len(rank) == 784*4*len(METHODS)
    per_image = rank_summary(joined, roster, out)
    tasks = [(a, images[images.arm.eq(a)], joined[joined.arm.eq(a)], roster) for a in ARMS]
    with ProcessPoolExecutor(max_workers=4) as executor:
        windows, ranks = (pd.DataFrame([row for block in blocks for row in block])
                          for blocks in zip(*executor.map(compare_arm, tasks)))
    assert len(windows) == len(PAIRS)*4 and len(ranks) == len(windows)*2
    windows.to_csv(out/'transitions.csv', index=False)
    ranks.to_csv(out/'ranking_paired.csv', index=False)
    return per_image, ranks


def replay(stage, out, roster, per_image, ranks):
    """Independently replay all primary and diagnostic intervals from group resampling weights."""
    images = pd.read_pickle(stage/'scored/images.pkl')
    images = images[images.method.isin(METHODS)].copy()
    images['gated_coverage'] = images.coverage * images.opened
    images['gated_actual'] = images.actual * images.opened
    images['false_open'] = images['tiny_open'] = images.opened
    plans = {kind: resample.design(roster, kind) for kind in ('all', 'tiny', 'normal')}
    paired = read_csv(out/'paired.csv')
    errors = []
    for (arm, area), rows in paired.groupby(['arm', 'area']):
        panel = images[images.arm.eq(arm) & images.area.eq(area)]
        for metric, checks in rows.groupby('metric'):
            kind = {'gated_actual': 'all', 'false_open': 'normal'}.get(metric, 'tiny')
            errors.append(resample.compare(panel, roster, checks, plans[kind]))
    for (arm, metric), rows in ranks.groupby(['arm', 'metric']):
        errors.append(resample.compare(per_image[per_image.arm.eq(arm)], roster, rows, plans['tiny']))
    return dict(rows=len(paired)+len(ranks), max_error=max(errors), seed=42, draws=2000)


def strongest(macro, timing, pairs):
    """Compare all new readouts with the best prespecified same-budget control in each arm."""
    panel = macro[macro.area.eq(10) & macro.hot.eq(1) & macro.db.eq('equal-db') & macro.method.isin(METHODS)]
    cols = KEY + ['coverage', 'miss', 'ap', 'gated_coverage', 'false_open', 'gated_actual']
    main = panel[cols].merge(timing[KEY+['p50_ms', 'p95_ms']], on=KEY, validate='one_to_one')
    assert len(main) == len(ARMS)*len(METHODS) and main.notna().all().all()
    main['family'] = main.method.map(FAMILY)
    eligible = main[main.method.isin([*CONTROLS, *NORMAL])]
    best = eligible.sort_values(['coverage', 'miss', 'p50_ms', 'method'], ascending=[False, True, True, True])
    best = best.drop_duplicates(['arm', 'family'])
    assert len(best) == 2*len(ARMS)
    result = main[~main.method.isin(BASE)].merge(best.rename(columns={'method': 'control'}),
        on=['arm', 'family'], suffixes=('', '_control'), validate='many_to_one')
    result = result.merge(pairs.reset_index()[PAIR+['delta', 'ci_low', 'ci_high', 'change_groups', 'status',
        'a2', 'real', 'without_vial', 'fixed_support', 'gated_support']], on=PAIR, validate='one_to_one')
    assert len(result) == (len(METHODS)-len(BASE))*len(ARMS)
    np.testing.assert_allclose(result.coverage-result.coverage_control, result.delta, atol=EPS, rtol=0)
    return result.sort_values(KEY)


def main():
    from . import loo
    from .runner import STUDY, inputs, plans, require, snapshot

    assert __debug__ and not (ROOT/'stages/P3').exists()
    start = t0()
    with (ROOT/'score.lock').open('a') as lock, TemporaryDirectory(dir=STUDY) as directory:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (STUDY/'tables').exists()
        cert = require('quality')
        timer = require('timer')
        source = snapshot(new_id())
        score = read(STUDY/'scored/score.json')
        assert cert['protocol'] == timer['protocol'] == score['protocol']
        assert sha(STUDY/'quality-accepted.json') == score['quality']
        timing = read_csv(checked(STUDY/'timing.csv', timer['files']['timing.csv']))
        assert timing.samples.eq(104).all() and timing.calls.eq(416).all()
        jobs, scope = plans('quality'), inputs()[0]
        tmp = Path(directory)
        (tmp/'scored').symlink_to((STUDY/'scored').resolve(), target_is_directory=True)
        images = summary(tmp, scope, FAMILY, PAIRS, METHODS)
        out = tmp/'tables'
        pairs, focal = contrasts(out, PRIMARY)
        strongest(read_csv(out/'macro_metrics.csv'), timing, pairs).to_csv(out/'strongest.csv', index=False)
        roster = st.load_roster(STUDY/'scored/roster.csv')
        local_stats(jobs, cert, roster, out)
        for job in jobs:
            if job['op'] in loo.PACKS:
                packet(job, cert)
        bank = loo.gather(jobs, scope, images, out)
        prior = require('holdout')
        assert bank['protocol'] == prior['protocol'] == cert['protocol']
        assert bank['heldout'] == prior['heldout']
        print('verified focal comparisons, local grids and reference support', flush=True)
        per_image, ranks = diagnostics(images, STUDY, out, roster)
        audit = replay(STUDY, out, roster, per_image, ranks)
        files = {p.name: sha(p) for p in sorted(out.glob('*.csv'))}
        write(out/'metrics.json', dict(files=files, execution=elapsed(start), cmd=sys.argv, source=source,
            protocol=cert['protocol'], input=sha(STUDY/'scored/score.json'), timer=sha(STUDY/'timer-accepted.json'),
            quality=score['quality'], bank=bank, bootstrap=audit, pairs=len(pairs), focal=len(focal)))
        out.rename(STUDY/'tables')
        print('verified', len(files), 'tables', audit, flush=True)


if __name__ == '__main__':
    main()
