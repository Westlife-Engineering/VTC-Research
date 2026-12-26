"""Historical E001 x E002 cross-check, using only the published CSVs listed below.

model and model_classes share stage, same-query arm, method and comparison.
fixed_model_M fixes the E001 block-16 reference at M. Q has no reference and R
uses its own query scale. Coverage means half of a native component in the two
fixed windows. miss means zero foreground pixels across the image. gated_coverage
uses the signal's own alarm. All three are signal metrics unless prefixed.
The two-library averages first average classes within each library. E001 alarm
rates use its within-class image metric, E002 uses its original group metric.

regions_* and images_* count the four raw localization outcomes vs E001 alone.
On an image the two methods may cover different components. *_on_model_misses
concerns model *alarm* negatives. Contact needs just one pixel, independently
of the signal alarm. The number of such images reaching half coverage is
unpublished. extra_false_opens counts additional normal alarms under logical OR.
extra_tiny_* bound the extra tiny alarms under OR from class marginals.
extra_false_groups uses any alarm per group, even across different images.
exclusive_regions_* bound unique raw components vs E001 plus every other
method in signal_pool, within this stage and arm only. These are finite-set
bounds. model_exclusive_* and uncovered_* bound what E001 alone covers and
what the entire pool including E001 misses, repeated per method for context.
None is a confidence interval or a result of fusing selectors at fixed budget.

vision uses the historical pooled E001 RGB-to-score clock in ms, excluding
map restoration. Signal p50_ms includes restoration, windows and gating.
Never add or divide the two clocks. None marks unavailable measurements.
"""
from __future__ import annotations

import csv
import gzip
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean


_ROOT = Path(__file__).resolve().parents[1]
_E1 = _ROOT.parent / 'E001-resolution-sensitivity/results/tables'
_E2 = _ROOT / 'results'
_CROSS = {'P2b': _E2/'P2b/E001', 'P3': _E2/'late-cross/tables'}
_SPATIAL = _E2/'late-cross/spatial.csv'
SOURCES = [_E1/'scores.csv', _E1/'timing.csv', _SPATIAL]
for _stage, _folder in _CROSS.items():
    SOURCES += [_E2/_stage/name for name in ('base.csv', 'by-class.csv')]
    SOURCES += [_folder/(key+'.csv.gz') for key in
                ('complementarity', 'tiny_by_model_detection', 'normal_joint')]

_CELLS = ('signal_only', 'model_only', 'both', 'neither')
_RATES = ('miss', 'gated_coverage', 'tiny_open', 'false_open')
_COUNTS = ('tiny_images', 'tiny_groups', 'regions', 'normal_images', 'normal_groups',
           'signal_missed_images', 'model_missed_images', 'model_tiny_detected',
           'model_tiny_missed', 'signal_tiny_open', 'contact_on_model_misses',
           'signal_false_opens', 'model_false_opens', 'extra_false_opens',
           'joint_false_opens', 'extra_tiny_low', 'extra_tiny_high',
           'exclusive_regions_low', 'exclusive_regions_high', 'model_exclusive_low', 'model_exclusive_high',
           'uncovered_low', 'uncovered_high', 'extra_false_groups', 'joint_false_groups',
           'signal_false_groups', 'model_false_groups', 'same_image_shared_groups',
           *(p+k for p in ('regions_', 'images_') for k in _CELLS))


def _check(ok, context):
    if not ok:
        raise ValueError(context)


def _same(a, b, context):
    _check(isclose(float(a), float(b), abs_tol=1e-10, rel_tol=0), context)


def _read(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def _index(rows, *fields):
    items = {}
    for row in rows:
        key = tuple(row[f] for f in fields)
        _check(key not in items, ('duplicate', fields, key))
        items[key] = row
    return items


def _macro(rows, key):
    return fmean(fmean(float(x[key]) for x in rows if x['db'] == db) for db in ('a2', 'real'))


def _pool(stage, arm):
    if stage == 'P2b':
        return [f'{family}{n:02d}' for family, top in [('Q', 24), ('R', 8)] for n in range(1, top+1)]
    q = ['Q01','Q11'] if arm in 'LM' else ['Q04','Q20']
    return q + ['R01', 'R02', 'R05' if arm == 'N' else 'R04']


def _cross(folder, table):
    for r in _read(folder/(table+'.csv.gz')):
        if r['comparison'] == 'fixed_model_M' and r.get('kind', 'tiny') == 'tiny':
            _check((r['ref'], r['model_scale'], r['model_role']) == ('main', 'M', 'ref'), table)
            yield r


def _class(meta, score, signal, loc, normal, split):
    context = (meta['stage'], meta['arm'], meta['method'], score['category'])
    n, g, nr = (int(score[k]) for k in ('tiny', 'tiny_groups', 'normal'))
    ng, domains = int(score['normal_groups']), int(loc['regions'])
    _check(n == int(loc['planned_images']) == int(loc['jointly_successful_images']) ==
           int(loc['localized_images']) == int(signal['tiny_images_scored']) and
           g == int(loc['localized_groups']) == int(signal['tiny_groups_scored']) and
           domains == int(signal['tiny_regions_scored']) and domains >= n >= g > 0, context)
    _check(nr == int(normal['planned_normals']) == int(normal['paired_normal_images']) ==
           int(signal['normal_images_calibrated']) and ng == int(normal['paired_normal_groups'])
           and nr >= ng > 0, context)
    cells = {prefix+k:int(loc[prefix+k]) for prefix in ('regions_', 'images_') for k in _CELLS}
    _check(min(cells.values()) >= 0 and sum(cells['regions_'+k] for k in _CELLS) == domains
           and sum(cells['images_'+k] for k in _CELLS) == n, context)
    _check(cells['regions_signal_only']+cells['regions_both'] ==
           int(signal['tiny_regions_covered_50_draws']), context)
    _same(signal['coverage'], loc['signal_half_coverage'], context)
    _check(sum(int(row['regions']) for row in split.values()) == domains, context)
    for k in ('missed', 'detected'):
        _check(int(split.get(k, {}).get('images', 0)) == int(score['tiny_'+k]), context)
    missed = int(score['tiny_missed'])
    contact = missed - int(split.get('missed', {}).get('signal_fully_missed_images', 0))
    no_touch = int(loc['signal_fully_missed_images'])
    _check(no_touch == int(signal['tiny_complete_miss_draws']) ==
           sum(int(v['signal_fully_missed_images']) for v in split.values())
           and 0 <= contact <= missed, context)
    model_open, signal_open = int(score['tiny_detected']), int(signal['tiny_open_images'])
    _check(model_open + missed == n and 0 <= signal_open <= n, context)
    false = {k:int(normal['images_'+k]) for k in _CELLS}
    groups = {k:int(normal['groups_'+k]) for k in _CELLS}
    shared = int(normal['same_image_shared_false_open_groups'])
    _check(min(groups.values()) >= 0 and sum(groups.values()) == ng and
           0 <= shared <= min(groups['both'],false['both']) and
           groups['signal_only'] <= false['signal_only'] and
           groups['model_only'] <= false['model_only'], context)
    _check(min(false.values()) >= 0 and sum(false.values()) == nr and
           false['signal_only']+false['both'] == int(signal['false_open_images']) and
           false['model_only']+false['both'] == int(score['false_positives']), context)
    return dict(**meta, db=score['dataset'], category=score['category'],
                tiny_images=n, tiny_groups=g, normal_images=nr, normal_groups=ng, regions=domains,
                signal_coverage=float(signal['coverage']), model_coverage=float(loc['model_half_coverage']),
                signal_missed_images=no_touch, model_missed_images=int(loc['model_fully_missed_images']),
                model_tiny_detected=model_open, model_tiny_missed=missed, signal_tiny_open=signal_open,
                contact_on_model_misses=contact, half_images_on_model_misses=None,
                extra_tiny_low=max(0, signal_open-model_open), extra_tiny_high=min(signal_open, missed),
                signal_false_opens=int(signal['false_open_images']), model_false_opens=int(score['false_positives']),
                extra_false_opens=false['signal_only'], joint_false_opens=false['both'],
                extra_false_groups=groups['signal_only'], joint_false_groups=groups['both'],
                model_false_groups=groups['both']+groups['model_only'],
                signal_false_groups=groups['both']+groups['signal_only'], same_image_shared_groups=shared,
                p50_ms=float(signal['p50_ms']), **cells, **{k:float(signal[k]) for k in _RATES})


def _exclusive(rows):
    # Each A_i is a subset of the SAME model-uncovered components.
    # Bound |A_i minus union_{j != i} A_j| before pooling classes.
    _check(len({(x['regions_signal_only']+x['regions_neither'], x['model_missed_images'],
                 x['images_model_only']+x['images_both']) for x in rows}) == 1, 'model support drift')
    total = sum(x['regions_signal_only'] for x in rows)
    model_size, = {x['regions_both']+x['regions_model_only'] for x in rows}
    missed = rows[0]['regions_signal_only'] + rows[0]['regions_neither']
    lower = max(0,model_size-sum(x['regions_both'] for x in rows))
    upper = min(x['regions_model_only'] for x in rows)
    residual = min(x['regions_neither'] for x in rows)
    for x in rows:
        _same(x['model_coverage'], rows[0]['model_coverage'], 'model localization drift')
        own = x['regions_signal_only']
        x['exclusive_regions_low'] = max(0, 2*own-total)
        x['exclusive_regions_high'] = min(own, min(y['regions_neither'] for y in rows if y is not x))
        x.update(model_exclusive_low=lower,model_exclusive_high=upper,
                 uncovered_low=max(0,missed-total),uncovered_high=residual)


def _summarize(meta, rows, base, spatial):
    values = {k:sum(x[k] for x in rows) for k in _COUNTS}
    rates = {k:_macro(rows,k) for k in ('signal_coverage','model_coverage', *_RATES)}
    for k in ('coverage', *_RATES):
        _same(rates['signal_coverage' if k == 'coverage' else k], base[k], (meta,k))
    for k, src in [('tiny_images','tiny_images_scored'), ('tiny_groups','tiny_groups_scored'),
                   ('regions','tiny_regions_scored'), ('signal_missed_images','tiny_complete_miss_draws'),
                   ('normal_images','normal_images_calibrated'), ('signal_tiny_open','tiny_open_images'),
                   ('signal_false_opens','false_open_images')]:
        _check(values[k] == int(base[src]), (meta,k))
    weighted = dict.fromkeys((*_CELLS, 'model_miss'))
    if spatial is not None:
        weighted = {k:float(spatial[k]) for k in weighted}
        for k in _CELLS:
            _check(values['regions_'+k] == int(spatial['regions_'+k]), (meta,k))
        _check(int(spatial['images']) == values['tiny_images'] and int(spatial['groups']) ==
               values['tiny_groups'] and int(spatial['classes']) == len(rows), meta)
        _same(sum(weighted[k] for k in _CELLS), 1, meta)
        for side in ('signal', 'model'):
            k = side+'_coverage'
            _same(weighted[side+'_only']+weighted['both'], rates[k], (meta,k))
            _same(spatial[k], rates[k], (meta,k))
        _same(spatial['signal_miss'], rates['miss'], meta)
    return dict(**meta, classes=len(rows), **rates, **weighted, **values,
                half_images_on_model_misses=None, p50_ms=float(base['p50_ms']), p95_ms=float(base['p95_ms']))


def _vision(stage, arm, scores, timing):
    rows = [dict(r, db=r['dataset']) for r in scores]
    _check(all(r['status'] == 'passed' for r in rows), (stage,arm,'E001 status'))
    times = {}
    for p in ('p50', 'p95'):
        value = timing.get(p)
        ms = 1000*float(value) if value else None
        _check(ms is None or (isfinite(ms) and ms > 0), (stage,arm,p))
        times[p+'_ms'] = ms
    return dict(stage=stage, arm=arm, model_ref='M', layer=16, classes=len(rows),
                tiny_recall=_macro(rows,'tiny_recall'), fpr=_macro(rows,'fpr'),
                timing_calls=int(timing['n']) if timing.get('n') else None, **times,
                **{k:sum(int(r[k]) for r in rows) for k in
                   ('tiny','tiny_detected','tiny_missed','normal','false_positives')})


def build() -> dict[str, list[dict]]:
    """Read the historical P2b and P3 release. No raw queries or Run files."""
    out = {'model':[], 'model_classes':[], 'vision':[]}
    scores = _index((r for r in _read(_E1/'scores.csv') if r['stage'] in _CROSS and
                     (r['layer'],r['support'],r['ref']) == ('16','ref','M')),
                    'stage','arm','dataset','category')
    timing = _index((r for r in _read(_E1/'timing.csv') if r['mode']=='vision' and r['scope']=='pooled'),
                    'stage','arm')
    spatial = _index((r for r in _read(_SPATIAL) if r['db']=='equal-db' and r['ref']=='main'),
                     'arm','method')
    fields = ('arm','method','db','category')
    for stage, folder in _CROSS.items():
        base = _index(_read(_E2/stage/'base.csv'), 'arm','method')
        signal = _index(_read(_E2/stage/'by-class.csv'), *fields)
        loc = _index(_cross(folder,'complementarity'), *fields)
        normal = _index(_cross(folder,'normal_joint'), *fields)
        split = _index(_cross(folder,'tiny_by_model_detection'), *fields,'model_detection')
        _check(set(base) == {(a,m) for a in 'LMHN' for m in _pool(stage,a)}, stage)
        _check(set(loc) == set(signal) == set(normal) == {k[:-1] for k in split} and
               all(k[-1] in ('detected','missed') for k in split), stage)
        for arm in 'LMHN':
            pool = _pool(stage, arm)
            cats = sorted((db,c) for s,a,db,c in scores if (s,a)==(stage,arm))
            _check(len(cats)==7 and {db for db,_ in cats}=={'a2','real'} and
                   {key[1:] for key in loc if key[0]==arm} ==
                   {(m,db,c) for m in pool for db,c in cats}, (stage,arm,'support'))
            models = [scores[stage,arm,db,c] for db,c in cats]
            out['vision'].append(_vision(stage,arm,models,timing.get((stage,arm),{})))
            meta = {m:dict(stage=stage,arm=arm,method=m,comparison='fixed_model_M',model_ref='M',
                           signal_ref=arm if m.startswith('R') else None, signal_pool='|'.join(pool))
                    for m in pool}
            grouped = {m:[] for m in pool}
            for (db,c), score in zip(cats, models):
                rows = []
                for m in pool:
                    k = (arm,m,db,c)
                    by_gate = {t:split[k+(t,)] for t in ('detected','missed') if k+(t,) in split}
                    r = _class(meta[m],score,signal[k],loc[k],normal[k],by_gate)
                    rows.append(r)
                    grouped[m].append(r)
                _exclusive(rows)
                out['model_classes'].extend(rows)
            for m in pool:
                late = spatial[arm,m] if stage=='P3' else None
                out['model'].append(_summarize(meta[m],grouped[m],base[arm,m],late))
    return out
