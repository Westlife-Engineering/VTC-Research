"""Strict output joins and scoring. Inference artifacts stay immutable."""
from collections import defaultdict
from contextlib import ExitStack
import json
import math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
import os
import shutil
import time

import numpy as np

from .assets import dump, sha
from .components import inspect
from .data import load_mask, load_rgb
from .geometry import geometry, restore
from .metrics import calibrate, summarize
from .pixel import pixel_ap
from .protocol import PRIMARY, Treatment
from .stats import compare, compact, aggregate_comparisons, development_scores, select_development, confirm
from .timing import summarize_timing


def read(path):
    return json.loads(Path(path).read_bytes())


def lines(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def expected(spec):
    layers = list(spec['layers'])
    if 32 in layers and 'merger' in layers:
        layers.append('32_pool')
    keys = defaultdict(set)
    for case in spec['cases']:
        c = Treatment(**case)
        keys[c.arm].update(c.key(layer) for layer in layers)
    return keys


def collect(spec, folders, mode):
    """Require a full disjoint partition, exactly one record per assigned image and arm."""
    vision = mode == 'vision'
    schema = expected(spec) if vision else {a: set() for a in spec['language']}
    wanted = set(spec['queries'] + spec['cal'])
    assigned, result, missing = set(), {}, []
    for folder in folders:
        done = read(folder / 'done.json')
        ids = set(done['ids'])
        if len(ids) != len(done['ids']) or ids & assigned or not ids <= wanted:
            raise ValueError(f'Overlapping or foreign shard {folder}')
        assigned.update(ids)
        oom = list(lines(folder / 'oom.jsonl')) if (folder / 'oom.jsonl').exists() else []
        for item in lines(folder / f'{mode}.jsonl'):
            image_id, arm = item['id'], item['arm']
            key = image_id, arm
            if image_id not in ids or arm not in schema or key in result:
                raise ValueError(f'Unexpected record {key}')
            if vision:
                file = folder / item['file']
                if file.parent != folder or sha(file) != item['sha256']:
                    raise ValueError(f'Changed score grid {key}')
                item['path'] = file
                actual = set(item['scores'])
                if actual != schema[arm]:
                    missing_n = {k for k in schema[arm] if k.startswith('N.N.')}
                    if not (missing_n and actual == schema[arm]-missing_n and
                            any(r['step']=='reference' and r['arm']=='N' and r['attempt']==2 for r in oom)):
                        raise ValueError(f'Layer/reference coverage differs: {key}')
                    missing.append(dict(id=image_id, arm='N.N', reason='reference OOM'))
                with np.load(file, allow_pickle=False) as grids:
                    if set(grids.files) != actual:
                        raise ValueError(f'Grid keys differ: {key}')
                for score, peak in item['scores'].values():
                    if not 0 <= score <= peak + 1e-6 or not 0 <= peak <= 2:
                        raise ValueError(f'Invalid cosine distance: {key}')
            else:
                from .model import answer_label
                if (answer_label(item['text']) != item['answer'] or not 1 <= len(item['token_ids']) <= 8
                        or not math.isfinite(item['margin'])
                        or item['margin'] != item['yes_logit'] - item['no_logit']):
                    raise ValueError(f'Language output mismatch: {key}')
            result[key] = item
        for image_id in sorted(ids):
            for arm in schema:
                if (image_id, arm) in result:
                    continue
                if arm not in ('N', 'Half') or not any(
                        (r.get('id') == image_id or image_id in r.get('skipped_ids', []))
                        and r['arm'] == arm and r['attempt'] == 2 for r in oom):
                    raise ValueError(f'Missing {image_id} {arm}')
                missing.append(dict(id=image_id, arm=arm, reason='query OOM'))
    if assigned != wanted:
        raise ValueError('Incomplete prediction shards')
    return result, missing


def replay_early(early, current):
    """Use frozen P2a outputs after checking the simultaneous multi-tap pass."""
    for index, src in early.items():
        dst = current[index]
        with np.load(src['path'], allow_pickle=False) as before, np.load(dst['path'], allow_pickle=False) as after:
            for k, v in src['scores'].items():
                if v != dst['scores'][k] or not np.array_equal(before[k], after[k]):
                    raise ValueError(f'P2a and multi-layer replay differ at {index} {k}')
                dst['scores'][k] = v
                dst.setdefault('reused', {})[k] = src['path']


def pixel_entries(query, predictions, key):
    arm = key.split('.')[0]
    for r in query:
        item = predictions[r['id'], arm]
        with np.load(item.get('reused', {}).get(key, item['path']), allow_pickle=False) as z:
            grid = z[key]
        meta = geometry(r['width'], r['height'], arm)
        stride = 28 if key.endswith(('.merger', '.32_pool')) else 14
        if (grid.dtype != np.float32 or grid.shape != meta.grid_shape(stride) or not np.isfinite(grid).all()
                or grid.min() < 0 or grid.max() > 2):
            raise ValueError(f'Invalid grid: {key} {r["id"]}')
        valid = grid[meta.valid_fractions(stride) > 0]
        k = (len(valid) + 99) // 100
        if abs(float(np.partition(valid, -k)[-k:].mean())-r['score']) > 1e-5 or float(valid.max()) != r['peak']:
            raise ValueError(f'Grid and scalar disagree: {key} {r["id"]}')
        yield r, restore(grid, meta).clip(0, 2), load_mask(r)


def scored(rows, spec, table, key):
    arm = key.split('.')[0]
    cal, query = [], []
    for ids, target in ((spec['cal'], cal), (spec['queries'], query)):
        for image_id in ids:
            row = rows[image_id]
            item = table.get((image_id, arm))
            if item is None:
                continue
            if key.endswith('.lang'):
                target.append(dict(row, score=item['margin'], answer=item['answer']))
            elif key in item['scores']:
                score, peak = item['scores'][key]
                target.append(dict(row, score=score, peak=peak))
    return cal, query


def pairs(spec):
    for layer in [*spec['layers'], *(['32_pool'] if 'merger' in spec['layers'] else []),
                  *(['lang'] if spec['language'] else [])]:
        branch = str(layer)
        for arm, base in [('L', 'M'), ('H', 'M'), ('H', 'U'), ('U', 'M'), ('S', 'M'),
                          ('N', 'Half'), ('N', 'H'), ('Half', 'M')]:
            yield branch, f'{arm}-{base}', Treatment(base).key(layer), Treatment(arm).key(layer)
    for arm, base, scale in [('H','U','H'), ('S','M','S')]:
        yield 'reference', f'{arm}-{base}@{scale}', Treatment(base, scale).key(16), Treatment(arm, scale).key(16)
    for role in ('ref2', 'ref3'):
        yield 'support', f'H-M@{role}', Treatment('M', 'M', role).key(16), Treatment('H', 'M', role).key(16)
        for arm in ('H', 'M'):
            yield 'support', f'{arm}@{role}-ref', Treatment(arm).key(16), Treatment(arm, 'M', role).key(16)
    for arm in ('L', 'M', 'S', 'H', 'U', 'N', 'Half'):
        yield 'layer', f'{arm}.merger-32_pool', Treatment(arm).key('32_pool'), Treatment(arm).key('merger')
        if arm in ('L', 'H', 'N', 'S', 'U'):
            ref = 'H' if arm == 'U' else arm
            yield 'reference', f'{arm}@{ref}-M', Treatment(arm).key(16), Treatment(arm, ref).key(16)


def score_class(spec, rows, predictions, language, out, scratch):
    samples = 2000 if spec['stage'] in ('P2b', 'P3') else 0
    metrics, groups, pixels, comparisons = {}, {}, {}, {}
    main = {Treatment(a).key(16) for a in PRIMARY}
    keys = [k for group in expected(spec).values() for k in group]
    keys.extend(Treatment(arm).key('lang') for arm in spec['language'])
    with ExitStack() as stack:
        for key in sorted(keys):
            vision = not key.endswith('.lang')
            cal, query = scored(rows, spec, predictions if vision else language, key)
            if not query or len(cal) != len(spec['cal']):
                if not key.startswith(('N.', 'Half.')):
                    raise ValueError('Incomplete primary arm')
                metrics[key] = {'status': 'missing', 'cal': len(cal), 'queries': len(query)}
                continue
            threshold = calibrate(cal)
            report = summarize(query, threshold)
            groups[key] = (query, threshold)
            report.update(calibration=threshold, status='passed', pixel_ap=None)
            if vision:
                peak_cal = calibrate([dict(r, score=r['peak']) for r in cal])
                report['peak'] = dict(calibration=peak_cal, **summarize([dict(r, score=r['peak']) for r in query], peak_cal))
                start = time.monotonic()
                # Reserve temporary space only for the active class and its main comparisons.
                maximum = min(24 * 1024**3, int(shutil.disk_usage(scratch).free * .75))
                px = stack.enter_context(pixel_ap(pixel_entries(query, predictions, key), scratch,
                                                  bootstrap=bool(samples and key in main), max_bytes=maximum))
                pixels[key] = px
                report.update(pixel_ap=px.ap, pixel=px.compact(), pixel_seconds=time.monotonic()-start)
            metrics[key] = report
            print(spec['category'], key, len(query), 'scored', flush=True)
        for branch, name, base, alt in pairs(spec):
            if base not in groups or alt not in groups:
                continue
            left, lc = groups[base]
            right, rc = groups[alt]
            bp, cp = pixels.get(base), pixels.get(alt)
            if bp is not None and bp.ids != cp.ids:
                both = bp.ids & cp.ids
                if not both:
                    continue
                def subset(key, items):
                    if pixels[key].ids == both:
                        return pixels[key]
                    stream = pixel_entries([r for r in items if r['id'] in both], predictions, key)
                    return stack.enter_context(pixel_ap(stream, scratch, max_bytes=24*1024**3))
                bp, cp = subset(base, left), subset(alt, right)
            paired = compare(left, right, lc, rc, base_pixels=bp, candidate_pixels=cp, resamples=samples)
            comparisons[f'{branch}/{name}'] = paired
        dump(out / 'class.json', dict(metrics=metrics, comparisons=compact(comparisons)))
        return metrics, comparisons


def inspect_components(rows, spec, out):
    arms = list(expected(spec))
    with (out / 'components.jsonl').open('x') as f:
        for image_id in spec['queries']:
            row = rows[image_id]
            if not row['label']:
                continue
            components = inspect(load_rgb(row), load_mask(row), arms)
            if sum(r['area'] for r in components) != row['mask_pixels']:
                raise ValueError('Area changed in diagnostic path')
            for region in components:
                print(json.dumps(dict(id=image_id, lighting=row['lighting'], tiny=row['tiny'], **region),
                                 allow_nan=False), file=f)


def timing_records(spec, mode, folder, predictions):
    """Match timing IDs and outputs to the separate quality pass."""
    stats = read(folder / 'timing.json')
    allowed = set(expected(spec) if mode == 'vision' else spec['language'])
    if set(stats['arms']) - allowed or (allowed - set(stats['arms'])) - {'Half', 'N'}:
        raise ValueError('Invalid timing coverage')
    absent = allowed - set(stats['arms'])
    if absent:
        failures = {rec['arm'] for rec in lines(folder / 'oom.jsonl') if rec['attempt'] == 2}
        if not absent <= failures:
            raise ValueError('Timing arm dropped without OOM evidence')
    wanted = {(a, i, r) for a in stats['arms'] for i in spec['timed'] for r in range(4)}
    result = defaultdict(list)
    for rec in lines(folder / 'times.jsonl'):
        if rec['arm'] in absent:
            continue
        pair = rec['id'], rec['arm']
        wanted.remove((rec['arm'], rec['id'], rec['repetition']))
        item = predictions.get(pair)
        if item is None and rec['arm'] in ('N', 'Half'):
            continue
        if mode == 'vision':
            score = item['scores'][Treatment(rec['arm']).key(16)][0]
            if abs(rec['score'] - score) > 1e-5:
                raise ValueError('Quality and latency vision scores disagree')
        elif mode == 'generate':
            if rec['token_ids'] != item['token_ids']:
                raise ValueError('Generated sequence changed in timing pass')
        elif rec['margin'] != item['margin']:
            raise ValueError('First logits changed in timing pass')
        result[rec['arm']].append(rec)
    if wanted:
        raise ValueError('Incomplete timing series')
    return result


def fold(stage, results, timings, selected=None):
    summaries, paired = defaultdict(dict), defaultdict(list)
    for (dataset, category), (metrics, comparisons) in results.items():
        for arm in ('L', 'M', 'H'):
            summaries[arm][dataset, category] = metrics[Treatment(arm).key(16)]
        for name, comparison in comparisons.items():
            paired[name].append(comparison)
    aggregate = {key: compact(aggregate_comparisons(data)) for key, data in paired.items()}
    report = dict(stage=stage, aggregate=aggregate, timing=timings)
    if stage == 'P2b':
        scores = development_scores(summaries, timings['vision'])
        report.update(development=scores, selection=select_development(scores))
    elif stage == 'P3':
        if selected not in ('L', 'M', 'H'):
            raise ValueError('Missing development selection')
        report.update(selected=selected, decisions={})
        for branch, mode in (('16', 'vision'), ('lang', 'first')):
            decisions = {}
            for scope in ('a2', 'real', 'equal_dataset'):
                ts = timings[mode] if scope == 'equal_dataset' else timings.get(mode + '/' + scope, {})
                faster = ts['L']['p50'] < ts['M']['p50'] if 'L' in ts and 'M' in ts else None
                comparisons = {pair: aggregate[f'{branch}/{pair}'] for pair in ('L-M', 'H-M', 'H-U')}
                decisions[scope] = confirm(
                    selected, comparisons, faster=faster, scope=scope,
                    ap_metric='image_ap' if branch == 'lang' else 'pixel_ap',
                )
            report['decisions'][branch] = decisions
    return report


def _class_task(directory, spec, rows, jobs, early):
    category, stage = spec['category'], spec['stage']
    timer = defaultdict(lambda: defaultdict(list))
    out = directory / category
    out.mkdir()
    vision, gaps = collect(spec, jobs['quality-vision'][category], 'vision')
    if stage == 'P2b' and category in early[0]:
        prior, _ = collect(early[0][category], early[1]['quality-vision'][category], 'vision')
        replay_early(prior, vision)

    language = {}
    if spec['language']:
        language, _ = collect(spec, jobs['quality-language'][category], 'language')
    if stage != 'P1':
        for mode in (['vision', 'first', 'generate'] if language else ['vision']):
            root, = jobs['timing-' + mode][category]
            timed = timing_records(spec, mode, root, vision if mode == 'vision' else language)
            for arm, recs in timed.items():
                for key in (mode, mode+'/'+spec['dataset'], mode+'/'+category):
                    timer[key][arm].extend(recs)
    inspect_components(rows, spec, out)
    # RAM-backed temporary shards avoid persistent writes. Fall back to the execution volume.
    shared = Path('/dev/shm')
    free_ram = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    if Path('/proc/meminfo').exists():
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                free_ram = int(line.split()[1])*1024
    use_ram = (shared.is_dir() and shutil.disk_usage(shared).free > 104*1024**3
               and free_ram > 130*1024**3)
    with TemporaryDirectory(prefix='fad-e001-', dir=shared if use_ram else directory) as scratch:
        result = score_class(spec, rows, vision, language, out, Path(scratch))
    return result, {k:dict(v) for k,v in timer.items()}, gaps


def summarize_stage(directory, matrix, rows, jobs, *, early=None, selected=None):
    """Score one locked phase. The P2a reference is optional only outside P2b."""
    stage = next(iter(matrix.values()))['stage']
    results, timer, missing = {}, defaultdict(lambda: defaultdict(list)), {}
    def merge(spec, output):
        result, local, gaps = output
        category = spec['category']
        results[spec['dataset'], category] = result
        missing[category] = gaps
        for key, series in local.items():
            for arm, records in series.items():
                timer[key][arm].extend(records)

    if len(matrix) == 1:
        spec = next(iter(matrix.values()))
        merge(spec, _class_task(directory, spec, rows, jobs, early))
    else:
        # The only parallel work here is CPU scoring of isolated classes.
        with ProcessPoolExecutor(max_workers=3, initializer=os.nice, initargs=(10,)) as pool:
            tasks = []
            for spec in matrix.values():
                subset = {i: rows[i] for i in spec['cal'] + spec['queries']}
                tasks.append((spec, pool.submit(_class_task, directory, spec, subset, jobs, early)))
            for spec, task in tasks:
                merge(spec, task.result())
    timing = {key: {a: summarize_timing(recs) for a, recs in series.items()} for key, series in timer.items()}
    report = fold(stage, results, timing, selected)
    report['missing'] = missing
    if stage == 'P1':
        est = {}
        for cat, spec in matrix.items():
            measured = [x for f in jobs['quality-vision'][cat] for x in lines(f/'vision.jsonl')]
            elapsed = sum(r['seconds'] for r in measured)
            est[cat] = dict(p1_online_compute_s=elapsed, p1_n=len(spec['queries'])+len(spec['cal']),
                            p1_bytes=sum(f.stat().st_size for d in jobs['quality-vision'][cat] for f in d.glob('*.npz')),
                            peak_allocated=max(read(d/'done.json')['allocated'] for d in jobs['quality-vision'][cat]),
                            p1_exact_ap_s=sum(v['pixel_seconds'] for v in results[spec['dataset'],cat][0].values()))
        report['p1'] = est
    dump(directory / 'summary.json', report)
    return report


def probe_ap(spec, rows, folders, directory):
    """Exercise the real P2a development maps before dispatching full development."""
    from .metrics import group_counts
    from .stats import _bootstrap

    predictions, _ = collect(spec, folders, 'vision')
    key = Treatment('M').key(16)
    _, queries = scored(rows, spec, predictions, key)
    assignments = group_counts(queries)['assignments']
    groups = sorted(assignments)
    weights = _bootstrap(groups, assignments, spec['dataset'], spec['category'], 2000)
    start = time.monotonic()
    with pixel_ap(pixel_entries(queries, predictions, key), directory, bootstrap=True,
                  max_bytes=24*1024**3) as result:
        middle = time.monotonic()
        ap = result.weighted_ap(weights, groups)
        if not np.isfinite(ap).all():
            raise ValueError('Incomplete pre-development AP bootstrap')
        return dict(category=spec['category'], treatment=key, groups=len(groups), draws=len(ap),
                    sort_s=middle-start, resampling_s=time.monotonic()-middle, **result.compact())
