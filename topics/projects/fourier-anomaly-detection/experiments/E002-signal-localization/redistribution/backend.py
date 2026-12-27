"""CPU checks of sealed development packets. Never dispatch a GPU worker.

Use --ap ATTEMPT SCRATCH after the N Fabric Q01 pixel receipt is written,
before scratch deletion. Then --plan QUALITY_PLAN checks accepted packets.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import zlib

import numpy as np
from scipy import ndimage

from signalops.frontend import decoded, resize, rgb_hash
from signalops.pixels import sealed_predictions
from signalops.provenance import ROOT, checked, digest, elapsed, new_id, read, sha, t0, write
from signalops.verify_rgb import METHODS, generate
from signalops.windows import cpu_select, from_counts, grid
from .backend_ap import native_maps

SPOT = ('fabric', 'sheet_metal')
LIMITS = dict(score_atol=1e-6, score_rtol=1e-5, density_pixels=2, ap_atol=1e-12)


def inputs():
    from .prepare import identities
    meta = ROOT / 'meta'
    scope, pixels = read(meta/'pool.json'), read(meta/'pixels.json')
    receipt = read(meta/'prepared.json')
    assert digest(scope) == receipt['scope'] and digest(pixels) == receipt['decoded']
    source = identities()
    seen = set()
    for cat, spec in scope.items():
        for role, keys in [('cal', spec['cal']), ('dev', spec['queries'])]:
            for u in keys:
                row = source[u]
                assert u not in seen and row['category'] == cat and row['role'] == role
                assert row['rgb_sha256'] == pixels[u]['rgb']
                assert role == 'dev' or not row['label']
                seen.add(u)
    assert len(scope) == 7 and sum(len(s['cal']) for s in scope.values()) == 234
    assert len(seen) == 1160 and sum(source[u]['tiny'] for u in seen) == 388
    return scope, pixels, source


def packet(directory, cat, arm, op, scope, pixels):
    req, pred = sealed_predictions(directory)
    panel = read(directory/'pixel.json')
    assert panel['seal'] == sha(directory/'seal.json')
    spec = scope[cat]
    assert req['native'] == [spec['width'], spec['height']]
    assert req['arm'] == arm and req['op'] == op and not req['reference']
    assert op in req['methods'] and panel['n'] == len(spec['queries'])
    for role, keys in [('support', spec['cal']), ('queries', spec['queries'])]:
        assert [r['uid'] for r in req[role]] == keys
        for key in req[role]:
            image = pixels[key['uid']]
            shape = image['shapes'][arm]
            assert key['effective'] == shape['rgb'] and key['rgb'] == image['rgb']
            assert req['size'] == [shape['width'], shape['height']]
    return req, pred, panel


def audit_ap(directory, scratch):
    from fad.data import load_mask
    start = t0()
    target = directory / 'backend-ap.json'
    if target.exists():
        raise FileExistsError(target)
    scope, pixels, source = inputs()
    req, pred, panel = packet(directory, 'fabric', 'N', 'Q01', scope, pixels)
    assert req['native'] == req['size'] == [2448, 2048] and panel['n'] == 156
    queries = pred[len(req['support']):]
    cpu = native_maps(scratch/'Q01.f32', queries, source, load_mask, req['size'], 'Q01')
    for key in ('pixels', 'positive', 'gt', 'n'):
        assert cpu[key] == panel[key], key
    delta = abs(cpu['ap'] - panel['ap']['Q01'])
    result = dict(status='passed' if delta <= LIMITS['ap_atol'] else 'needs-review',
                  category='fabric', arm='N', method='Q01', cpu=cpu, gpu=panel['ap']['Q01'],
                  abs_error=delta, atol=LIMITS['ap_atol'], request=digest(req), seal=panel['seal'],
                  pixel=sha(directory/'pixel.json'), time=elapsed(start), command=sys.argv,
                  code=sha(__file__), ap_code=sha(Path(__file__).with_name('backend_ap.py')))
    write(target, result)
    print(target, result, flush=True)
    return result['status']


def reference(job):
    """Use the original separate SciPy FFTs, filters and center-aligned interpolator."""
    key, native, size, query = job
    image = decoded(key)
    assert list(image.size) == native
    scaled = resize(image, size)
    assert rgb_hash(scaled) == key['effective']
    rgb = np.asarray(scaled, dtype=np.float32) / 255
    y = .299*rgb[..., 0] + .587*rgb[..., 1] + .114*rgb[..., 2]
    result = {}
    for m, signal in generate(y):
        assert signal.dtype == np.float32 and signal.shape == tuple(size[::-1])
        k = (signal.size+999)//1000
        score = float(np.partition(signal.ravel(), -k)[-k:].mean())
        result[m] = dict(score=score)
        if query:
            zoom = (image.height/signal.shape[0], image.width/signal.shape[1])
            full = signal if size == native else ndimage.zoom(
                signal, zoom, order=1, mode='nearest', grid_mode=True, prefilter=False)
            assert full.shape == (image.height, image.width)
            result[m]['window'] = cpu_select(full, key['uid'])[0]
    return key['uid'], result


def tied_replay(stream, uid, native, entry, window):
    """Hold the sealed GPU counts fixed. Change only the tie key as a diagnostic."""
    if max(window[9:]) == 1:
        return False
    offset, length = entry['integrals']
    stream.seek(offset)
    packed = np.frombuffer(zlib.decompress(stream.read(length)), dtype='<i4')
    w, h = native
    end = 4 + 2*len(grid(w, h, 10)[0])
    counts = packed[4:end].reshape(-1, 2)
    def replay(key):
        return from_counts(key, w, h, 10, 10, int(packed[0]), int(packed[1]), counts)
    assert replay(uid) == window[2:]
    return replay(digest(['tie-diagnostic', uid]))[:5] != window[2:7]


def accepted(job, scope, pixels):
    c, a, m = job['cat'], job['arm'], job['op']
    parent = ROOT/'tasks'/job['task']
    proof = read(parent/'accepted.json')
    path = parent/proof['attempt']
    assert job['kind'] == proof['kind'] == 'quality' and read(path/'done.json') == proof
    assert proof['task'] == job['task']
    for filename in ('request.json', 'pred.jsonl', 'seal.json', 'pixel.json'):
        checked(path/filename, proof['files'][filename])
    req, pred, panel = packet(path, c, a, m, scope, pixels)
    assert digest(['quality', req]) == job['task'] and proof['request'] == digest(req)
    evidence = dict(task=job['task'], accepted=sha(parent/'accepted.json'))
    if (c, a, m) == ('fabric', 'N', 'Q01'):
        ap_path = path/'backend-ap.json'
        if 'backend-ap.json' in proof['files']:
            checked(ap_path, proof['files']['backend-ap.json'])
        ap = read(ap_path)
        assert ap['status'] == 'passed' and ap['request'] == digest(req)
        assert ap['pixel'] == sha(path/'pixel.json') and ap['seal'] == panel['seal']
        assert all(ap['cpu'][key] == panel[key] for key in ('gt', 'pixels', 'positive', 'n'))
        assert ap['gpu'] == panel['ap'][m] and abs(ap['gpu']-ap['cpu']['ap']) <= LIMITS['ap_atol']
        evidence.update(ap=ap, ap_sha256=sha(path/'backend-ap.json'))
    gpu = {}
    with (path/'grid.z').open('rb') as stream:
        for i, p in enumerate(pred):
            uid = p['uid']
            if i < len(req['support']):
                gpu[uid] = dict(score=p['scores'][m])
            else:
                row = p['methods'][m]
                window = row['windows'][0]
                assert window[:2] == [10, 10] and len(window) == 11
                gpu[uid] = dict(score=row['score'], window=window,
                                changed_key=tied_replay(stream, uid, req['native'], row, window))
    return req, gpu, evidence


def threshold(scores):
    n = len(scores)
    assert n >= 19 and all(math.isfinite(v) and v >= 0 for v in scores)
    return sorted(scores)[(95*(n+1)+99)//100-1]


def error(cpu, gpu):
    assert min(cpu, gpu) >= 0 and math.isfinite(cpu) and math.isfinite(gpu)
    delta = abs(cpu-gpu)
    return dict(abs_error=delta, rel_error=delta/max(gpu, 1e-12),
                within=delta <= LIMITS['score_atol'] + LIMITS['score_rtol']*gpu)


def comparison(cpu, gpu):
    out = error(cpu['score'], gpu['score'])
    if 'window' in cpu:
        a, b = cpu['window'], gpu['window']
        assert a[:2] == b[:2] == [10, 10] and a[6] == b[6]
        deltas = [abs(a[i]-b[i]) for i in (7, 8)]
        assert all(math.isfinite(d) for d in deltas)
        out.update(same_first=a[2:4] == b[2:4], same_both=a[2:7] == b[2:7],
                   density=deltas, density_pixels=max(deltas)*a[6]**2,
                   tied_cpu=max(a[9:]) > 1, tied_gpu=max(b[9:]) > 1,
                   tie_counts_changed=a[9:] != b[9:], changed_key=gpu['changed_key'])
    return dict(cpu=cpu, gpu=gpu, **out)


def coverage(mask, predictions):
    """Direct slicing in original coordinates, no scorer integrals."""
    labels, n = ndimage.label(mask, np.ones((3, 3), bool))
    areas = np.bincount(labels.ravel())[1:]
    assert n == len(areas) > 0
    for entry in predictions:
        x, y, xx, yy, s = entry['window'][2:7]
        assert max(abs(x-xx), abs(y-yy)) >= s
        def counts(i, j):
            tile = labels[j:j+s, i:i+s]
            assert tile.shape == (s, s)
            return np.bincount(tile.ravel(), minlength=n+1)[1:]
        pixels = counts(x, y) + counts(xx, yy)
        assert (pixels <= areas).all()
        entry.update(covered=(2*pixels >= areas).tolist(), miss=not pixels.any())
    return areas.tolist()


def moves(pairs):
    """Ordered off/on transition counts, with unchanged samples in the denominator."""
    table = dict(neither=0, gained=0, lost=0, both=0)
    keys = tuple(table)
    for a, b in pairs:
        table[keys[2*int(a)+int(b)]] += 1
    return table


def transitions(pairs):
    pairs = list(pairs)
    tiny = [(a, b) for a, b in pairs if 'covered' in a]
    return dict(opened=moves((a['opened'], b['opened']) for a, b in pairs),
                covered=moves(pair for a, b in tiny for pair in zip(a['covered'], b['covered'], strict=True)),
                gated=moves((x and a['opened'], y and b['opened']) for a, b in tiny
                            for x, y in zip(a['covered'], b['covered'], strict=True)),
                touching=moves((not a['miss'], not b['miss']) for a, b in tiny))


def evaluate(pool, source, spec, req, predictions):
    from fad.data import load_mask
    main = req['arm'] == 'M'
    uids = spec['queries']
    if not main:
        uids = [next(u for u in uids if not source[u]['label']),
                next(u for u in uids if source[u]['tiny'])]
    cal = spec['cal'] if main else []
    keys = {k['uid']: k for k in req['support']+req['queries']}
    jobs = [(keys[u], req['native'], req['size'], u in uids) for u in cal+uids]
    rows = {}
    for uid, cpu in pool.map(reference, jobs, chunksize=2):
        rows[uid] = {m:comparison(cpu[m], predictions[m][uid]) for m in METHODS}
    assert list(rows) == cal+uids
    cuts = {}
    if main:
        for m in METHODS:
            t = {engine:threshold([rows[u][m][engine]['score'] for u in cal]) for engine in ('cpu', 'gpu')}
            cuts[m] = dict(n=len(cal), order=(95*(len(cal)+1)+99)//100, **t, **error(**t))
            for u in uids:
                for engine, cut in t.items():
                    row = rows[u][m][engine]
                    row['opened'] = row['score'] > cut
        for u in uids:
            if source[u]['tiny']:
                entries = [rows[u][m][e] for m in METHODS for e in ('cpu', 'gpu')]
                rows[u]['areas'] = coverage(load_mask(source[u]), entries)
    return dict(cal=[rows[u] for u in cal], queries=[rows[u] for u in uids], cuts=cuts,
                cal_uids=cal, query_uids=uids, native=req['native'], size=req['size'])


def summarize(groups, main):
    cal = [r for g in groups for r in g['cal']]
    queries = [r for g in groups for r in g['queries']]
    result = dict(cal=len(cal), queries=len(queries))
    ok = True
    for m in METHODS:
        q = [r[m] for r in queries]
        density = [d for r in q for d in r['density']]
        summary = {k:sum(r[k] for r in q) for k in (
            'same_first', 'same_both', 'tied_cpu', 'tied_gpu', 'tie_counts_changed', 'changed_key')}
        summary.update(max_density_delta=max(density), max_density_pixels=max(r['density_pixels'] for r in q),
                       density_quantiles=dict(zip(('p50', 'p95', 'p99'), np.quantile(density, [.5,.95,.99]).tolist())),
                       changed_density=sum(d != 0 for d in density),
                       swapped_with_tie=sum(not r['same_both'] and (r['tied_gpu'] or r['tied_cpu']) for r in q))
        for role, rows in [('queries', q), ('cal', [r[m] for r in cal])]:
            if rows:
                summary[role] = dict(abs_error=max(r['abs_error'] for r in rows),
                                     rel_error=max(r['rel_error'] for r in rows),
                                     outside=sum(not r['within'] for r in rows))
                ok &= not summary[role]['outside']
        ok &= (summary['same_both'] == len(q) and
               summary['max_density_pixels'] <= LIMITS['density_pixels'] + 1e-9)
        if main:
            delta = transitions((r['cpu'], r['gpu']) for r in q)
            summary['cpu_to_gpu'] = delta
            ok &= all(t['gained'] == t['lost'] == 0 for t in delta.values())
            ok &= all(g['cuts'][m]['within'] for g in groups)
        result[m] = summary
    if main:
        assert len(cal) == 234 and len(queries) == 926
        assert sum('areas' in r for r in queries) == 388 and sum(len(r.get('areas', [])) for r in queries) == 784
        pair = {e:transitions((r['Q01'][e], r['Q11'][e]) for r in queries) for e in ('cpu','gpu')}
        ok &= pair['cpu'] == pair['gpu']
        result['Q01_to_Q11'] = pair
    result['passed'] = ok
    return result


def verify(plan, workers):
    clock = t0()
    scope, pixels, source = inputs()
    plan_sha = sha(plan)
    todo = {(c, a, m) for a in 'MLHN' for c in (scope if a == 'M' else SPOT) for m in METHODS}
    jobs = {}
    for job in read(plan):
        key = job['cat'], job['arm'], job['op']
        if key in todo:
            assert key not in jobs
            jobs[key] = job
    assert jobs.keys() == todo, todo - jobs.keys()
    out = ROOT/'audits'/'backend'/new_id()
    out.mkdir(exist_ok=False, parents=True)
    print('CPU audit', out, flush=True)
    details, results, tasks = {}, {}, {}
    protocols = set()
    with ProcessPoolExecutor(workers) as pool:
        for arm in 'MLHN':
            groups = details[arm] = {}
            for cat in (scope if arm == 'M' else SPOT):
                gpu = {}
                for m in METHODS:
                    req, gpu[m], evidence = accepted(jobs[cat, arm, m], scope, pixels)
                    tasks[evidence['task']] = evidence
                    protocols.add(req['protocol'])
                    if 'ap' in evidence:
                        results['fabric_ap'] = evidence['ap']
                groups[cat] = evaluate(pool, source, scope[cat], req, gpu)
                print('verified inputs', arm, cat, flush=True)
            results[arm] = summarize(list(groups.values()), arm == 'M')
    assert len(tasks) == len(todo) and len(protocols) == 1
    checked(plan, plan_sha)
    results['thresholds'] = {c:v['cuts'] for c,v in details['M'].items()}
    status = 'passed' if all(results[a]['passed'] for a in 'MLHN') else 'needs-review'
    write(out/'details.json', dict(groups=details, tasks=tasks))
    report = dict(status=status, limits=LIMITS, command=sys.argv, time=elapsed(clock), workers=workers,
                  code=sha(__file__), plan=plan_sha, prepared=sha(ROOT/'meta/prepared.json'),
                  protocol=protocols.pop(), details=sha(out/'details.json'), **results)
    write(out/'report.json', report)
    print('backend check', status, out/'report.json', flush=True)
    return status


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('checks require assertions')
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--plan', type=Path)
    mode.add_argument('--ap', nargs=2, type=Path, metavar=('ATTEMPT', 'SCRATCH'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    verdict = audit_ap(*args.ap) if args.ap else verify(args.plan, args.workers)
    sys.exit(0 if verdict == 'passed' else 1)
