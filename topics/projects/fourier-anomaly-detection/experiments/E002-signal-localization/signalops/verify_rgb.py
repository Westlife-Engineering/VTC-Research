"""Backend check for the confirmed comparison, without labels, thresholds or re-scoring.

This deliberately uses full complex SciPy FFTs and a separate interpolator.
It does not replace the locked CUDA outputs. Compare both M methods over all
queries from each disjoint pool, including normal and larger-defect images.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import fft, ndimage

from .provenance import ROOT, checked, read, sha, write, t0, elapsed, new_id
from .windows import cpu_select

METHODS = ('Q01', 'Q11')


def generate(y):
    dx = ndimage.sobel(y, axis=1, mode='mirror')
    dy = ndimage.sobel(y, axis=0, mode='mirror')
    yield 'Q01', np.hypot(dx, dy)/np.float32(12**.5)
    relative = y-y[0, 0]
    centered = relative-relative.mean()
    spectrum = fft.fft2(np.pad(centered, 32, mode='reflect'), norm='ortho', workers=1)
    magnitude = np.abs(spectrum)
    unit = np.divide(spectrum, magnitude, where=magnitude>1e-6, out=np.zeros_like(spectrum))
    wave = fft.ifft2(unit, norm='ortho', workers=1).real[32:-32, 32:-32]
    yield 'Q11', ndimage.gaussian_filter(wave**2, sigma=2, truncate=3, mode='mirror')


def reference(item):
    uid, size, pairs = item
    image = Image.fromarray(np.load(ROOT/'rgb'/(uid+'.npy'), allow_pickle=False))
    rgb = np.asarray(image.resize(tuple(size), Image.Resampling.BICUBIC), dtype=np.float32)/255
    y = 0.299*rgb[..., 0]+0.587*rgb[..., 1]+0.114*rgb[..., 2]
    result = {}
    for name, signal in generate(y):
        assert signal.dtype == np.float32 and signal.shape == tuple(reversed(size))
        k = (signal.size+999)//1000
        score = float(np.partition(signal.ravel(), -k)[-k:].mean())
        predicted = pairs[name]
        target = float(predicted['score'])
        zoom = (image.height/signal.shape[0], image.width/signal.shape[1])
        full = ndimage.zoom(signal, zoom, order=1, mode='nearest', grid_mode=True, prefilter=False)
        assert full.shape == (image.height, image.width)
        w = cpu_select(full, uid)[0]
        g, = [v for v in predicted['windows'] if v[:2] == [10, 10]]
        result[name] = dict(abs_error=abs(score-target), rel_error=abs(score-target)/max(target, 1e-12),
                            same_first=(w[2:4]==g[2:4]), same_both=(w[2:7]==g[2:7]),
                            max_density_delta=max(abs(w[i]-g[i]) for i in (7, 8)))
    return uid, result


def inputs(stage):
    folder = ROOT/'stages'/stage
    accepted = read(folder/'accepted.json')
    assert accepted['status'] == 'passed'
    config = read(checked(folder/'quality-verified.json', accepted['quality']))
    jobs = {}
    for task, fingerprint in config['tasks'].items():
        directory = ROOT/'tasks'/task
        record = read(checked(directory/'accepted.json', fingerprint))
        attempt = directory/record['attempt']
        data = read(checked(attempt/'request.json', record['files']['request.json']))
        methods = set(data['methods']).intersection(METHODS)
        if data['arm'] != 'M' or not methods:
            continue
        path = checked(attempt/'pred.jsonl', record['files']['pred.jsonl'])
        rows = path.read_bytes().splitlines()[len(data['support']):]
        for key, line in zip(data['queries'], rows, strict=True):
            row = json.loads(line)
            uid = key['uid']
            assert row['uid'] == uid and key['effective'] == row['effective'] and not row['failed']
            _, size, pairs = jobs.setdefault(uid, (uid, data['size'], {}))
            assert size == data['size'] and methods.isdisjoint(pairs)
            for name in methods:
                pairs[name] = row['methods'][name]
    assert len(jobs) == accepted['metrics']['queries']
    assert all(set(item[2]) == set(METHODS) for item in jobs.values())
    return list(jobs.values())


def verify(workers):
    clock = t0()
    result = {}
    work = {s:inputs(s) for s in ('P2b', 'P3')}
    assert not {row[0] for row in work['P2b']} & {row[0] for row in work['P3']}
    label = new_id()
    output = ROOT/'audits'/'backend'/label
    output.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for stage, jobs in work.items():
            rows = dict(pool.map(reference, jobs, chunksize=2))
            raw = output/f'{stage}.json'
            write(raw, rows)
            summary = dict(n=len(rows), file_sha256=sha(raw), acceptance=sha(ROOT/'stages'/stage/'accepted.json'))
            for m in METHODS:
                summaries = [v[m] for v in rows.values()]
                summary[m] = {k: max(r[k] for r in summaries) for k in ('abs_error','rel_error','max_density_delta')}
                summary[m].update({k: sum(r[k] for r in summaries) for k in ('same_first','same_both')})
            result[stage] = summary
            print(stage, summary, flush=True)
    report = dict(time=elapsed(clock), code=sha(Path(__file__)), workers=workers, stages=result)
    write(output/'report.json', report)
    print('backend check', output/'report.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    verify(parser.parse_args().workers)
