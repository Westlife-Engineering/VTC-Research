"""Matched RGB-to-host clocks. Segmented synchronization and profiling are separate jobs."""
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch

from .assets import dump
from .data import load_rgb
from .devices import exclusive
from .geometry import geometry
from .model import match
from .worker import append, peak, retry_oom, synchronized


def summarize_timing(records):
    if not records:
        raise ValueError('Empty measurements')
    times = [r['seconds'] for r in records]
    if min(times) <= 0 or not np.isfinite(times).all():
        raise ValueError('Nonpositive or nonfinite latency')
    p50, p95 = np.percentile(times, [50, 95])
    length = [r['generated_tokens'] for r in records if 'generated_tokens' in r]
    result = dict(n=len(times), p50=float(p50), p95=float(p95), images_per_s=len(times)/sum(times),
                  rows=float(np.mean([r['rows'] for r in records])),
                  allocated=max(r['allocated'] for r in records), reserved=max(r['reserved'] for r in records))
    if length:
        result.update(mean_generated_tokens=sum(length)/len(length), generated_tokens_per_s=sum(length)/sum(times))
    return result


def order(arms):
    return [list(arms), list(reversed(arms))] * 2


def benchmark(model, task, spec, rows, out, cold):
    mode, kind = task['mode'], task['kind']
    uid = task['card']['uuid']
    prepared, reads = {}, {}
    for image_id in [spec['refs']['ref'], *spec['timed']]:
        t0 = perf_counter()
        prepared[image_id] = load_rgb(rows[image_id])
        reads[image_id] = perf_counter() - t0
    support = prepared[spec['refs']['ref']]
    bank = None
    build = None
    if mode == 'vision':
        start = synchronized()
        bank = model.encode(support, 'M', [16])
        build = synchronized() - start
        arms = list(dict.fromkeys(c['arm'] for c in spec['cases'] if c['reference'] == 'M' and c['role'] == 'ref'))
    else:
        arms = spec['language']

    def call(rgb, arm, stage=None):
        if mode == 'vision':
            q = model.encode(rgb, arm, [16], stage=stage)
            return match(q, bank, return_grids=False, stage=stage)[16][1]
        return getattr(model, mode)(rgb, support, arm, stage=stage)

    warm = prepared[spec['timed'][0]]
    successful = []
    for arm in arms:
        exclusive(uid)

        def warmup():
            for _ in range(5):
                call(warm, arm)
            torch.cuda.synchronize()
            return True

        if retry_oom(warmup, out, dict(arm=arm, step='warmup'), optional=arm in ('Half', 'N')):
            successful.append(arm)
    summary = dict(mode=mode, cold_after_import_s=cold, reference_build_s=build,
                   read_decode_verify_s=reads, uuid=uid, warmup=5, arms=successful)
    incomplete = set()
    if kind == 'profile':
        def profile_one(arm):
            segments = defaultdict(float)

            @contextmanager
            def stage(label):
                begin = synchronized()
                yield
                segments[label] += synchronized() - begin

            call(warm, arm, stage)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                call(warm, arm)
                torch.cuda.synchronize()
            events = [e for e in prof.key_averages() if any(
                token in e.key.lower() for token in ('attention', 'flash', 'fmha', 'cutlass', 'sdp'))]
            dump(out / f'profile-{arm}.json', dict(id=spec['timed'][0], segments_s=segments,
                 kernels=[dict(name=e.key, calls=e.count) for e in events]))
            if not any('_scaled_dot_product_' in e.key for e in events):
                raise RuntimeError('Could not identify the actual SDPA dispatch')
            return True

        for arm in successful:
            exclusive(uid)
            if not retry_oom(lambda: profile_one(arm), out, dict(arm=arm, step='profile'), arm in ('N','Half')):
                incomplete.add(arm)
    elif kind == 'timing':
        series = defaultdict(list)
        for repetition, sequence in enumerate(order(successful)):
            for arm in sequence:
                if arm in incomplete:
                    continue
                exclusive(uid)
                for image_id in spec['timed']:
                    rgb = prepared[image_id]
                    torch.cuda.reset_peak_memory_stats()
                    def measured():
                        start = synchronized()
                        value = call(rgb, arm)
                        return value, synchronized() - start

                    reading = retry_oom(measured, out, dict(id=image_id, arm=arm, step='timing',
                                                          repetition=repetition), arm in ('N','Half'))
                    if reading is None:
                        incomplete.add(arm)
                        series.pop(arm, None)
                        break
                    value, seconds = reading
                    rec = dict(id=image_id, arm=arm, mode=mode, repetition=repetition,
                               rows=geometry(*rgb.size, arm).rows, seconds=seconds, **peak())
                    if mode == 'vision':
                        rec['score'] = value
                    else:
                        rec.update(prompt_tokens=value['prompt_tokens'], reference_rows=value['reference_rows'])
                        if mode == 'first':
                            rec['margin'] = value['margin']
                        else:
                            rec.update(generated_tokens=len(value['token_ids']), token_ids=value['token_ids'])
                    series[arm].append(rec)
                    append(out / 'times.jsonl', rec)
                exclusive(uid)
        summary['stats'] = {arm: summarize_timing(recs) for arm, recs in series.items()}
        if mode == 'vision':
            for entry in summary['stats'].values():
                entry['p50_plus_build_per_query_s'] = {str(n): entry['p50']+build/n for n in (1, 10, 100)}
    else:
        raise ValueError(kind)
    summary['arms'] = [arm for arm in successful if arm not in incomplete]
    summary['missing'] = sorted(set(arms) - set(summary['arms']))
    dump(out / 'timing.json', summary)
