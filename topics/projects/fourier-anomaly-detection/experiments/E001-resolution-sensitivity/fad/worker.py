"""One worker per GPU process. Workers only see assigned records, never GT masks."""
from collections import defaultdict
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from .assets import MODEL, dump, sha
from .data import load_rgb
from .devices import exclusive
from .model import Language, Vision, match
from .protocol import Treatment


def peak():
    return {'allocated': torch.cuda.max_memory_allocated(), 'reserved': torch.cuda.max_memory_reserved()}


def synchronized():
    torch.cuda.synchronize()
    return time.perf_counter()


def append(path, value):
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, allow_nan=False, separators=(',', ':')) + '\n')


def retry_oom(call, out, context, optional=False):
    for attempt in (1, 2):
        try:
            return call()
        except torch.cuda.OutOfMemoryError:
            append(out / 'oom.jsonl', dict(**context, attempt=attempt, **peak(), traceback=traceback.format_exc()))
            if attempt == 2:
                if optional:
                    return None
                raise
        gc.collect()
        torch.cuda.empty_cache()


def vision_quality(model, spec, rows, ids, out):
    cases = defaultdict(list)
    for case in spec['cases']:
        cases[case['arm']].append(Treatment(**case))
    refs = {}
    for arm, matching in cases.items():
        # Encode each reference once when possible. Only the M bank survives across scales.
        needed = {(c.role, c.reference) for c in matching}
        refs = {key: value for key, value in refs.items() if key in needed or key == ('ref', 'M')}
        optional = arm in ('Half', 'N')
        for role, scale in sorted(needed):
            if (role, scale) in refs:
                continue
            support = rows[spec['refs'][role]]
            ref = retry_oom(lambda: model.encode(load_rgb(support), scale, spec['layers']), out,
                            dict(id=support['id'], arm=scale, step='reference'), optional=scale == 'N')
            refs[role, scale] = ref
            del ref
        for i, image_id in enumerate(ids):
            if not i % 32:
                exclusive(os.environ['CUDA_VISIBLE_DEVICES'])
            rgb = load_rgb(rows[image_id])

            def predict():
                query = model.encode(rgb, arm, spec['layers'])
                return [(c, match(query, refs[c.role, c.reference])) for c in matching
                        if refs[c.role, c.reference] is not None]

            start = synchronized()
            results = retry_oom(predict, out, dict(id=image_id, arm=arm, step='query'), optional)
            elapsed = synchronized() - start
            if results is None:
                # P0 validated one constant native size per category. Do not force repeated OOMs.
                append(out/'oom.jsonl', dict(arm=arm, attempt=2, step='same_shape_skipped',
                                              after=image_id, skipped_ids=ids[i+1:]))
                break
            arrays = {}
            scores = {}
            for case, readings in results:
                for layer, (grid, score, maximum) in readings.items():
                    key = case.key(layer)
                    arrays[key] = grid
                    scores[key] = [score, maximum]
            name = f'{arm}-{i:05d}.npz'
            np.savez(out / name, **arrays)
            append(out / 'vision.jsonl', dict(id=image_id, arm=arm, scores=scores, file=name,
                                             sha256=sha(out / name), seconds=elapsed))


def language_quality(model, spec, rows, ids, out):
    reference = load_rgb(rows[spec['refs']['ref']])
    for arm in spec['language']:
        dump(out / f'positions-{arm}.json', model.precheck(load_rgb(rows[ids[0]]), reference, arm))
        for i, image_id in enumerate(ids):
            if not i % 32:
                exclusive(os.environ['CUDA_VISIBLE_DEVICES'])
            rgb = load_rgb(rows[image_id])
            start = synchronized()
            first = retry_oom(lambda: model.first(rgb, reference, arm), out,
                              dict(id=image_id, arm=arm, step='first'))
            answer = retry_oom(lambda: model.generate(rgb, reference, arm), out,
                               dict(id=image_id, arm=arm, step='generate'))
            if any(first[k] != answer[k] for k in ('prompt_tokens', 'reference_rows', 'query_rows')):
                raise ValueError('Language first/generation geometry differs')
            append(out / 'language.jsonl', dict(id=image_id, arm=arm, **first, text=answer['text'],
                                                 token_ids=answer['token_ids'], answer=answer['prediction'],
                                                 seconds=synchronized()-start))


def probe(model, spec, rows, out):
    """Largest dev board, multi-layer match and language position validation before full dev."""
    rgb = load_rgb(rows[spec['queries'][0]])
    ref = load_rgb(rows[spec['refs']['ref']])
    if isinstance(model, Vision):
        def native():
            r = model.encode(ref, 'N', spec['layers'])
            query = model.encode(rgb, 'N', spec['layers'])
            return {str(k): list(v[0].shape) for k, v in match(query, r).items()}
        results = retry_oom(native, out, dict(id=spec['queries'][0], arm='N', step='largest'), optional=True)
        dump(out / 'largest.json', dict(grids=results, **peak()))
    else:
        check = model.precheck(rgb, ref, 'H')
        model.first(rgb, ref, 'H')
        model.generate(rgb, ref, 'H')
        dump(out / 'positions.json', check)


def main(path):
    import ctypes
    import signal

    # Linux prctl(PR_SET_PDEATHSIG) also covers an abruptly killed launcher.
    if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != int(os.environ['FAD_PARENT_PID']):
        raise RuntimeError('Orphaned worker or unavailable parent-death protection')
    task = json.loads(path.read_bytes())
    card = task['card']
    exclusive(card['uuid'])
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != card['name']:
        raise RuntimeError('Incorrect placement')
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    start = synchronized()
    cls = Vision if task['mode'] == 'vision' else Language
    model = cls(MODEL)
    from .sdpa import check_attention, enable_batch_axis
    count = enable_batch_axis(model.tower if cls is Vision else model.model.visual)
    cold = synchronized() - start
    dump(path.parent/'attention.json', dict(blocks=count, **check_attention('cuda')))
    for work in task['work']:
        spec, rows, ids = work['spec'], work['rows'], work['ids']
        out = path.parent / spec['category']
        out.mkdir()
        exclusive(card['uuid'])
        torch.cuda.reset_peak_memory_stats()
        begin = synchronized()
        if task['kind'] == 'quality':
            fn = vision_quality if task['mode'] == 'vision' else language_quality
            fn(model, spec, rows, ids, out)
        elif task['kind'] == 'probe':
            probe(model, spec, rows, out)
        else:
            from .timing import benchmark
            benchmark(model, task, spec, rows, out, cold)
        elapsed = synchronized() - begin
        exclusive(card['uuid'])
        dump(out / 'done.json', dict(card=card, pid=os.getpid(), ids=ids, seconds=elapsed,
                                     cold_seconds=cold, **peak()))
        print(task['kind'], task['mode'], spec['category'], len(ids), elapsed, peak(), flush=True)


if __name__ == '__main__':
    try:
        main(Path(sys.argv[1]))
    except Exception:
        if torch.cuda.is_initialized():
            print('Worker failure, bytes:', peak(), file=sys.stderr)
        raise
