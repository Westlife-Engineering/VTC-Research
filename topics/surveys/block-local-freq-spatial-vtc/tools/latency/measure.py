"""Measure one budget on one exclusive GPU and resume from accepted items."""
import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback

import torch
from PIL import Image

from adapters import Bifocal, S2Prune, wrap


def dump(path, record):
    partial = path.with_suffix('.tmp')
    partial.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    partial.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def disable_profilers():
    """Fail closed if the timing process attempts to start a PyTorch profiler."""
    def forbidden(*args, **kwargs):
        raise RuntimeError('Use a separate process for profiling and timing')

    torch.profiler.profile = forbidden
    torch.autograd.profiler.profile = forbidden


def sync_time():
    torch.cuda.synchronize()
    return time.perf_counter_ns()


class Trace:
    def __init__(self, mode):
        self.mode = mode

    def reset(self):
        self.points = {}
        self.spans = {}
        self.inside = set()
        self.forwards = 0

    @contextmanager
    def span(self, label):
        start = sync_time()
        self.inside.add(label)
        try:
            yield
        finally:
            self.spans[label] = start, sync_time()
            self.inside.remove(label)

    def named(self, stack, obj, attr, label, first=False, unless_inside=None):
        def measure(original, args, kwargs):
            if (first and label in self.spans) or unless_inside in self.inside:
                return original(*args, **kwargs)
            with self.span(label):
                return original(*args, **kwargs)

        wrap(stack, obj, attr, measure)

    def first_span(self, stack, obj, attr, label):
        self.named(stack, obj, attr, label, first=True)

    def edge_start(self, stack, obj, attr):
        self.first_start(stack, obj, attr, 'vision_start')

    def first_start(self, stack, obj, attr, name):
        def mark(original, args, kwargs):
            if name not in self.points:
                self.points[name] = sync_time()
            return original(*args, **kwargs)

        wrap(stack, obj, attr, mark)

    def first_end(self, stack, obj, attr):
        def mark(original, args, kwargs):
            result = original(*args, **kwargs)
            if 'first_logits' not in self.points:
                self.points['first_logits'] = sync_time()
            return result

        wrap(stack, obj, attr, mark)

    def decode_start(self, stack, obj, attr, skip=1):
        def mark(original, args, kwargs):
            if self.forwards == skip:
                self.points['decode_start'] = sync_time()
            self.forwards += 1
            return original(*args, **kwargs)

        wrap(stack, obj, attr, mark)

    def result(self, start, end, length):
        result = {'wall_ms': (end - start) / 1e6}
        if self.mode in ('continuous', 'segments'):
            result['continuous_ms'] = (self.points['first_logits'] - self.points['vision_start']) / 1e6
        if self.mode in ('multi-prefill', 'segments'):
            a, b = self.spans['prefill']
            result['prefill_ms'] = (b - a) / 1e6
        if self.mode != 'segments':
            return result
        if 'preprocess' not in self.spans:
            self.spans['preprocess'] = start, self.points['vision_start']
        if 'layer1_start' in self.points:
            self.spans['pruning'] = self.spans['layer0'][1], self.points['layer1_start']
        if length > 1:
            self.spans['decode'] = self.points['decode_start'], end
            result['tpot_ms'] = (end - self.points['decode_start']) / (length - 1) / 1e6
        edges = sorted({start, end, *(v for pair in self.spans.values() for v in pair)})
        exclusive = {key: 0.0 for key in self.spans}
        exclusive['unattributed'] = 0.0
        for left, right in zip(edges, edges[1:]):
            candidates = [(b - a, label) for label, (a, b) in self.spans.items() if a <= left and right <= b]
            label = min(candidates)[1] if candidates else 'unattributed'
            exclusive[label] += (right - left) / 1e6
        result['segments_ms'] = exclusive
        result['segment_sum_ms'] = sum(exclusive.values())
        result['attributed_ms'] = result['segment_sum_ms'] - exclusive['unattributed']
        return result


def load_sample(folder, row):
    image_file = folder / row['image_file']
    assert sha(image_file) == row['sha256']
    with Image.open(image_file) as image:
        converted = image.convert('RGB')
    assert list(converted.size) == row['image_size']
    return row, converted


def peak():
    return dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved())


def verified_outputs(destination, signature):
    done = destination / 'done.json'
    if not done.is_file():
        return None
    record = json.loads(done.read_text())
    evidence = Path(record['evidence'])
    if record['signature'] != signature or not evidence.is_file() or sha(evidence) != record['sha256']:
        raise RuntimeError(f'Invalid reuse signature or evidence: {done}')
    return record


def request(adapter, image_sample, length, trace, mode):
    trace.reset()
    start_wall = time.time_ns()
    start = sync_time()
    output = adapter.run(*image_sample, length, trace=trace if mode == 'segments' else None)
    end = sync_time()
    end_wall = time.time_ns()
    tokens = adapter.tokens(output)
    assert len(tokens) == length, (length, tokens)
    result = trace.result(start, end, length)
    return dict(sample_id=image_sample[0]['id'], output_ids=tokens, text_tokens=adapter.text_length(),
                start_unix_ns=start_wall, end_unix_ns=end_wall, **result)


def summary(values):
    sequence = sorted(values)
    return {'mean': statistics.fmean(values), 'median': statistics.median(values),
            'p90': sequence[math.ceil(.9 * len(sequence)) - 1]}


def fixed(adapter, selected, mode, length, journal):
    trace = Trace(mode)
    with ExitStack() as stack:
        if mode != 'clean':
            adapter.instrument(stack, trace)
        rows = []
        warmup = []
        for index in range(120):
            row = request(adapter, selected, length, trace, mode)
            journal(mode, index, row)
            if index < 20:
                warmup.append(row)
            else:
                rows.append(row)
        assert all(row['output_ids'] == rows[0]['output_ids'] for row in warmup + rows)
    metrics = {key: summary([row[key] for row in rows]) for key in rows[0] if key.endswith('_ms')
               and key != 'segments_ms'}
    for key in metrics:
        metrics[key]['blocks_25_median'] = [statistics.median(row[key] for row in rows[i:i + 25])
                                            for i in range(0, 100, 25)]
    if mode == 'segments':
        metrics['segments_ms'] = {name: summary([row['segments_ms'][name] for row in rows])
                                  for name in rows[0]['segments_ms']}
    return dict(warmup=warmup, rows=rows, metrics=metrics)


def multi(adapter, inputs, journal):
    series = {}
    for mode in ('clean', 'multi-prefill'):
        trace = Trace(mode)
        with ExitStack() as stack:
            if mode != 'clean':
                adapter.instrument(stack, trace)
            series[mode] = []
            for index, sample in enumerate(inputs):
                row = request(adapter, sample, 1, trace, mode)
                journal(mode, index, row)
                series[mode].append(row)
    rows, warmup = [], []
    for index, (sample, clean, measured) in enumerate(zip(inputs, series['clean'], series['multi-prefill'])):
        assert clean['sample_id'] == measured['sample_id'] and clean['output_ids'] == measured['output_ids']
        row = {'sample_id': clean['sample_id'], 'clean': clean, 'measured': measured,
               'answer': adapter.decode(clean['output_ids'])}
        row['score'] = adapter.score(sample[0], row['answer'])
        (warmup if index < 10 else rows).append(row)
    assert len(rows) == 100 and len({r['sample_id'] for r in rows}) == 100
    return dict(warmup=warmup, rows=rows, metrics={
        'ttft_ms': summary([row['clean']['wall_ms'] for row in rows]),
        'prefill_ms': summary([row['measured']['prefill_ms'] for row in rows]),
    })


def probe(adapter, input_sample):
    details = adapter.run(*input_sample, 1, probe=True)
    assert details['logits_finite'] and details['kv_devices'] == ['cuda:0']
    # Record the SDPA dispatch from an untimed CPU-operator trace. GPU kernels
    # are never profiled during a formal item.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
        output = adapter.run(*input_sample, 1)
    details['attention_operators'] = sorted({
        event.key for event in profiler.key_averages() if 'attention' in event.key
    })
    assert adapter.tokens(output) == details['generated_ids']
    torch.cuda.reset_peak_memory_stats()
    longer = adapter.tokens(adapter.run(*input_sample, 64))
    torch.cuda.synchronize()
    assert len(longer) == 64 and details['generated_ids'] == longer[:1]
    return dict(details, length64_ids=longer, length64_peak=peak())


def save(args, adapter, folder, manifest, destination, signature, mode, length):
    if verified_outputs(destination, signature):
        print(f'reuse {mode}/{length}', flush=True)
        return
    started = time.time_ns()
    attempt = destination / f'attempt-{started}'
    attempt.mkdir(parents=True)
    print(f'start {mode}/{length} {attempt}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    def journal(stream, series, index, row):
        stream.write(json.dumps(dict(series=series, index=index, **row), allow_nan=False) + '\n')

    try:
        if mode == 'probe':
            result = probe(adapter, load_sample(folder, manifest['rows'][10]))
        else:
            with (attempt / 'raw-events.jsonl').open('w', buffering=1) as stream:
                def record(series, index, row):
                    journal(stream, series, index, row)

                if mode == 'multi':
                    inputs = [load_sample(folder, row) for row in manifest['rows']]
                    result = multi(adapter, inputs, record)
                else:
                    result = fixed(adapter, load_sample(folder, manifest['rows'][10]), mode, length, record)
    except BaseException as error:
        dump(attempt / 'error.json', dict(error=repr(error), traceback=traceback.format_exc(),
                                         peak=peak(), start_unix_ns=started, end_unix_ns=time.time_ns()))
        raise
    result.update(peak=peak(), pid=os.getpid(), start_unix_ns=started, end_unix_ns=time.time_ns(),
                  method=args.method, budget=args.budget, gpu_index=args.index,
                  gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], mode=mode, length=length)
    raw = attempt / 'result.json'
    dump(raw, result)
    dump(destination / 'done.json', dict(signature=signature, evidence=str(raw), sha256=sha(raw)))
    print(f'finished {mode}/{length} {result.get("metrics", {})}', flush=True)


def prepare(args):
    # GPU-free validation shares the upstream import paths with the GPU runner.
    if args.method == 'bifocal':
        from bifocal.models.llava_bifocal import LlavaBifocal
        from adapters import textvqa_prompt
        from transformers.models.llama.modeling_llama import BIFOCAL_PATCH
        assert BIFOCAL_PATCH and LlavaBifocal
        prompt, options = textvqa_prompt()
        assert prompt({'question': 'test OCR?'}, options) == (
            'Test ocr?\nAnswer the question using a single word or phrase.')
    else:
        from adapters import load_fixed_qwen
        from s2prune.data import default_instruction
        assert default_instruction('POPE') == 'Answer yes or no only.'
        assert callable(load_fixed_qwen(args.root / 's2-latency-qwen.py').greedy_decode)
    print(f'{args.method}: CPU imports and upstream entry points passed', flush=True)


def main(args):
    if args.phase == 'cpu':
        prepare(args)
        return
    if args.phase == 'formal':
        disable_profilers()
    assert torch.cuda.device_count() == 1
    assert '3090' in torch.cuda.get_device_name(0)
    torch.manual_seed(42)
    folder = args.root / f'{args.method}-samples'
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    base = args.root / args.method / str(args.budget)
    items = [('probe', 64)] if args.phase == 'probe' else [
        ('multi', 1), ('continuous', 1), ('clean', 1), ('segments', 1),
        ('clean', 16), ('segments', 16), ('clean', 64), ('segments', 64)]
    source_dir = Path(__file__).resolve().parent
    fingerprint = [sha(manifest_path), sha(args.root / 'data/verified.json'),
                   sha(source_dir / 'measure.py'), sha(source_dir / 'adapters.py'),
                   sha(args.root / 's2-latency-qwen.py') if args.method == 's2prune' else None,
                   sha(args.root / f'{args.method}.freeze'),
                   sha(args.root / 'first-round-assets-verified.json'),
                   *[sha(args.root / f'{repo}{suffix}')
                     for repo in (('S2Prune',) if args.method == 's2prune' else ('Bifocal', 'LLaVA', 'lmms-eval'))
                     for suffix in ('.revision', '.diff')],
                   os.environ['CUDA_VISIBLE_DEVICES'], args.backend]
    if args.backend != 'default':
        base = base / args.backend
    signatures = [(mode, length, [args.method, args.budget, mode, length, *fingerprint])
                  for mode, length in items]
    if all(verified_outputs(base / f'{mode}-{length}', signature) for mode, length, signature in signatures):
        print('all items verified')
        return
    print(f'loading {args.method} {args.budget}, {torch.__version__}, {torch.version.cuda}, '
          f'{os.environ["CUDA_VISIBLE_DEVICES"]}, CPU affinity {sorted(os.sched_getaffinity(0))}', flush=True)
    try:
        adapter = (Bifocal(args.budget) if args.method == 'bifocal' else
                   S2Prune(args.budget, args.root / 's2-latency-qwen.py',
                           'eager' if args.backend == 'default' else args.backend))
        with torch.inference_mode():
            for mode, length, signature in signatures:
                save(args, adapter, folder, manifest, base / f'{mode}-{length}', signature, mode, length)
    except torch.cuda.OutOfMemoryError as error:
        base.mkdir(parents=True, exist_ok=True)
        dump(base / f'oom-{time.time_ns()}.json',
             dict(error=repr(error), traceback=traceback.format_exc(), peak=peak(), signature=fingerprint))
        raise SystemExit(88)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('method', choices=('bifocal', 's2prune'))
    parser.add_argument('budget', type=int)
    parser.add_argument('phase', choices=('probe', 'formal', 'cpu'))
    parser.add_argument('--index', type=int)
    parser.add_argument('--backend', choices=('default', 'sdpa'), default='default')
    main(parser.parse_args())
