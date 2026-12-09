"""Run bounded gpu41 parity, latency repeat, length scan and SDPA diagnostics."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import random
import time
import traceback

import torch

from adapters import Bifocal, S2Prune, cache_tensors, wrap
from measure import (Trace, disable_profilers, dump, fixed, load_sample, multi, peak, request,
                     sha, summary, sync_time, verified_outputs)


def timed(operation):
    start = sync_time()
    result = operation()
    return result, (sync_time() - start) / 1e6


def profile(operation, trace_path=None):
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities, record_shapes=True) as trace:
        operation()
        torch.cuda.synchronize()
    if trace_path is not None:
        trace.export_chrome_trace(str(trace_path))
    ops = {}
    for event in trace.key_averages():
        if event.key in ('aten::mm', 'aten::matmul', 'aten::bmm', 'aten::_softmax') or 'attention' in event.key:
            duration = getattr(event, 'device_time_total', None)
            if duration is None:
                duration = event.cuda_time_total
            ops[event.key] = {'calls': event.count, 'device_us': duration}
    kernels = Counter()
    scopes = {}
    for event in trace.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels[event.name] += event.time_range.elapsed_us()
        if event.name.startswith('vtc:'):
            children = list(event.cpu_children)
            counts = Counter()
            while children:
                child = children.pop()
                if child.name in ('aten::bmm', 'aten::_softmax') or 'attention' in child.name:
                    counts[child.name] += 1
                children.extend(child.cpu_children)
            scopes[event.name] = dict(counts)
    return {'operators': ops, 'kernel_us': dict(kernels.most_common()), 'scopes': scopes}


def cache_parity(left, right):
    pairs = list(zip(cache_tensors(left), cache_tensors(right), strict=True))
    assert len(pairs) == 28
    return [
        [float((a.float() - b.float()).abs().max()) for a, b in zip(ours, stock, strict=True)]
        for ours, stock in pairs
    ]


def qwen_parity(adapter, folder, manifest):
    rows = []
    # Span the timed slice and include its fixed request, question 11.
    for index in [10, *(10 + i * 99 // 14 for i in range(1, 15))]:
        sample, image = load_sample(folder, manifest['rows'][index])
        prompt = adapter.format_prompt(sample, 'POPE', adapter.instruction)
        vision = {}

        def capture(original, args, kwargs):
            pixels, grid = args
            vision.update(pixel_values=pixels, image_grid_thw=grid)
            return original(*args, **kwargs)

        with ExitStack() as hooks:
            wrap(hooks, adapter.tower, 'forward', capture)
            prepared = adapter.qwen.prepare_input(adapter.model, adapter.processor, prompt, image)

        def manual():
            return adapter.qwen.s2prune_prefill(adapter.model, prepared, 576)

        def native():
            return adapter.decoder(inputs_embeds=prepared.input_embeds, position_ids=prepared.position_ids,
                                   attention_mask=prepared.attention_mask, use_cache=True, return_dict=True)

        ours = manual()
        hidden = adapter.decoder.norm(ours.hidden_states)
        stock = native()
        stock_end_to_end = adapter.model(input_ids=prepared.input_ids, attention_mask=prepared.attention_mask,
                                         use_cache=True, return_dict=True, **vision)
        logits = adapter.model.lm_head(hidden)
        expected = adapter.model.lm_head(stock.last_hidden_state)
        kv = cache_parity(ours.cache, stock.past_key_values)
        kv_full = cache_parity(ours.cache, stock_end_to_end.past_key_values)
        row = dict(sample_id=sample['id'], sequence_length=ours.full_sequence_length,
                   hidden_max_abs=float((hidden.float() - stock.last_hidden_state.float()).abs().max()),
                   decoder_logits_max_abs=float((logits.float() - expected.float()).abs().max()),
                   full_model_logits_max_abs=float((logits.float() - stock_end_to_end.logits.float()).abs().max()),
                   first_token=int(logits[:, -1].argmax()), native_first_token=int(stock_end_to_end.logits[:, -1].argmax()),
                   decoder_kv_max_abs_per_layer=kv, full_model_kv_max_abs_per_layer=kv_full)
        del ours, hidden, stock, stock_end_to_end, logits, expected

        def manual_with_norm():
            result = manual()
            return adapter.decoder.norm(result.hidden_states), result.cache

        arms = {'release_boundary': manual, 'manual_with_norm': manual_with_norm, 'native_decoder': native}
        row['times_ms'] = {name: [] for name in arms}
        for step in range(8):
            order = list(arms)
            random.Random(42 + index * 8 + step).shuffle(order)
            for name in order:
                _, duration = timed(arms[name])
                if step >= 3:
                    row['times_ms'][name].append(duration)
        rows.append(row)
    return {'rows': rows, 'metrics': {arm: summary([value for row in rows for value in row['times_ms'][arm]])
                                     for arm in rows[0]['times_ms']}}


def bifocal_scan(adapter, selected, attempt, activity):
    captured = {}

    def capture(original, args, kwargs):
        captured['embeddings'] = kwargs['inputs_embeds']
        mask = kwargs['attention_mask']
        assert mask is None or bool(mask.all()), mask
        return original(*args, **kwargs)

    with ExitStack() as hooks:
        wrap(hooks, adapter.decoder, 'forward', capture)
        adapter.run(*selected, 1)
    source = captured['embeddings']
    lengths = [632, 636, 639, 640, 641, 642, 644, 648, 656]
    assert source.shape[1] == 576 + adapter.text_length()
    assert int((adapter.input_ids == adapter.image_index).nonzero()[0, 1]) + 576 < 632
    embeddings = {}
    for length in lengths:
        suffix = source[:, -1:].expand(-1, max(0, length - source.shape[1]), -1)
        embeddings[length] = torch.cat((source[:, :length], suffix), 1).contiguous()

    def forward(length):
        return adapter.decoder(inputs_embeds=embeddings[length], use_cache=True, return_dict=True)

    result = dict(source_tokens=source.shape[1])
    if activity == 'profile':
        for length in (640, 641):
            for _ in range(3):
                forward(length)
        result['profiles'] = {length: profile(lambda: forward(length), attempt / f'len-{length}-trace.json')
                              for length in (640, 641)}
    else:
        rows = {length: [] for length in lengths}
        for step in range(32):
            order = lengths.copy()
            random.Random(642 + step).shuffle(order)
            for length in order:
                _, duration = timed(lambda: forward(length))
                if step >= 8:
                    rows[length].append(duration)
        result.update(rows_ms=rows, metrics={length: summary(values) for length, values in rows.items()})
    return result


def bifocal_projections(adapter, activity):
    layer = adapter.decoder.layers[0]
    tests = {'q_projection': layer.self_attn.q_proj, 'gate_projection': layer.mlp.gate_proj,
             'down_projection': layer.mlp.down_proj}
    results = {}
    for name, projection in tests.items():
        weight = projection.weight
        local = {length: torch.ones((1, length, projection.in_features), device=weight.device, dtype=weight.dtype)
                 for length in (640, 641)}
        if activity == 'profile':
            for length, inputs in local.items():
                for _ in range(10):
                    projection(inputs)
            results[name] = {length: profile(lambda: projection(inputs)) for length, inputs in local.items()}
        else:
            rows = {length: [] for length in local}
            for step in range(50):
                for length in (local if step % 2 == 0 else reversed(local)):
                    _, duration = timed(lambda: projection(local[length]))
                    if step >= 10:
                        rows[length].append(duration)
            results[name] = {length: dict(rows_ms=values, metrics=summary(values)) for length, values in rows.items()}
    return dict(isolated_projections=results)


def bifocal_dispatch(adapter, selected, attempt):
    def scoped(name):
        def run(original, args, kwargs):
            with torch.profiler.record_function(f'vtc:{name}'):
                return original(*args, **kwargs)
        return run

    adapter.run(*selected, 1)
    with ExitStack() as hooks:
        wrap(hooks, adapter.tower, 'forward', scoped('clip'))
        for index in (0, 15, 16, 31):
            wrap(hooks, adapter.decoder.layers[index], 'forward', scoped(f'decoder-{index}'))
        return dict(profile=profile(lambda: adapter.run(*selected, 1), attempt / 'first-token-trace.json'))


def qwen_dispatch(adapter, selected):
    probe = adapter.run(*selected, 1, probe=True)
    sample, image = selected
    prompt = adapter.format_prompt(sample, 'POPE', adapter.instruction)
    prepared = adapter.qwen.prepare_input(adapter.model, adapter.processor, prompt, image)
    return dict(probe=probe, decoder_profile=profile(
        lambda: adapter.qwen.s2prune_prefill(adapter.model, prepared, adapter.budget, adapter.grid)))


def qwen_profiler_effect(adapter, selected, expose):
    """An explicit before/after assay. Its latencies never enter the formal tables."""
    result = {}
    selected_ids = None
    for phase in ('before', 'after'):
        if phase == 'after':
            if expose:
                qwen_dispatch(adapter, selected)
            else:
                # The historical profile arm also ran one validity probe and prepared one request.
                adapter.run(*selected, 1, probe=True)
                sample, image = selected
                prompt = adapter.format_prompt(sample, 'POPE', adapter.instruction)
                prepared = adapter.qwen.prepare_input(adapter.model, adapter.processor, prompt, image)
                adapter.qwen.s2prune_prefill(adapter.model, prepared, adapter.budget, adapter.grid)
                torch.cuda.synchronize()
        trace = Trace('multi-prefill')
        with ExitStack() as hooks:
            adapter.instrument(hooks, trace)
            rows = [request(adapter, selected, 1, trace, 'multi-prefill') for _ in range(18)]
        if selected_ids is None:
            selected_ids = rows[0]['output_ids']
        assert all(row['output_ids'] == selected_ids for row in rows)
        result[phase] = dict(rows=rows[6:], warmup=rows[:6],
                             metrics=summary([row['prefill_ms'] for row in rows[6:]]))
    return dict(exposed=expose, phases=result)


def execute(args, attempt):
    source = args.root / 'original'
    folder = source / f'{args.method}-samples'
    manifest = json.loads((folder / 'manifest.json').read_text())
    selected = load_sample(folder, manifest['rows'][10])
    adapter = (Bifocal(args.budget) if args.method == 'bifocal' else
               S2Prune(args.budget, source / 's2-latency-qwen.py', backend=args.backend))
    if args.case == 'parity':
        return qwen_parity(adapter, folder, manifest)
    if args.case == 'length-scan':
        return bifocal_scan(adapter, selected, attempt, args.activity)
    if args.case == 'projections':
        return bifocal_projections(adapter, args.activity)
    if args.case == 'profiler-effect':
        return qwen_profiler_effect(adapter, selected, args.activity == 'exposed')
    if args.activity == 'profile':
        return (qwen_dispatch(adapter, selected) if args.case == 'crossed-backend'
                else bifocal_dispatch(adapter, selected, attempt))
    probe = adapter.run(*selected, 1, probe=True) if args.case == 'crossed-backend' else None
    with (attempt / 'raw-events.jsonl').open('w', buffering=1) as stream:
        def journal(series, index, row):
            stream.write(json.dumps(dict(series=series, index=index, **row), allow_nan=False) + '\n')

        data = multi(adapter, [load_sample(folder, row) for row in manifest['rows']], journal)
        if args.case == 'repeat':
            data['fixed_clean_1'] = fixed(adapter, selected, 'clean', 1, journal)
        else:
            data['probe'] = probe
    return data


def main(args):
    if args.activity in ('timing', 'control'):
        disable_profilers()
    assert torch.cuda.device_count() == 1 and '3090' in torch.cuda.get_device_name(0)
    torch.manual_seed(42)
    source = args.root / 'original'
    folder = source / f'{args.method}-samples'
    signature = [args.case, args.activity, args.method, args.budget, args.backend, sha(folder / 'manifest.json'),
                 sha(Path(__file__)), sha(Path(__file__).with_name('measure.py')),
                 sha(Path(__file__).with_name('adapters.py')), sha(source / f'{args.method}.freeze'),
                 os.environ['CUDA_VISIBLE_DEVICES']]
    dest = args.root / args.lane / str(args.budget) / f'{args.case}-{args.backend}-{args.activity}'
    if verified_outputs(dest, signature):
        print('reuse', dest, flush=True)
        return
    started = time.time_ns()
    attempt = dest / f'attempt-{started}'
    attempt.mkdir(parents=True)
    print('start', attempt, flush=True)
    try:
        with torch.inference_mode():
            data = execute(args, attempt)
    except BaseException:
        (attempt / 'error.txt').write_text(traceback.format_exc())
        raise
    data.update(start_unix_ns=started, end_unix_ns=time.time_ns(), gpu_index=args.card,
                gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], pid=os.getpid(), budget=args.budget,
                method=args.method, backend=args.backend, case=args.case, activity=args.activity, peak=peak(),
                sample_manifest=str(folder / 'manifest.json'))
    evidence = attempt / 'result.json'
    dump(evidence, data)
    dump(dest / 'done.json', dict(signature=signature, evidence=str(evidence), sha256=sha(evidence)))
    print('finished', dest, data.get('metrics', {}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('lane', choices=['bifocal', 's2prune'])
    parser.add_argument('method', choices=['bifocal', 's2prune'])
    parser.add_argument('card', type=int, choices=[4, 5])
    parser.add_argument('budget', type=int)
    parser.add_argument('case', choices=['parity', 'length-scan', 'projections', 'repeat',
                                         'crossed-backend', 'profiler-effect'])
    parser.add_argument('--backend', choices=['eager', 'sdpa'])
    parser.add_argument('--activity', choices=['timing', 'profile', 'control', 'exposed'], required=True)
    args = parser.parse_args()
    args.backend = args.backend or ('sdpa' if args.method == 'bifocal' else 'eager')
    expected = {'control', 'exposed'} if args.case == 'profiler-effect' else {'timing', 'profile'}
    if args.case == 'parity':
        expected = {'timing'}
    if args.activity not in expected:
        parser.error(f'{args.case} accepts {sorted(expected)}')
    main(args)
