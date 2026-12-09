"""Separate the Qwen vision and decoder backend effects on one fixed POPE input."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import random
import time
from types import MethodType

import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLAttention, Qwen2_5_VLVisionAttention,
)

from adapters import S2Prune
from followup import profile, timed
from measure import disable_profilers, dump, load_sample, sha, summary, verified_outputs


@contextmanager
def eager(modules, function):
    with ExitStack() as hooks:
        for module in modules:
            assert 'forward' not in vars(module)
            if function is Qwen2_5_VLVisionAttention.forward:
                assert not hasattr(module, 'head_dim')
                module.head_dim = module.qkv.out_features // (3 * module.num_heads)
                hooks.callback(delattr, module, 'head_dim')
            module.forward = MethodType(function, module)
            hooks.callback(delattr, module, 'forward')
        yield


def run(folder, attempt, activity):
    original = folder / '../original'
    samples = original / 's2prune-samples'
    row, image = load_sample(samples, json.loads((samples / 'manifest.json').read_text())['rows'][10])
    adapter = S2Prune(64, original / 's2-latency-qwen.py', 'sdpa')
    qwen = adapter.qwen
    prompt = adapter.format_prompt(row, 'POPE', adapter.instruction)

    def prepare():
        return qwen.prepare_input(adapter.model, adapter.processor, prompt, image)

    inputs = {'sdpa': prepare()}
    with eager([block.attn for block in adapter.tower.blocks], Qwen2_5_VLVisionAttention.forward):
        inputs['eager'] = prepare()
    assert torch.equal(inputs['eager'].input_ids, inputs['sdpa'].input_ids)
    assert torch.equal(inputs['eager'].position_ids, inputs['sdpa'].position_ids)

    def prefill(vision, decoder, budget):
        if decoder == 'eager':
            with eager([layer.self_attn for layer in adapter.decoder.layers], Qwen2_5_VLAttention.forward):
                return qwen.s2prune_prefill(adapter.model, inputs[vision], budget, None if budget == 576 else 5)
        return qwen.s2prune_prefill(adapter.model, inputs[vision], budget, None if budget == 576 else 5)

    conditions = [(vision, decoder, budget) for vision in inputs for decoder in inputs for budget in (576, 64)]
    measures = {condition: [] for condition in conditions}
    if activity == 'timing':
        for step in range(20):
            random.Random(899 + step).shuffle(conditions)
            for condition in conditions:
                # Backend switching is outside the timed section.
                vision, decoder, budget = condition
                with ExitStack() as hooks:
                    if decoder == 'eager':
                        hooks.enter_context(eager([layer.self_attn for layer in adapter.decoder.layers],
                                                  Qwen2_5_VLAttention.forward))
                    _, duration = timed(lambda: qwen.s2prune_prefill(
                        adapter.model, inputs[vision], budget, None if budget == 576 else 5))
                if step >= 5:
                    measures[condition].append(duration)

    records = {}
    for condition in sorted(conditions):
        result = prefill(*condition)
        logits = adapter.model.lm_head(adapter.decoder.norm(result.hidden_states))[:, -1]
        selected = (result.selection.selected_indices.tolist() if result.selection is not None else list(range(576)))
        del result
        name = '/'.join(map(str, condition))
        record = dict(token=int(logits.argmax()), selected=selected)
        if activity == 'timing':
            record.update(rows_ms=measures[condition], metrics=summary(measures[condition]))
        else:
            record['profile'] = profile(lambda: prefill(*condition), attempt / f'{name.replace("/", "-")}-trace.json')
        records[name] = record
    return dict(sample_id=row['id'], arms=records,
                vision_embeddings_max_abs=float((inputs['eager'].input_embeds.float() -
                                                  inputs['sdpa'].input_embeds.float()).abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--activity', choices=['timing', 'profile'], required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.activity == 'timing':
        disable_profilers()
    torch.manual_seed(42)
    assert torch.cuda.device_count() == 1 and '3090' in torch.cuda.get_device_name(0)
    started = time.time_ns()
    dest = root / 's2prune/576' / f'backend-factorial-{args.activity}'
    signature = [args.activity, sha(Path(__file__)), sha(Path(__file__).with_name('followup.py')),
                 os.environ['CUDA_VISIBLE_DEVICES']]
    if verified_outputs(dest, signature):
        return
    attempt = dest / f'attempt-{started}'
    attempt.mkdir(parents=True)
    with torch.inference_mode():
        data = run(root, attempt, args.activity)
    data.update(start_unix_ns=started, end_unix_ns=time.time_ns(), gpu_index=5,
                gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], pid=os.getpid(), activity=args.activity)
    raw = attempt / 'result.json'
    dump(raw, data)
    dump(dest / 'done.json', dict(signature=signature, evidence=str(raw), sha256=sha(raw)))
    print(dest, flush=True)


if __name__ == '__main__':
    main()
