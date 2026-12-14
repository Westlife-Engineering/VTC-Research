"""Cross-check full, early and late physical deletion using independent reference paths."""

from __future__ import annotations
from dataclasses import replace
from types import SimpleNamespace
import torch
from transformers.cache_utils import DynamicCache
from s2prune import qwen as q
from shared.engine import *


def pairs(c):
    return list(zip(c.key_cache, c.value_cache, strict=True))


def difference(a, b):
    return float((a.float() - b.float()).abs().max())


def compare(a, b, logits, ref):
    kv = sum(
        torch.equal(ka, kb) and torch.equal(va, vb)
        for (ka, va), (kb, vb) in zip(pairs(a), pairs(b), strict=True)
    )
    return dict(
        equal_kv_layers=kv,
        max_logit_diff=difference(logits, ref),
        first=int(logits.argmax()),
        ref=int(ref.argmax()),
    )


def logits(model, h):
    return model.lm_head(model.model.norm(h))[0, -1]


def fixed_reference(engine, p, ids, depth):
    """Rebuild prompt KV from unpruned early blocks. No calls into the gather adapter."""
    model = engine.model
    mask = p.input_ids[0] == model.config.image_token_id
    positions = mask.nonzero().flatten()
    keep = ~mask
    keep[positions[ids]] = True
    orig = p.input_embeds
    pos = p.position_ids
    if not depth:
        code = model(
            inputs_embeds=orig[:, keep],
            position_ids=pos[:, :, keep],
            attention_mask=p.attention_mask[:, keep],
            use_cache=True,
            return_dict=True,
        )
        return code.past_key_values, code.logits[0, -1].clone(), None
    # Use the original full causal path to obtain the prefixes, then rebuild
    # a new cache via tensor slicing, without reusing the method's mutated cache.
    lm = model.model
    stock = lm(
        inputs_embeds=orig,
        position_ids=pos,
        attention_mask=p.attention_mask,
        output_hidden_states=True,
        use_cache=True,
        return_dict=True,
    )
    dense = stock.past_key_values
    cache = DynamicCache()
    for i, (k, v) in enumerate(pairs(dense)[:depth]):
        cache.update(k[:, :, keep, :], v[:, :, keep, :], i)
    hidden = stock.hidden_states[depth][:, keep, :]
    aligned = pos[:, :, keep]
    rotary = lm.rotary_emb(hidden, aligned)
    length = hidden.shape[1]
    physical = torch.arange(length, device=hidden.device)
    causal = lm._update_causal_mask(p.attention_mask[:, keep], hidden, physical, None, False)
    for i in range(depth, len(lm.layers)):
        hidden = lm.layers[i](
            hidden,
            attention_mask=causal,
            position_ids=aligned,
            past_key_value=cache,
            use_cache=True,
            cache_position=physical,
            position_embeddings=rotary,
        )[0]
    return cache, logits(model, hidden).clone(), dense.key_cache[0][:, :, keep, :]


def teacher(engine, f, reference, hyp, ref):
    """Eight forced positions, identical suffix. Inputs-embed vs input-id step."""
    model = engine.model
    end = int(f.position_ids[0, 0, -1])
    seq = engine.tok.encode("00111323", add_special_tokens=False)
    assert len(seq) == 8
    delta = []
    mask = f.attention_mask
    for j, t in enumerate(seq):
        tok = torch.tensor([t], device=model.device)
        hyp, mask = force_next(model, f, tok, j, mask, end)
        length = f.pruned_sequence_length + j
        alt = model(
            input_ids=tok.view(1, 1),
            past_key_values=reference,
            attention_mask=torch.ones((1, length + 1), device=model.device, dtype=torch.long),
            position_ids=torch.full((3, 1, 1), end + j + 1, device=model.device, dtype=torch.long),
            cache_position=torch.arange(length, length + 1, device=model.device),
            use_cache=True,
            return_dict=True,
        )
        ref = alt.logits[0, -1]
        delta.append(difference(hyp, ref))
        assert int(hyp.argmax()) == int(ref.argmax()) and torch.isfinite(hyp).all()
    return delta


@torch.inference_mode()
def check(engine, s, im, label, full_check=True):
    arm = spec(label)
    p, m, pv = engine.prepare(s, im, arm, store_pixels=True)
    f, info = engine.prefill(s, p, arm)
    model = engine.model
    score = logits(model, f.hidden_states)
    ids = info["selected"]
    if arm.k == arm.n:
        official = model(
            input_ids=p.input_ids,
            attention_mask=p.attention_mask,
            pixel_values=pv,
            image_grid_thw=p.image_grid_thw,
            use_cache=True,
            return_dict=True,
        )
        cache = official.past_key_values
        ref = official.logits[0, -1].clone()
        del official
    else:
        cache, ref, prefix = fixed_reference(engine, p, ids, arm.depth)
        if prefix is not None:
            assert torch.equal(prefix, f.cache.key_cache[0])
    outcome = compare(f.cache, cache, score, ref)
    if label in ("C", "C64", "C128"):
        newids, _ = rt.erc_route(info["erc"], im, groupkey(s), arm.k, arm.grid, "C")
        assert torch.equal(newids.sort().values, ids)
        outcome["erc_selector_same"] = True
    if full_check:
        outcome["teacher_diffs"] = teacher(engine, f, cache, score, ref)
        assert max(outcome["teacher_diffs"]) == 0, outcome
    assert outcome["equal_kv_layers"] == engine.layers and outcome["max_logit_diff"] == 0, outcome
    del cache, ref, f
    fresh, inf = engine.prefill(s, p, arm)
    result = engine.decode(fresh, s)
    # Real greedy trajectory through EOS, or the author's task-specific stop.
    cache, first, _ = fixed_reference(engine, p, ids, arm.depth)
    tail = int(p.position_ids[0, 0, -1])
    real = []
    for j in range(len(result["generated_ids"])):
        token = first.argmax()
        real.append(int(token))
        if j + 1 == len(result["generated_ids"]):
            break
        length = fresh.pruned_sequence_length + j
        fb = model(
            input_ids=token.view(1, 1),
            past_key_values=cache,
            attention_mask=torch.ones((1, length + 1), device=model.device, dtype=torch.long),
            position_ids=torch.full((3, 1, 1), tail + 1 + j, device=model.device, dtype=torch.long),
            cache_position=torch.arange(length, length + 1, device=model.device),
            use_cache=True,
            return_dict=True,
        )
        first = fb.logits[0, -1]
    assert real == result["generated_ids"]
    if s["source"] in ("MMBench", "TextVQA", "POPE") and arm.mode in ("D", "C") and arm.n == 576:
        orig = q.s2prune_prefill(model, p, arm.k, arm.grid or None)
        text, nt = q.greedy_decode(model, engine.tok, orig, p.eos_token_id, 1024, s["source"])
        assert (text, nt) == (result["raw"], result["nt"]), (text, nt, result)
        outcome["release_greedy_same"] = True
    if label == "D":
        # Every full-budget bypass must also avoid sorting, aggregation or positional compression.
        for other in ("U", "Q", "V", "N", "B", "C", "FastV", "LD"):
            bypass = replace(spec(other), k=576, depth=0)
            no_op, _ = engine.prefill(s, p, bypass)
            assert torch.equal(logits(model, no_op.hidden_states), score)
        outcome["bypasses"] = 8
    return dict(
        id=s["id"],
        source=s["source"],
        scale=engine.scale,
        arm=label,
        actual_ids=real,
        layer_lengths=inf["layer_lengths"],
        kv_shape=inf["kv_shape"],
        input_hash=m["input_hash"],
        max_allocated=torch.cuda.max_memory_allocated(),
        **outcome,
    )
