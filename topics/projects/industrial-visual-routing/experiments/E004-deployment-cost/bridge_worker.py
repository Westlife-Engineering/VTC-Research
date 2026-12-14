"""Untimed controls. Keep the original tower intact. No process executes more than one LM variant."""

from __future__ import annotations
import copy
import sys
from dataclasses import replace
from pathlib import Path

import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VLVisionAttention,
    Qwen2_5_VLVisionSdpaAttention,
)
from shared import worker
from shared.specs import spec, load, digest, R
from shared.engine import q, tensor_hash, pixels, state
from shared.parity import logits, compare


def other_vision(engine):
    """A separate set of instance objects with the exact same checkpoint weights."""
    v = engine.model.visual
    alt = copy.deepcopy(v)
    for block in alt.blocks:
        a = block.attn
        cls = {
            Qwen2_5_VLVisionAttention: Qwen2_5_VLVisionSdpaAttention,
            Qwen2_5_VLVisionSdpaAttention: Qwen2_5_VLVisionAttention,
        }[type(a)]
        new = cls(a.qkv.in_features, num_heads=a.num_heads).to(a.qkv.weight)
        new.load_state_dict(a.state_dict(), strict=True)
        block.attn = new.eval()
    assert all(type(x.attn) != type(y.attn) for x, y in zip(v.blocks, alt.blocks, strict=True))
    base = v.state_dict()
    test = alt.state_dict()
    assert base.keys() == test.keys()
    assert all(
        torch.equal(w, test[k]) and (not w.numel() or w.data_ptr() != test[k].data_ptr())
        for k, w in base.items()
    )
    print("tower pair", type(v.blocks[0].attn).__name__, type(alt.blocks[0].attn).__name__, flush=True)
    return alt.eval()


def native(engine, s, p, pv, reference, score, mask, explicit):
    """Raw Transformers forward, capturing inputs, first block mask and unnormalized final state."""
    size = p.input_ids.shape[-1]
    args = dict(
        input_ids=p.input_ids,
        pixel_values=pv,
        image_grid_thw=p.image_grid_thw,
        attention_mask=mask if explicit else p.attention_mask,
        use_cache=True,
        return_dict=True,
        cache_position=torch.arange(size, device=p.input_ids.device),
    )
    if explicit:
        args["position_ids"] = p.position_ids
    implicit = []
    hidden = []

    def enter_lm(module, values, kw):
        assert torch.equal(kw["position_ids"], p.position_ids)
        assert torch.equal(kw["inputs_embeds"], p.input_embeds)

    def inspect(module, values, kw):
        use = kw["attention_mask"]
        if use is None:
            assert not explicit and engine.model.config._attn_implementation == "sdpa"
        else:
            assert torch.equal(use, mask)
        implicit.append(use is None)

    def norm(module, values):
        hidden.append(values[0])

    handles = [
        engine.lm.register_forward_pre_hook(enter_lm, with_kwargs=True),
        engine.lm.layers[0].register_forward_pre_hook(inspect, with_kwargs=True),
        engine.lm.norm.register_forward_pre_hook(norm),
    ]
    try:
        out = engine.model(**args)
    finally:
        for h in handles:
            h.remove()
    assert len(implicit) == len(hidden) == 1
    candidate = state(hidden[0], p.attention_mask, p.position_ids, out.past_key_values, size)
    first = out.logits[0, -1].clone()
    del out
    assert torch.isfinite(first).all() and torch.equal(first, logits(engine.model, hidden[0]))
    obs = compare(candidate.cache, reference.cache, first, score)
    pred = engine.decode(candidate, s)
    obs.update(prediction=pred, implicit=implicit[0])
    return obs


def check(engine, s, p, pv):
    assert torch.all(p.attention_mask == 1)
    size = p.input_ids.size(1)
    mask = q._make_mask(engine.lm, p.input_embeds, p.attention_mask)["full_attention"]
    assert mask.shape == (1, 1, size, size) and mask.dtype == torch.bfloat16
    assert torch.equal(mask, torch.triu(torch.full_like(mask, torch.finfo(mask.dtype).min), diagonal=1))
    f, _ = engine.prefill(s, p, spec("D"))
    score = logits(engine.model, f.hidden_states)
    a = native(engine, s, p, pv, f, score, mask, True)
    b = native(engine, s, p, pv, f, score, mask, False)
    active = engine.decode(f, s)
    assert (
        a["max_logit_diff"] == 0 and a["equal_kv_layers"] == engine.layers and a["prediction"] == active
    )
    return dict(active=active, four=a, two=b, layers=engine.layers)


@torch.inference_mode()
def compute(engine, s, job):
    p, meta, pv = engine.prepare(s, pixels(s), spec("D"), store_pixels=True)
    row = dict(
        id=s["id"],
        arm="D",
        source=s["source"],
        split=s["split"],
        scale=engine.scale,
        sha=s["sha256"],
        group=s["group_id"],
        gold=s["gold"],
        mapping=meta,
        language=engine.model.config._attn_implementation,
    )
    if s["id"] in job["native"]:
        row["native"] = check(engine, s, p, pv)
    if job["cross"]:
        assert engine.scale == "7B" and s["source"] in ("TRODO", "KSDD2")
        if not hasattr(engine, "alternate"):
            engine.alternate = other_vision(engine)
        v = engine.alternate(pv, p.image_grid_thw).reshape_as(p.visual_tokens)
        assert v.dtype == p.visual_tokens.dtype == torch.bfloat16 and torch.isfinite(v).all()
        keep = p.input_ids[0] == engine.model.config.image_token_id
        h = p.input_embeds.clone()
        h[0, keep] = v
        assert torch.equal(h[0, ~keep], p.input_embeds[0, ~keep])
        cross = replace(p, input_embeds=h, visual_tokens=v)
        f, info = engine.prefill(s, cross, spec("D"))
        assert tensor_hash(p.position_ids) == info["position_hash"]
        assert info["selected"].tolist() == list(range(576))
        row.update(other_visual=tensor_hash(v), cross=engine.decode(f, s))
    return row


def calculate(engine, s, job, src):
    yield compute(engine, s, job)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    cfg = load(root / "config.json")
    assert cfg["kind"] == "backend_diagnostic" and cfg["worker"] == "bench.bridge_worker"
    policy = load(R / "inputs/drift-checks.json")["protocol"]
    assert policy["worker"] == digest(Path(__file__)) and policy["declaration"] == digest(
        Path(__file__).with_name("DRIFT.md")
    )
    # Reuse only the original ID, sharding, write and receipt machinery in this dedicated process.
    original = worker.calculate
    try:
        worker.calculate = calculate
        worker.main()
    finally:
        worker.calculate = original
