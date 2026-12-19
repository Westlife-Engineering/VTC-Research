"""FastV (ECCV 2024) on the sealed engine.

The attention that the last prompt token pays to each visual row at language-model layer K
decides which rows survive. Layers K onward see only the survivors, at their original M-RoPE
positions, and the readout is E007's. Qwen2.5-VL enters the language model with merged rows, so
the paper's pooling over the 2 x 2 merge grid has nothing left to pool.

Written from the paper and its description of the reference implementation; not checked against
the official repository. A check shard adds two checks to every record: with every row kept the
split forward equals the library readout, and the attention used here agrees with the attention
weights the library itself returns for that layer.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_multimodal_rotary_pos_emb, repeat_kv

from .common import ANSWER, budget, check_image, stable_top  # noqa: F401  (also puts E007 on the path)
from e007.vision import keep_positions, masked_forward
from .sweep import header

LAYER = 2  # FastV's default: layers 0 and 1 see every row


def projections(attn, h, rot):
    """Query, key and value of one attention module after the rotary embedding."""
    shape = (1, h.shape[1], -1, attn.head_dim)
    query = attn.q_proj(h).view(shape).transpose(1, 2)
    key = attn.k_proj(h).view(shape).transpose(1, 2)
    value = attn.v_proj(h).view(shape).transpose(1, 2)
    query, key = apply_multimodal_rotary_pos_emb(query, key, rot[0], rot[1], attn.rope_scaling["mrope_section"])
    return query, repeat_kv(key, attn.num_key_value_groups), repeat_kv(value, attn.num_key_value_groups)


@torch.inference_mode()
def prefix(engine, prep, layer=LAYER):
    """Hidden states entering ``layer``, and the last token's attention there (mean over heads),
    in the operation order of the library's eager attention."""
    q, lm = engine.q, engine.lm
    h = masked_forward(q, lm, prep["input_embeds"], prep["position_ids"], prep["attention_mask"],
                       q._new_dynamic_cache(lm.config), 0, layer)
    attn = lm.layers[layer].self_attn
    query, key, _ = projections(attn, lm.layers[layer].input_layernorm(h), lm.rotary_emb(h, prep["position_ids"]))
    logits = (query[:, :, -1:] @ key.transpose(2, 3)) / math.sqrt(attn.head_dim)
    return h, torch.softmax(logits.squeeze(2).float(), dim=-1)[0].mean(0)


@torch.inference_mode()
def read_from(engine, prep, h, layer, cells):
    """Continue from ``layer`` with only ``cells`` (raster ids) of the visual rows; None keeps all."""
    q, lm, model = engine.q, engine.lm, engine.model
    keep = keep_positions(prep["input_ids"], model, None if cells is None else
                          torch.as_tensor(np.sort(cells), dtype=torch.long, device=engine.device))
    h = h.index_select(1, keep)
    h = masked_forward(q, lm, h, prep["position_ids"].index_select(2, keep),
                       prep["attention_mask"].index_select(1, keep), q._new_dynamic_cache(lm.config), layer, engine.layers)
    first = model.lm_head(lm.norm(h))[0, -1]
    assert torch.isfinite(first).all()
    lp = torch.log_softmax(first.float(), dim=-1)
    return dict(yes=float(lp[ANSWER[0]]), no=float(lp[ANSWER[1]]), length=int(keep.numel()))


@torch.inference_mode()
def checks(engine, prep, h, layer, attention):
    """(1) With every row kept, the split forward equals the library readout. (2) The last token's
    attention used for the selection agrees with what the library returns for the same layer when
    asked for attention weights (its SDPA attention then takes the eager path)."""
    q, lm = engine.q, engine.lm
    mine = read_from(engine, prep, h, layer, None)
    full = engine.readout(prep, None)
    rot = lm.rotary_emb(h, prep["position_ids"])
    mask = q._layer_attention_mask(lm, q._make_mask(lm, h, prep["attention_mask"]), layer)
    outputs = lm.layers[layer](h, attention_mask=mask, position_embeddings=rot, position_ids=None,
                               past_key_value=q._new_dynamic_cache(lm.config), use_cache=True,
                               cache_position=torch.arange(h.shape[1], device=h.device), output_attentions=True)
    weights = outputs[1]
    assert weights is not None and weights.shape[0] == 1 and weights.shape[2] == h.shape[1], "no attention weights"
    library = weights[0, :, -1].float().mean(0)
    visual = torch.nonzero(prep["input_ids"][0] == engine.model.config.image_token_id).flatten()
    a = attention.index_select(0, visual).cpu().numpy()
    b = library.index_select(0, visual).cpu().numpy()
    k = len(a) // 12
    return dict(
        keep_all_parity=dict(yes=[full["yes"], mine["yes"]], no=[full["no"], mine["no"]],
                             equal=full["yes"] == mine["yes"] and full["no"] == mine["no"]),
        attention=dict(length=int(h.shape[1]), max_abs_diff=float(np.abs(a - b).max()),
                       cosine=float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))),
                       top_1_equal=bool(a.argmax() == b.argmax()), visual_mass=[float(a.sum()), float(b.sum())],
                       top_1_of_12_overlap=float(len(set(a.argsort()[-k:].tolist()) & set(b.argsort()[-k:].tolist())) / k)),
    )


def measure(engine, sample, cfg, shard):
    ratios = shard["ratios"]
    layer = shard.get("layer", LAYER)
    torch.cuda.synchronize()
    began = time.perf_counter()
    image = check_image(sample)
    prep = engine.prepare(sample, image, resize=cfg.get("resize"), max_pixels=cfg.get("max_pixels"),
                          verify=bool(cfg.get("verify")))
    image.close()
    torch.cuda.synchronize()
    seconds = dict(vision=time.perf_counter() - began)
    t = time.perf_counter()
    h, attention = prefix(engine, prep, layer)
    torch.cuda.synchronize()
    seconds["prefix"] = time.perf_counter() - t
    mapping = prep["mapping"]
    n = mapping["n"]
    visual = torch.nonzero(prep["input_ids"][0] == engine.model.config.image_token_id).flatten()
    assert len(visual) == n, "image placeholders"
    score = attention.index_select(0, visual).cpu().numpy()
    per = {}
    for d in ratios:
        k = budget(n, d)
        t = time.perf_counter()
        row = read_from(engine, prep, h, layer, stable_top(score, k))
        torch.cuda.synchronize()
        assert row["length"] == mapping["text"] + k, "kept row count"
        per[str(d)] = dict(k=k, FASTV=dict(row, seconds=time.perf_counter() - t))
    seconds["total"] = time.perf_counter() - began
    record = dict(header(sample, engine, prep), ratios=per, seconds=seconds,
                  fastv=dict(layer=layer, visual_attention=float(score.sum()), visual_rows=n))
    if shard.get("check"):
        record["check"] = checks(engine, prep, h, layer, attention)
    del prep, h
    return record
