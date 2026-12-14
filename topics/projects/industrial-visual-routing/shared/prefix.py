"""Identify the first changed BF16 prefix tensor when the future text length changes."""

from shared.engine import *


def first_block(engine, h, positions, vis):
    block = engine.lm.layers[0]
    out = {}
    handles = []

    def observe(name, where, pre=False):
        # Only visual rows are hashed. No features are persisted.
        def save(module, args, value=None):
            x = args[0] if pre else value
            if type(x) == tuple:
                x = x[0]
            assert x.ndim == 3
            out[name] = tensor_hash(x[0, vis])

        handles.append(
            where.register_forward_pre_hook(save) if pre else where.register_forward_hook(save)
        )

    observe("norm", block.input_layernorm)
    for key in ("q", "k", "v"):
        observe(key, getattr(block.self_attn, key + "_proj"))
    observe("pre_output", block.self_attn.o_proj, True)
    observe("attn", block.self_attn.o_proj)
    observe("post_norm", block.post_attention_layernorm)
    observe("mlp", block.mlp)
    try:
        cache = q._new_dynamic_cache(engine.lm.config)
        mask = torch.ones((1, h.shape[1]), dtype=torch.long, device=h.device)
        y, _ = masked_forward(engine.lm, h, positions, mask, cache, 0, 1)
    finally:
        for handle in handles:
            handle.remove()
    score = (y[0, vis] - h[0, vis]).float().norm(dim=-1)
    out["hidden"] = tensor_hash(y[0, vis])
    return out, score.tolist()


@torch.inference_mode()
def probe(engine, s, im):
    p, meta, _ = engine.prepare(s, im, spec("C"))
    v = attention_ids(p, engine.model)
    end = int(v[-1]) + 1
    x = p.input_embeds
    n = x.shape[1]
    normal, ref = first_block(engine, x, p.position_ids, v)
    changed = x.clone()
    changed[:, end + 1 :] = 0
    assert not torch.equal(changed, x)
    zero, z = first_block(engine, changed, p.position_ids, v)
    assert normal == zero and ref == z
    # Append valid future rows to the same shape. They are strictly to the right
    # of every image row. The causal masks block them from the visual prefix.
    pad = 672 - n
    assert pad > 0
    ext = torch.cat((x, x.new_zeros(1, pad, x.size(2))), dim=1)
    pos = torch.cat(
        (p.position_ids, p.position_ids[:, :, -1:] + torch.arange(1, pad + 1, device=x.device)), dim=-1
    )
    fixed, err = first_block(engine, ext, pos, v)
    return dict(
        id=s["id"],
        group_id=s["group_id"],
        source=s["source"],
        arm="C",
        scale=engine.scale,
        original=n,
        common=672,
        input_hash=meta["input_hash"],
        positions=tensor_hash(p.position_ids[:, :, v]),
        prefix=tensor_hash(x[:, :end]),
        unchanged_when_zeroed=True,
        baseline=normal,
        common_shape=fixed,
        erc=ref,
        erc_common=err,
    )
