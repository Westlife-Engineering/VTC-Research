"""PC03. One image, independently padded questions, and two physical cache widths."""
import os
import random
from pathlib import Path

import torch
from transformers import DynamicCache

from common import OUT, sha
from scaleclock.service import encode

PLAN = "f74d88db4765211fccd16a5fade832aa1929fde0d0029a97e0b658ce874c432a"
ARMS = {"full": ("392n", 36), "full27": ("392n", 27),
        "mean": ("392m49", 36), "mean27": ("392m49", 27)}
STOPS = (151643, 151645)


def lock_plan():
    raw = (Path(os.environ["IED_EXP"])/"results/layerexit/PLAN.md").read_bytes()
    assert sha(raw) == PLAN
    (OUT/"plan.md").write_bytes(raw)


def stages():
    arms = list(ARMS)
    for i in range(10):
        for arm in arms:
            yield "warm", i, arm
        arms = arms[1:] + arms[:1]
    for j in (1, 2):
        gen = random.Random(20261226+j)
        arms = list(ARMS)
        gen.shuffle(arms)
        index = list(range(24))
        gen.shuffle(index)
        seq = [(i, a) for t, i in enumerate(index)
               for a in arms[t % 4:]+arms[:t % 4]]
        for p, order in [("f", seq), ("r", reversed(seq))]:
            for i, a in order:
                yield p+str(j), i, a


def remove(x, dim, pre, k):
    return torch.cat((x.narrow(dim, 0, pre),
                      x.narrow(dim, pre+k, x.size(dim)-pre-k)), dim)


def crop_bias(mask, pre, k, prefill):
    if mask is None:  # SDPA uses its implicit causal mask for unpadded input.
        return None
    if prefill:
        mask = remove(mask, -2, pre, k)
    return remove(mask, -1, pre, k)


def block_visual(pad, dtype, pre, k, q):
    # Independent full-length oracle, preserving all text and visual queries.
    n = pad.size(1)
    keys = torch.arange(n, device=pad.device)
    allowed = (keys[None, :] <= keys[-q:, None])[None] & pad[:, None].bool()
    allowed[:, :, pre:pre+k] = False
    return torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, torch.finfo(dtype).min)[:, None]


def forward(lm, x, pos, pad, cache, pre, k, depth, oracle, trace):
    start = cache.get_seq_length()
    prefill = start == 0
    cp = torch.arange(start, start+x.size(1), device=x.device)
    mask = lm._update_causal_mask(pad, x, cp, cache, False)
    rope = lm.rotary_emb(x, pos)
    for j, layer in enumerate(lm.layers):
        if j == depth:
            if oracle:
                mask = block_visual(pad, x.dtype, pre, k, x.size(1))
            else:
                mask = crop_bias(mask, pre, k, prefill)
                if prefill:
                    x = remove(x, 1, pre, k)
                    pos = remove(pos, 2, pre, k)
                    rope = tuple(remove(r, 2, pre, k) for r in rope)
                    cp = cp[:x.size(1)]
                else:
                    cp = cp-k
                if trace is not None:
                    for r, expected in zip(rope, lm.rotary_emb(x, pos), strict=True):
                        assert torch.equal(r, expected)
        x = layer(x, attention_mask=mask, position_ids=pos, past_key_value=cache,
                  use_cache=True, cache_position=cp, position_embeddings=rope)[0]
        if trace is not None:
            delta = k if j >= depth and not oracle else 0
            width = pad.size(1)-delta
            assert x.size(1) == (width if prefill else 1) == pos.size(2)
            assert cp.tolist() == list(range(width-x.size(1), width))
            assert mask is None or mask.shape == (x.size(0), 1, x.size(1), width)
            key, value = cache[j]
            assert key.shape == value.shape and key.size(2) == width
            trace.append((x.size(1), width))
    return lm.norm(x)


def generate(e, rows, coords, ts, depth, audit=None, oracle=False):
    b, k = len(ts), len(coords)
    pre, = {t["prefix"] for t in ts}
    n = max(t["text"] for t in ts)+k
    x = rows.new_zeros(b, n, e.width)
    pos = torch.zeros(3, b, n, device=e.device, dtype=torch.long)
    pad = pos.new_zeros(b, n)
    for i, t in enumerate(ts):
        data = e.assemble(t, rows, coords)
        m = k+t["text"]
        x[i, :m] = data["inputs_embeds"][0]
        pos[:, i, :m] = data["position_ids"][:, 0]
        pad[i, :m] = 1
    idx = torch.arange(b, device=e.device)
    end = pad.sum(-1)-1
    last = pos[:, idx, end, None]
    if depth < 36 and not oracle:
        end = end-k
    cache = DynamicCache()
    paths = [[] for _ in ts]
    done = set()
    for step in range(8):
        trace = None if audit is None else audit.setdefault("trace", [])
        y = forward(e.lm, x, pos, pad, cache, pre, k, depth, oracle, trace)
        z = e.model.lm_head(y[idx, end] if not step else y[:, -1]).float()
        if not torch.isfinite(z).all():
            raise FloatingPointError("nonfinite logits")
        if audit is not None and not step:
            audit["scores"] = z[:, 32:37].tolist()
            audit["kv_bytes"] = sum(v.numel()*v.element_size() for kv in cache for v in kv)
        nxt = z.argmax(-1)
        for i, token in enumerate(nxt.tolist()):
            if i not in done:
                paths[i].append(token)
                if token in STOPS:
                    done.add(i)
        if len(done) == b or step == 7:
            break
        x = e.lm.embed_tokens(nxt[:, None])
        pos = last+step+1
        pad = torch.cat((pad, pad.new_ones(b, 1)), dim=1)
    return dict(tokens=paths, raw=[e.tokenizer.decode(v, skip_special_tokens=True) for v in paths],
                calls=step+1, text=[t["text"] for t in ts], k=k, depth=depth)


def request(e, image, arm, prompts):
    config, depth = ARMS[arm]
    p, x, g, ts, _ = encode(e, image, config, prompts)
    assert p["repair"] is None
    return generate(e, x, g, ts, depth)
