"""PU. A fixed form, an image-specific prefix, and the first free token."""
import os
import random
from pathlib import Path
from time import perf_counter_ns

import torch
from PIL import Image
from transformers import DynamicCache

from batchcode.recheck import make
from common import OUT, sha
from phrasebox.generate import CAP, PROMPT
from prefixreuse.kvcore import prefill, suffix
from reportbank.bank import replace
from scaleclock.service import compress

PLAN = "13879d6e9a9187dffca8572d74120e70273d24027a6e6a624b052e295afaee0b"
ARMS = {"full": 196, "mean": 49, "late": 196}
EOS = (151643, 151645)


def lock_plan():
    b = (Path(os.environ["IED_EXP"])/"results/latecost/PLAN.md").read_bytes()
    assert sha(b) == PLAN
    (OUT/"plan.md").write_bytes(b)


def stages():
    arms = list(ARMS)
    for i in range(10):
        for arm in arms:
            yield "warm", i, arm
        arms = arms[1:] + arms[:1]
    rng = random.Random(20261227)
    order = list(range(24))
    rng.shuffle(arms)
    rng.shuffle(order)
    seq = [(i, a) for j, i in enumerate(order) for a in arms[j%3:] + arms[:j%3]]
    for name, batch in (("f", seq), ("r", reversed(seq))):
        for i, a in batch:
            yield name, i, a


def token(e, out):
    logits = e.model.lm_head(out.last_hidden_state[:, -1]).float()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("nonfinite logits")
    nxt = logits.argmax(-1)
    return nxt, int(nxt.item())


ARRAY = "105c20ba6790aa4c99dfa212e82aa2dccd17fadfd6b5ab463ef1b88e27d0fd3c"


def lock_array():
    b = (Path(os.environ["IED_EXP"])/"results/latecost/ARRAY.md").read_bytes()
    assert sha(b) == ARRAY
    (OUT/"array.md").write_bytes(b)


def form(e, array=False):
    grid = torch.tensor([[1, 28, 28]], device=e.device)
    t = make(e, dict(grid=grid, n=196, prefix=15), PROMPT, True)
    assert t["text"] == 190
    if array:
        ids = e.tokenizer.encode("[", add_special_tokens=False)
        assert ids == [58]
        t["supplied"] = torch.tensor(ids, device=e.device), ids[0]
    return t


def blind(e, t):
    # No placeholder visual keys and no visual hidden states in this computation.
    p = t["prefix"]
    head = e.lm(inputs_embeds=t["before"], position_ids=t["pos"][:, :, :p],
                attention_mask=t["mask"][:, :p], use_cache=True)
    out = e.lm(**suffix(t, 0), past_key_values=head.past_key_values, use_cache=True)
    nxt, first = t["supplied"] if "supplied" in t else token(e, out)
    assert first not in EOS and out.past_key_values.get_seq_length() == 190
    return out.past_key_values.to_legacy_cache(), nxt, first


def request(e, image, arm, t, reusable, audit=False, checkpoints=None):
    im = image.resize((392, 392), Image.Resampling.BICUBIC)
    data = e.processor.image_processor(images=[im], return_tensors="pt")
    grid = data["image_grid_thw"].to(e.device)
    pixels = data["pixel_values"].to(e.device, torch.float16)
    v = e.vi(pixels, grid_thw=grid)
    if not torch.isfinite(v).all():
        raise FloatingPointError("nonfinite visual features")
    width = ARMS[arm]
    rows, ix = compress(v, 392, width)
    if arm == "late":
        text, nxt, first = reusable
        layers = prefill(e, t, rows, ix)
        cache = replace(DynamicCache.from_legacy_cache(text), layers, 15, 0, width, audit)
        del layers
    else:
        feed = e.assemble(t, rows, ix)
        feed["use_cache"] = True
        out = e.lm(**feed)
        cache = out.past_key_values
        nxt, first = t["supplied"] if "supplied" in t else token(e, out)
        del out
    torch.cuda.synchronize()
    joined = perf_counter_ns()
    n = t["text"] + width
    assert cache.get_seq_length() == n
    if audit:
        assert len(cache) == 36 and all(k.size(2) == val.size(2) == n for k, val in cache)
        a = e.inputs(im, 392, PROMPT)
        assert torch.equal(a["pixels"], pixels) and torch.equal(a["ids"], t["ids"])
        assert torch.equal(a["grid"], grid)
    ids = [first]
    last = t["pos"][:, :, -1:]
    for j in range(1, CAP):
        if ids[-1] in EOS:
            break
        out = e.lm(input_ids=nxt[:, None], position_ids=last+j,
                   attention_mask=t["mask"].new_ones((1, n+j)), past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        nxt, value = token(e, out)
        ids.append(value)
        if j == 15 and checkpoints is not None:
            checkpoints.append(perf_counter_ns())
    assert cache.get_seq_length() == n+len(ids)-1
    return dict(tokens=ids, raw=e.tokenizer.decode(ids, skip_special_tokens=True),
                stop="eos" if ids[-1] in EOS else "cap"), joined
