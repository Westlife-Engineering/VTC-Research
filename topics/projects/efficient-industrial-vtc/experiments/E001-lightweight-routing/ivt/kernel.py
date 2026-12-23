"""Non-timing diagnostics on dev images. Compare two prefill paths to the installed decoder."""
from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
import gzip
from pathlib import Path
import sys

import torch

from .ablate import AspectHost, CausalMask, FixedSubset
from .model import masked_forward
from .route import Arm, Selector
from .spec import PROMPT, RUNS, SIZES, put, read, stable, verified_image
from .timing import Watch


@torch.inference_mode()
def prefill(h, prompt, idx, profile):
    """No padding, no sliding window, new cache. Check positions and all K/V pairs."""
    x, mask, pos = h.compact(prompt, idx, check=True)
    physical = torch.arange(x.shape[1], device=h.device)
    q = h.q
    assert q.create_causal_mask is None
    mask4d = q._make_mask(h.lm, x, mask)["full_attention"]
    assert mask4d.shape == (1, 1, x.shape[1], x.shape[1]) and mask4d.dtype == x.dtype
    fresh = lambda: q._new_dynamic_cache(h.lm.config)
    assert h.lm._update_causal_mask(mask, x, physical, fresh(), False) is None
    kernels, logits, reference, data = {}, {}, None, {}
    for path in ("hf", "implicit", "explicit"):
        local = CausalMask(q) if path == "implicit" else q
        cache = fresh()
        context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else nullcontext()
        with context as trace:
            if path == "hf":
                raw = h.lm(inputs_embeds=x, attention_mask=mask, position_ids=pos, past_key_values=cache,
                           use_cache=True, cache_position=physical, return_dict=True)
                norm = raw.last_hidden_state
                assert raw.past_key_values is cache
            else:
                hidden = masked_forward(local, h.lm, x, pos, mask, cache, 0, 28)
                norm = h.lm.norm(hidden)
        if profile:
            events = {event.key: event.count for event in trace.key_averages()
                      if "scaled_dot_product" in event.key or "efficient_attention" in event.key}
            assert "aten::scaled_dot_product_attention" in events and events["aten::scaled_dot_product_attention"] == 28
            kernels[path] = events
        assert len(cache.key_cache) == len(cache.value_cache) == 28
        assert all(k.shape == v.shape == (1, 4, x.shape[1], 128)
                   for k, v in zip(cache.key_cache, cache.value_cache, strict=True))
        logits[path] = h.model.lm_head(norm)[0, -1].clone()
        if reference is None:
            reference = cache, norm
            continue
        count = sum(not torch.equal(a, b) for a, b in zip(
            cache.key_cache + cache.value_cache, reference[0].key_cache + reference[0].value_cache, strict=True))
        err = (logits[path].float() - logits["hf"].float()).abs()
        data[path] = dict(kv_tensors_changed=count, states_identical=torch.equal(norm, reference[1]),
                          first_logits_changed=int(err.count_nonzero()), first_max_abs=float(err.max()))
        if path == "implicit":
            assert count == 0 and data[path]["states_identical"] and not err.any()
    return data, kernels, logits


@torch.inference_mode()
def run(folder):
    h = AspectHost()
    watch = Watch()
    baseline = h.q
    cohort = read(RUNS / "provenance/historical.json")["smoke"]
    images = [verified_image(s["image_path"], s["sha256"]) for s in cohort]
    router = Selector(["uniform", "balanced"], h.device)
    cases, shapes, counters = [], [], Counter()
    with gzip.open(folder / "raw.jsonl.gz", "xt") as output:
        for j, (s, im) in enumerate(zip(cohort, images, strict=True)):
            watch.read()
            p = h.prepare(im, PROMPT, check=True)
            labels = h.options(p, ("Yes", "No"))
            for arm in [Arm("full"), Arm("uniform", 3), Arm("uniform", 8)]:
                idx, _ = router.pick(arm, p)
                detail, kernels, logits = prefill(h, p, idx, profile=j == 0)
                row = dict(id=s["id"], arm=arm.name, details=detail, kernels=kernels)
                for path, q in (("explicit", baseline), ("implicit", CausalMask(baseline))):
                    h.q = q
                    for column in ("last", "all"):
                        gen = h.answer(p, idx, column, check=True)
                        if column == "all":
                            assert torch.equal(logits[path], gen[1])
                        row[path + "." + column] = h.result(p, idx, gen, labels, detail=True)
                    h.q = baseline
                for col in ("last", "all"):
                    a, b = (row[v + "." + col] for v in ("explicit", "implicit"))
                    for field in ("first_hash", "option_logits", "first_id", "generated_ids"):
                        counters[col + "." + field] += int(a[field] != b[field])
                    assert all(a[k] == b[k] for k in ("selected", "position_hash", "visual_hash"))
                output.write(stable(row) + "\n")
                cases.append(dict(id=s["id"], arm=arm.name, details=detail, kernels=kernels))
            for d in (3, 8):
                prefix = Arm("prefix", d)
                control, _ = FixedSubset(prefix, len(p.query), h.device).pick(prefix, p)
                original, _ = router.pick(prefix, p)
                assert torch.equal(original, control)
                balanced, _ = router.pick(Arm("balanced", d), p)
                assert len(balanced) == len(control)
                h.answer(p, balanced, "last", check=True)
            text = "Question: Which image is last? \nA. Reference\nB. Query\n"
            ref = images[j-1]
            square = im.resize((672, 672), resample=3)
            full = h.prepare(square, text, reference=ref, check=True)
            aspect = h.prepare(square, text, Arm("resize"), reference=ref, check=True)
            for name in ("inputs", "mask", "pos", "hidden", "query"):
                assert torch.equal(getattr(full, name), getattr(aspect, name))
            for scale in SIZES:
                r = h.prepare(im, text, Arm("resize", scale=scale), reference=ref, check=True)
                opt = h.options(r, "AB")
                gen = h.answer(r, None, "last", limit=8, check=True)
                result = h.result(r, None, gen, opt, detail=True)
                shapes.append(dict(id=s["id"], scale=scale, n=result["n"], ref=result["reference_n"],
                                   grid=result["grid"], hashes=[result["visual_hash"], result["position_hash"]]))
            watch.read()
            print("completed", len(cases), len(shapes), flush=True)
    put(folder / "summary.json", dict(prefill=cases, shapes=shapes, switches=counters,
                                      peak=torch.cuda.max_memory_allocated(),
                                      reserved=torch.cuda.max_memory_reserved()))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
