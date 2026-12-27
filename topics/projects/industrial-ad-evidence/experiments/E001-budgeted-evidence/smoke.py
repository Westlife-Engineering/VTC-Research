"""P0-engine. Require exact native/replay equality on a pinned reference."""
import json
import os
from pathlib import Path
import time
import torch
from engine import Engine, answer, tensor_hash, TOKENS, PROMPT
from roles.data import load_rgb


@torch.inference_mode()
def main():
    out = Path(os.environ["IED_OUT"])
    rows = [json.loads(line) for line in (Path(os.environ["IED_ROOT"]) / "roles/manifest.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["product"] == "bottle_cap" and r["role"] == "ref" and r["p0_rank"] == 1)
    assert row["file_sha256"] == "76bfae50e8037903747664103cf3aafba8a08c7977df60d50fab1abb5faeaee7"
    im = load_rgb(row)
    e = Engine()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    p = e.prepare(im, 672, (8, 16, 24, 32))
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print("prepared", elapsed, p["visual"].shape, "peak MiB", torch.cuda.max_memory_allocated()/2**20)
    for key, b in [(i, v) for i, v in p["blocks"].items()] + [("merger", p["visual"])]:
        print(key, b.shape, int((~torch.isfinite(b)).sum()))
        assert torch.isfinite(b).all()
    assert torch.equal(e.vi.merger(p["blocks"][32].reshape(-1, 1280)), p["visual"])
    raw = e.tokenizer.encode(p["prompt_text"], add_special_tokens=False)
    for word, token in zip(("Yes", "No"), TOKENS):
        assert e.tokenizer.encode(p["prompt_text"] + word, add_special_tokens=False) == raw + [token]
    trace = {}
    def capture(mod, args, kw):
        trace.update(pos_sha256=tensor_hash(kw["position_ids"]), embeds_sha256=tensor_hash(kw["inputs_embeds"]),
                     mask_sha256=tensor_hash(kw["attention_mask"]))
    def first(mod, args):
        trace["first_length"] = args[0].shape[1]
        assert torch.isfinite(args[0]).all()
    handles = [e.lm.register_forward_pre_hook(capture, with_kwargs=True), e.lm.layers[0].register_forward_pre_hook(first)]
    try:
        direct = e.model(input_ids=p["ids"], attention_mask=p["mask"], pixel_values=p["pixels"],
                         image_grid_thw=p["grid"], use_cache=False).logits[0, -1]
    finally:
        for h in handles:
            h.remove()
    trace.update(**answer(direct), logits_sha256=tensor_hash(direct))
    replay = e.read(p, trace=True)
    print("native", trace, "replay", replay)
    assert all(replay[key] == value for key, value in trace.items())
    checks = {}
    for k in (72, 192, 576):
        ix = torch.arange(0, 576, 576 // k, device=e.device)
        checks[k] = e.read(p, p["visual"][ix], ix, trace=True)
        assert checks[k]["first_length"] == p["text"] + k
    assert checks[576] == replay
    result = dict(id=row["id"], rgb=row["rgb_sha256"], prompt=PROMPT, prompt_text=p["prompt_text"],
                  tokens=TOKENS, model_lock=e.lock, native=trace, replay=replay, budgets=checks,
                  visual_grid=p["grid"].tolist(), side=672, pixels=tensor_hash(p["pixels"]),
                  taps={i: tensor_hash(x) for i, x in p["blocks"].items()},
                  prepare_cold_s=elapsed, peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                  protocol="fp16/sdpa B1 all positions projection, no cache; no generation")
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
