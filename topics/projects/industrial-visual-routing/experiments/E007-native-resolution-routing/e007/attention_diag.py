"""Does another attention implementation give the same vision-tower output? On one calibration
image per dataset, at 672 x 672 and at the native resolution, the untouched library call (which
takes the math kernel) is compared with the math kernel forced explicitly and with the same
kernel applied to a chunk of queries at a time, the usual way to cut its memory.

    python -m e007.attention_diag --gpu 0

Only the attention modules of this process are replaced, from the outside; no runtime file is
touched. Writes R/diag/report-attention-<time>.json and a job window for the ledger.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
import types

PICKS = (("VisA", "capsules"), ("MVTec", "cable"))  # the first calibration image of each; cable has the largest grid
SIZES = (("672", (672, 672)), ("native", None))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--chunks", default="2048,1024,512")
    args = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES") or str(args.gpu)
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from .common import REV, R, code_hashes, git_head, log
    from .data import Dataset, check_image
    from .vision import Engine

    def chunked_math(chunk):
        """The library's ``Qwen2_5_VLVisionSdpaAttention.forward`` (Transformers 4.49.0), the
        attention of every ``chunk`` queries computed as a call of its own."""
        def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
            from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
            seq_length = hidden_states.shape[0]
            q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
            attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
            for i in range(1, len(cu_seqlens)):
                attention_mask[..., cu_seqlens[i - 1]:cu_seqlens[i], cu_seqlens[i - 1]:cu_seqlens[i]] = True
            q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
            parts = []
            with sdpa_kernel(SDPBackend.MATH):
                for s in range(0, seq_length, chunk):
                    parts.append(F.scaled_dot_product_attention(q[:, s:s + chunk], k, v, attention_mask[:, s:s + chunk], dropout_p=0.0))
            return self.proj(torch.cat(parts, dim=1).transpose(0, 1).reshape(seq_length, -1))
        return forward

    chunks = [int(c) for c in args.chunks.split(",") if c]
    engine = Engine()
    modules = [block.attn for block in engine.vi.blocks]

    def restore():
        for module in modules:
            module.__dict__.pop("forward", None)

    def run(label, resize, context=None, fn=None):
        """The visual tokens of the current image under one attention call, and what it cost."""
        entry = dict(name=label)
        try:
            restore()
            if fn is not None:
                for module in modules:
                    module.forward = types.MethodType(fn, module)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            began = time.perf_counter()
            with context or contextlib.nullcontext():
                prepared = engine.prepare(sample, image, resize=resize)
            torch.cuda.synchronize()
            entry.update(state="ok", seconds=round(time.perf_counter() - began, 3),
                         peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
            return entry, prepared["visual_tokens"].clone()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            entry.update(state="out of memory", peak_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 3))
            return entry, None
        finally:
            restore()

    def compare(a, b):
        if a is None or b is None:
            return dict(equal=None)
        gap = (a.float() - b.float()).abs()
        return dict(equal=bool(torch.equal(a, b)), max_abs=float(gap.max()), share_different=float((gap > 0).float().mean()),
                    mean_abs_reference=float(a.float().abs().mean()))

    started = time.time()
    out = dict(model=REV, gpu=args.gpu, code=code_hashes(), git=git_head(), started=started, chunks=chunks, images=[])
    for ds, cat in PICKS:
        sample = next(s for s in Dataset(ds).cal if s["category"] == cat)
        image = check_image(sample)
        entry = dict(dataset=ds, category=cat, id=sample["id"], width=image.width, height=image.height, sizes=[])
        for size, resize in SIZES:
            record = dict(size=size, runs={}, comparisons=[])
            base, tokens = run("library", resize)
            record["runs"]["library"] = base
            forced, other = run("math kernel, forced", resize, sdpa_kernel(SDPBackend.MATH))
            record["runs"]["math"] = forced
            record["comparisons"].append(dict(between=["library", "math"], **compare(tokens, other)))
            del other
            for chunk in chunks:
                got, other = run(f"math kernel in chunks of {chunk}", resize, fn=chunked_math(chunk))
                record["runs"][f"chunk{chunk}"] = got
                record["comparisons"].append(dict(between=["library", f"chunk{chunk}"], **compare(tokens, other)))
                del other
            record["visual_rows"] = int(tokens.shape[0]) if tokens is not None else None
            for c in record["comparisons"]:
                log("attention", ds, cat, size, f"{record['visual_rows']} rows", *c["between"],
                    "not comparable" if c["equal"] is None else "equal" if c["equal"] else
                    f"differs: max {c['max_abs']:.3g}, {100 * c['share_different']:.1f}% of the values, "
                    f"reference mean absolute value {c['mean_abs_reference']:.3g}")
            log("attention peak GiB", ds, cat, size, {name: u["peak_allocated_gib"] for name, u in record["runs"].items()})
            entry["sizes"].append(record)
        out["images"].append(entry)
    out["ended"] = time.time()
    folder = R / "diag"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"report-attention-{int(started)}.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    (R / "jobs").mkdir(parents=True, exist_ok=True)
    (R / "jobs" / f"attention-{int(started)}.json").write_text(json.dumps(
        dict(kind="attention_diag", gpu=args.gpu, start=started, end=out["ended"]), sort_keys=True) + "\n")
    log("attention report written", folder)


if __name__ == "__main__":
    main()
