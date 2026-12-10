"""Baseline timing on the same pinned DocVQA page as Fourier."""

import argparse
import json
import os
from pathlib import Path

import torch

from baseline_entry import BaselineLlava, digest
from measure import CASE_NAMES, TIMING_CASES, run_profile, trial
from operators import PROMPT, condition
from page_probe import inputs, page
from placement import verify_kv


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--budget", type=int, default=144)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--case", choices=CASE_NAMES)
    parser.add_argument("--probe-receipt", type=Path)
    opts = parser.parse_args()
    if opts.probe_receipt is not None and not opts.case:
        parser.error("--probe-receipt requires --case")
    if opts.case and os.environ.get("FOURIER_PLACEMENT", "turing-pair") == "turing-pair":
        parser.error("--case requires single-card placement")
    if opts.repeats < 2 or (opts.warmups is not None and opts.warmups < 0):
        parser.error("Expected nonnegative warmups and at least two repeats")
    image, text = page()
    model = BaselineLlava(arm=opts.arm, budget=opts.budget, attn_implementation="sdpa")
    token = PROMPT.set(condition(text))
    try:
        warmups = opts.warmups if opts.warmups is not None else (20 if opts.repeats >= 100 else 1)
        if model.placement != "turing-pair":
            cases = (CASE_NAMES[opts.case],) if opts.case else TIMING_CASES
            run_profile(model, image, text, opts.folder / "profile.json", warmups, opts.repeats, cases, opts.probe_receipt)
            return
        ids, kwargs = inputs(model, image, text)
        prefill = model.model(input_ids=ids, **kwargs, use_cache=True, return_dict=True)
        length = ids.shape[1] - 1 + model.budget
        verify_kv(prefill.past_key_values, length, "profile prefill")
        if not torch.isfinite(prefill.logits[:, -1]).all():
            raise ValueError("Nonfinite prefill")
        next_id = prefill.logits[:, -1].argmax(-1)[:, None]
        decode = model.model(input_ids=next_id, past_key_values=prefill.past_key_values,
                             use_cache=True, attention_mask=ids.new_ones(1, length + 1), return_dict=True)
        verify_kv(decode.past_key_values, length + 1, "profile decode")
        if not torch.isfinite(decode.logits[:, -1]).all():
            raise ValueError("Nonfinite cached decode")
        del prefill, decode

        model.model.generation_config.eos_token_id = None
        cases = [("continuous", 1), ("clean", 1), ("clean", 16), ("clean", 64)]
        rows = []
        for mode, n in cases:
            for _ in range(warmups):
                trial(model, image, text, mode, n)
            for i in range(opts.repeats):
                row = trial(model, image, text, mode, n)
                rows.append(dict(row, mode=mode, new_tokens=n, repeat=i))
        greedy = {n: next(row["tokens"] for row in rows
                          if row["mode"] == "clean" and row["new_tokens"] == n) for n in (1, 16, 64)}
        if greedy[1] != greedy[16][:1] or greedy[16] != greedy[64][:16]:
            raise ValueError("Fixed-length generation changed the greedy prefix")
        output = dict(question_id=56438, prompt=digest(ids), pixels=digest(kwargs["images"]),
                      dtype=str(model.model.dtype), llm_attention=model.config._attn_implementation,
                      budget=model.budget, prefill_length=length, verified_kv=True,
                      uuids=model.visible_uuids, load_memory=model.loaded_memory, records=rows)
        (opts.folder / "profile.json").write_text(json.dumps(output, indent=2) + "\n")
    finally:
        PROMPT.reset(token)


if __name__ == "__main__":
    main()
