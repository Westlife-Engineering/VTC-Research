"""Single-page LLaVA probe and independent measurement modes, one process per arm/mode."""

import argparse
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median, stdev, quantiles

from protocol import ARMS, offline

offline()
import torch
from page_probe import inputs, prepare, observe


def event():
    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def generate(model, ids, kw, n):
    out = model.generate(
        ids,
        **kw,
        do_sample=False,
        num_beams=1,
        use_cache=True,
        min_new_tokens=n,
        max_new_tokens=n,
        eos_token_id=None,
        pad_token_id=model.config.eos_token_id
    )
    assert out.shape == (1, n)
    return out


def trial(adapter, image, text, mode, n):
    model = adapter.model
    marks = {}

    def timing(name, module, stack):
        def start(m, a, k):
            marks.setdefault(name, []).append([event()])

        def end(m, a, o):
            marks[name][-1].append(event())

        stack.callback(module.register_forward_pre_hook(start, with_kwargs=True).remove)
        stack.callback(module.register_forward_hook(end).remove)

    torch.cuda.synchronize()
    base = (torch.cuda.memory_allocated(), torch.cuda.memory_reserved())
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        if mode == "segments":
            timing("vit", model.get_vision_tower(), stack)
            timing("projector", model.get_model().mm_projector, stack)
            timing("language", model.get_model(), stack)
            timing("head", model.lm_head, stack)
            if adapter.arm != "vanilla":
                from fourier_compressor.integrations.llava import monkey_patch as patch

                original = patch.compress_square

                def compressed(*args, **kwargs):
                    start = event()
                    result = original(*args, **kwargs)
                    marks["compressor"] = [[start, event()]]
                    return result

                patch.compress_square = compressed
                stack.callback(setattr, patch, "compress_square", original)
        if mode == "continuous":

            def begin(m, a):
                marks["begin"] = event()

            def finish(m, a, o):
                marks["end"] = event()

            stack.callback(
                model.get_vision_tower().register_forward_pre_hook(begin).remove
            )
            stack.callback(model.lm_head.register_forward_hook(finish).remove)
        start = time.perf_counter()
        ids, kw = inputs(adapter, image, text)
        if mode == "segments":
            torch.cuda.synchronize()
        pre = (time.perf_counter() - start) * 1000
        if mode == "continuous":
            model(input_ids=ids, **kw, use_cache=True, return_dict=True)
            output = None
        else:
            output = generate(model, ids, kw, n)
        torch.cuda.synchronize()
        total = (time.perf_counter() - start) * 1000
    row = dict(
        allocated=base[0],
        reserved=base[1],
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
    )
    row.update(
        delta_allocated=row["peak_allocated"] - base[0],
        delta_reserved=row["peak_reserved"] - base[1],
    )
    if output is not None:
        row["tokens"] = output[0].tolist()
    if mode == "continuous":
        row["continuous_ms"] = marks["begin"].elapsed_time(marks["end"])
    elif mode == "segments":

        def elapsed(name):
            a, b = marks[name][0]
            return a.elapsed_time(b)

        first = marks["language"][0][0].elapsed_time(marks["head"][0][1])
        assert len(marks["language"]) == len(marks["head"]) == n
        decode = sum(
            pair[0].elapsed_time(head[1])
            for pair, head in zip(marks["language"][1:], marks["head"][1:])
        )
        row.update(
            preprocess_ms=pre,
            vit_ms=elapsed("vit"),
            projector_ms=elapsed("projector"),
            compressor_ms=elapsed("compressor") if "compressor" in marks else 0,
            prefill_ms=first,
            decode_ms=decode,
            tpot_ms=decode / (n - 1),
        )
        row["segments_ms"] = sum(
            row[k]
            for k in (
                "preprocess_ms",
                "vit_ms",
                "projector_ms",
                "compressor_ms",
                "prefill_ms",
                "decode_ms",
            )
        )
    else:
        row["clean_ms"] = total
    return row


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument(
        "mode", choices=["probe", "continuous", "clean", "segments", "counts"]
    )
    p.add_argument("length", type=int, choices=[1, 16, 64])
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.mode == "segments" and a.length == 1:
        p.error("segments requires 16 or 64")
    image, text, obj, ids, kw, info = prepare(a.arm, a.mode, a.length)
    if a.mode in ("probe", "counts"):
        observe(a.arm, obj, ids, kw, info)
        model = obj.model
        if a.mode == "counts":
            from calflops import calculate_flops

            v = model.get_vision_tower().config
            size = (v.image_size // v.patch_size) ** 2 + 1
            info["clip_missing_bmm_flops"] = (
                4 * v.num_hidden_layers * size**2 * v.hidden_size
            )

            class CountPrefill(torch.nn.Module):
                def __init__(self, inner):
                    super().__init__()
                    self.inner = inner

                def forward(self, token_ids, pixels, mask):
                    return self.inner(
                        input_ids=token_ids,
                        images=pixels,
                        attention_mask=mask,
                        image_sizes=[image.size],
                        use_cache=True,
                    )

            # calflops 0.3.2 calls .to(device) on every supplied argument.
            flops, macs, params = calculate_flops(
                CountPrefill(model),
                args=[ids, kw["images"], kw["attention_mask"]],
                output_as_string=False,
                print_results=False,
            )
            from math import log2, isqrt

            side = isqrt(ARMS[a.arm])
            grid = v.image_size // v.patch_size
            info["fft_only_estimate"] = (
                0
                if a.arm == "vanilla"
                else 10 * v.hidden_size * (grid**2 * log2(grid) + side**2 * log2(side))
            )
            info.update(
                calflops=flops,
                macs=macs,
                params=params,
                fft="estimate uses 5*N*log2(N) per complex 1D transform; excludes DCT rotations and scaling",
            )
    else:
        del ids, kw
        with a.output.with_suffix(".csv").open("x", newline="") as f:
            rows = []
            for i in range(120):
                row = trial(obj, image, text, a.mode, a.length)
                if not i:
                    writer = csv.DictWriter(f, fieldnames=["iteration", "warmup", *row])
                    writer.writeheader()
                writer.writerow(dict(iteration=i, warmup=i < 20, **row))
                f.flush()
                if i >= 20:
                    rows.append(row)
            if "tokens" in rows[0]:
                assert all(r["tokens"] == rows[0]["tokens"] for r in rows)
                info["tokens"] = rows[0]["tokens"]
            info["stats"] = {}
            for k, v in rows[0].items():
                if isinstance(v, (int, float)):
                    values = [r[k] for r in rows]
                    q1, _, q3 = quantiles(values, n=4)
                    info["stats"][k] = dict(
                        n=len(values),
                        mean=mean(values),
                        median=median(values),
                        sd=stdev(values),
                        q1=q1,
                        q3=q3,
                    )
    a.output.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
