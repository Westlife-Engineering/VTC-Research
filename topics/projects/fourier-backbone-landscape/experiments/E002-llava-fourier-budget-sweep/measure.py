"""Single-page LLaVA probe and independent measurement modes, one process per arm/mode."""

import argparse
import os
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
    # All boundary modules (including the logits head) produce on cuda:0.
    # The return transfer from the last decoder block precedes norm/head.
    e.record(torch.cuda.current_stream(0))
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

    devices = (0, 1) if adapter.placement == "turing-pair" else (0,)

    def synchronize():
        for device in devices:
            torch.cuda.synchronize(device)

    synchronize()
    base = {}
    for device in devices:
        base[device] = (torch.cuda.memory_allocated(device), torch.cuda.memory_reserved(device))
        torch.cuda.reset_peak_memory_stats(device)
    with ExitStack() as stack:
        if mode == "segments":
            timing("vit", model.get_vision_tower(), stack)
            timing("projector", model.get_model().mm_projector, stack)
            timing("language", model.get_model(), stack)
            def logits_ready(m, args, out):
                if out.logits.dtype != torch.float32:
                    raise ValueError(f"Unexpected logits dtype {out.logits.dtype}")
                marks.setdefault("logits", []).append(event())
            stack.callback(model.register_forward_hook(logits_ready).remove)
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
            stack.callback(model.register_forward_hook(finish).remove)
        start = time.perf_counter()
        ids, kw = inputs(adapter, image, text)
        if mode == "segments":
            synchronize()
        pre = (time.perf_counter() - start) * 1000
        if mode == "continuous":
            model(input_ids=ids, **kw, use_cache=True, return_dict=True)
            output = None
        else:
            output = generate(model, ids, kw, n)
        synchronize()
        total = (time.perf_counter() - start) * 1000
    row = {}
    for device in devices:
        allocated, reserved = base[device]
        peak_allocated = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)
        prefix = f"cuda{device}_" if len(devices) > 1 else ""
        row.update({prefix + k: v for k, v in dict(
            allocated=allocated, reserved=reserved, peak_allocated=peak_allocated,
            peak_reserved=peak_reserved, delta_allocated=peak_allocated - allocated,
            delta_reserved=peak_reserved - reserved,
        ).items()})
    if output is not None:
        row["tokens"] = output[0].tolist()
    if mode == "continuous":
        row["continuous_ms"] = marks["begin"].elapsed_time(marks["end"])
    elif mode == "segments":

        def elapsed(name):
            a, b = marks[name][0]
            return a.elapsed_time(b)

        first = marks["language"][0][0].elapsed_time(marks["logits"][0])
        assert len(marks["language"]) == len(marks["logits"]) == n
        decode = sum(
            pair[0].elapsed_time(end)
            for pair, end in zip(marks["language"][1:], marks["logits"][1:])
        )
        row.update(
            instrumented_wall_ms=total,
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
    if a.mode in ("clean", "segments"):
        # Transformers 4.40.2 greedy_search falls back to the model's EOS
        # when the request has no EOS stopping criterion.
        obj.model.generation_config.eos_token_id = None
    quick = os.environ.get("FOURIER_SHORT_PROFILE") == "1"
    warmups, repeats = (1, 3) if quick else (20, 100)
    info["profile_kind"] = "smoke" if quick else "formal"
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

                def to(self, *args, **kwargs):
                    # calflops calls model.to(first_parameter.device) before counting.
                    # The validated split model already has its inputs there.
                    if obj.placement == "turing-pair":
                        if kwargs or len(args) != 1 or torch.device(args[0]) != ids.device:
                            raise ValueError("Unexpected calflops placement request")
                        return self
                    return super().to(*args, **kwargs)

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
            if obj.placement == "turing-pair":
                from placement import verify_placement
                verify_placement(model)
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
            for i in range(warmups + repeats):
                row = trial(obj, image, text, a.mode, a.length)
                if not i:
                    writer = csv.DictWriter(f, fieldnames=["iteration", "warmup", *row])
                    writer.writeheader()
                writer.writerow(dict(iteration=i, warmup=i < warmups, **row))
                f.flush()
                if i >= warmups:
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
                        max=max(values),
                        sd=stdev(values),
                        q1=q1,
                        q3=q3,
                    )
    a.output.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
