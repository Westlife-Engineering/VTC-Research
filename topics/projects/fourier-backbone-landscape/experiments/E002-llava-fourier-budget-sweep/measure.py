"""Single-page LLaVA probe and timing modes, with one fresh process per arm."""

import argparse
import hashlib
import os
import csv
import json
import time
from contextlib import ExitStack
from pathlib import Path
from statistics import mean, median, quantiles, stdev
from unittest.mock import patch

from protocol import ARMS, offline

offline()
import torch
from llava_entry import FiveArmLlava
from page_probe import component_shapes, inputs, observe, page, prepare, profile_info, profile_probe
from placement import ordinals, phase, snapshot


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
    if tuple(out.shape) != (1, n):
        raise ValueError(f"Expected {n} generated tokens, got {tuple(out.shape)}")
    return out


TIMING_CASES = (("continuous", 1), ("clean", 1), ("clean", 16), ("clean", 64),
                ("segments", 16), ("segments", 64))


CASE_NAMES = {f"{mode}/{length}": (mode, length) for mode, length in TIMING_CASES}


def instrument_segments(adapter, stack, marks):
    model = adapter.model
    tower, core, projector, _ = component_shapes(adapter)
    arm = adapter.arm

    def timing(name, module, end=True):
        def start(*_):
            marks.setdefault(name, []).append([event()])

        def finish(*_):
            marks[name][-1].append(event())

        stack.callback(module.register_forward_pre_hook(start).remove)
        if end:
            stack.callback(module.register_forward_hook(finish).remove)

    def wrap(name, owner, attribute):
        original = getattr(owner, attribute)

        def measured(*args, **kwargs):
            start = event()
            result = original(*args, **kwargs)
            marks.setdefault(name, []).append([start, event()])
            return result

        stack.enter_context(patch.object(owner, attribute, measured))

    if arm == "visionzip":
        timing("vit", tower.vision_tower)
        timing("vision_wrapper", tower)
    else:
        timing("vit", tower)
    timing("compressor" if arm in ("mqt", "tokenpacker") else "projector", projector)
    timing("language", core, end=False)

    def logits_ready(module, args, out):
        if out.logits.dtype != torch.float32:
            raise ValueError(f"Unexpected logits dtype {out.logits.dtype}")
        marks.setdefault("logits", []).append(event())

    stack.callback(model.register_forward_hook(logits_ready).remove)
    if arm in ARMS and arm != "vanilla":
        from fourier_compressor.integrations.llava import monkey_patch

        wrap("compressor", monkey_patch, "compress_square")
    if arm == "cdpruner":
        wrap("compressor", model, "vtc_clip_embeddings")
        wrap("compressor", model, "vtc_prune")


def segment_values(marks, arm, n, preprocess_ms, wall_ms, *, check_order):
    def spans(name, count):
        pairs = marks.get(name, [])
        if len(pairs) != count or any(len(pair) != 2 for pair in pairs):
            raise ValueError(f"{arm}: expected {count} closed {name} spans, got {pairs}")
        return pairs

    def sum_ms(pairs):
        return sum(a.elapsed_time(b) for a, b in pairs)

    if n < 2 or len(marks.get("language", [])) != n or len(marks.get("logits", [])) != n:
        raise ValueError(f"{arm}: expected one prefill and {n - 1} decode steps")
    lm = [(pair[0], end) for pair, end in zip(marks["language"], marks["logits"])]
    vit = spans("vit", 1)
    projector = spans("projector", int(arm not in ("mqt", "tokenpacker")))
    compressor = spans("compressor", {"vanilla": 0, "visionzip": 0, "cdpruner": 2}.get(arm, 1))
    vision_wrapper = spans("vision_wrapper", int(arm == "visionzip"))
    if arm == "visionzip":
        (outer_start, outer_end), = vision_wrapper
        (inner_start, inner_end), = vit
        if outer_start.elapsed_time(inner_start) < 0 or inner_end.elapsed_time(outer_end) < 0:
            raise ValueError("VisionZip inner CLIP timing escapes its enclosing tower")
        compressor = [(outer_start, inner_start), (inner_end, outer_end)]

    if check_order:
        # CUDA event timestamps share the same clock in the single-card trace.
        sequence = ([compressor[0], *projector, compressor[1]] if arm == "cdpruner"
                    else [*compressor, *projector])
        if arm == "visionzip":
            sequence = [*vision_wrapper, *projector, *lm]
        else:
            sequence = [*vit, *sequence, *lm]
        for start, end in sequence:
            if start.elapsed_time(end) < 0:
                raise ValueError(f"{arm}: reversed segment boundary")
        for (_, end), (start, _) in zip(sequence, sequence[1:]):
            if end.elapsed_time(start) < 0:
                raise ValueError(f"{arm}: overlapping segment boundaries")

    decode = sum_ms(lm[1:])
    row = dict(
        instrumented_wall_ms=wall_ms, preprocess_ms=preprocess_ms, vit_ms=sum_ms(vit),
        projector_ms=sum_ms(projector), compressor_ms=sum_ms(compressor),
        prefill_ms=sum_ms(lm[:1]), decode_ms=decode, tpot_ms=decode / (n - 1),
    )
    row["segments_ms"] = preprocess_ms + sum(row[key] for key in
        ("vit_ms", "projector_ms", "compressor_ms", "prefill_ms", "decode_ms"))
    row["wall_minus_segments_ms"] = wall_ms - row["segments_ms"]
    row["segments_residual_ms"] = abs(row["wall_minus_segments_ms"])
    return row


def trial(adapter, image, text, mode, n):
    model = adapter.model
    marks = {}
    devices = ordinals(adapter.placement)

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
            instrument_segments(adapter, stack, marks)
        if mode == "continuous":

            def begin(m, a):
                if "begin" in marks:
                    raise ValueError("Multiple vision forwards in continuous mode")
                marks["begin"] = event()

            def finish(m, a, o):
                if "end" in marks:
                    raise ValueError("Multiple logits forwards in continuous mode")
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
        row.update(segment_values(marks, adapter.arm, n, pre, total,
                                  check_order=adapter.placement != "turing-pair"))
    else:
        row["clean_ms"] = total
    return row


def timing_rows(adapter, image, text, mode, length, warmups, repeats):
    if mode in ("clean", "segments"):
        # Transformers 4.40.2 can otherwise read EOS from the model generation config.
        adapter.model.generation_config.eos_token_id = None
    for i in range(warmups + repeats):
        started = time.time()
        try:
            measured = trial(adapter, image, text, mode, length)
        except torch.OutOfMemoryError:
            phase("timing-oom", arm=adapter.arm, mode=mode, length=length,
                  iteration=i, memory=snapshot(adapter.placement))
            raise
        yield dict(iteration=i, warmup=i < warmups, **measured, started=started, ended=time.time())


def timing_stats(rows):
    formal = [row for row in rows if not row["warmup"]]
    tokens = formal[0].get("tokens")
    if tokens is not None and any(row["tokens"] != tokens for row in rows):
        raise ValueError("Greedy tokens differed across trials")
    stats = {}
    for key, value in formal[0].items():
        if key not in ("iteration", "warmup", "started", "ended") and isinstance(value, (int, float)):
            values = [row[key] for row in formal]
            q1, _, q3 = quantiles(values, n=4)
            stats[key] = dict(n=len(values), mean=mean(values), median=median(values),
                              max=max(values), sd=stdev(values), q1=q1, q3=q3)
    return stats, tokens


def reuse_probe(info, path):
    payload = path.read_bytes()
    probe = json.loads(payload)
    identity = ("arm", "question_id", "source_rgb", "question_text", "prompt", "mask", "pixels",
                "placement", "visible_uuids", "dtype", "backend", "compat")
    if any(key not in probe or probe[key] != info[key] for key in identity):
        raise ValueError("The supplied probe belongs to different inputs, model adapter, or GPU")
    if not probe.get("verified_kv") or not probe.get("attention_cuda_kernels"):
        raise ValueError("Expected a verified KV and CUDA dispatch receipt")
    fields = ("clip_sequence", "vit", "projected", "prefill_length", "visual", "cache_bytes",
              "decode_cache_bytes", "layers", "cache_length", "cache_dtype", "verified_kv",
              "first_token", "sdpa_operators", "sdpa_shapes", "llm_sdpa_dispatch", "attention_cuda_kernels")
    info.update({key: probe[key] for key in fields})
    if "cdpruner_precision" in probe:
        info["cdpruner_precision"] = probe["cdpruner_precision"]
    info["probe_receipt"] = dict(path=str(path.resolve()), sha256=hashlib.sha256(payload).hexdigest())


def run_profile(adapter, image, text, output, warmups, repeats, cases=TIMING_CASES, probe_receipt=None):
    ids, kw = inputs(adapter, image, text)
    info = profile_info(adapter.arm, "profile", 1, image, text, adapter, ids, kw)
    if probe_receipt is not None:
        reuse_probe(info, probe_receipt)
    else:
        with ExitStack() as stack:
            if hasattr(adapter.model, "vtc_check_numerics"):
                stack.enter_context(patch.object(adapter.model, "vtc_check_numerics", True))
            if adapter.arm in ("mqt", "tokenpacker"):
                _, _, projector, _ = component_shapes(adapter)
                if not all(torch.isfinite(param).all() for param in projector.parameters()):
                    raise ValueError(f"{adapter.arm}: nonfinite FP16 projector parameters")
            profile_probe(adapter.arm, adapter, ids, kw, info)
    del ids, kw
    output.with_name("probe.json").write_text(json.dumps(info, indent=2) + "\n")
    records = []
    with output.with_suffix(".jsonl").open("x", buffering=1) as stream:
        for mode, n in cases:
            rows = []
            for row in timing_rows(adapter, image, text, mode, n, warmups, repeats):
                stream.write(json.dumps(dict(mode=mode, length=n, **row)) + "\n")
                rows.append(row)
            stats, tokens = timing_stats(rows)
            records.append(dict(mode=mode, length=n, stats=stats, tokens=tokens, rows=rows))
    generated = [case for case in records if case["tokens"] is not None]
    if generated:
        reference = max(generated, key=lambda case: case["length"])["tokens"]
        for case in generated:
            if case["tokens"] != reference[:case["length"]]:
                raise ValueError(f"{adapter.arm}: greedy prefix mismatch at {case['mode']}/{case['length']}")
        if reference[0] != info["first_token"]:
            raise ValueError(f"{adapter.arm}: probe and generation chose different first tokens")
    output.write_text(json.dumps(dict(info, warmups=warmups, repeats=repeats, cases=records), indent=2) + "\n")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument(
        "mode", choices=["probe", "continuous", "clean", "segments", "counts", "profile"]
    )
    p.add_argument("length", type=int, choices=[1, 16, 64])
    p.add_argument("output", type=Path)
    p.add_argument("--warmups", type=int)
    p.add_argument("--repeats", type=int)
    p.add_argument("--case", choices=CASE_NAMES)
    p.add_argument("--probe-receipt", type=Path)
    a = p.parse_args()
    if a.probe_receipt is not None and not a.case:
        p.error("--probe-receipt requires --case")
    if a.case and a.mode != "profile":
        p.error("--case requires profile mode")
    if a.mode == "segments" and a.length == 1:
        p.error("segments requires 16 or 64")
    quick = os.environ.get("FOURIER_SHORT_PROFILE") == "1"
    warmups, repeats = (1, 3) if quick else (20, 100)
    warmups = a.warmups if a.warmups is not None else warmups
    repeats = a.repeats if a.repeats is not None else repeats
    if warmups < 0 or repeats < 2:
        p.error("Expected nonnegative warmups and at least two repeats")
    if a.mode == "profile":
        if a.length != 1:
            p.error("profile starts with a 1-token probe")
        image, text = page()
        obj = FiveArmLlava(arm=a.arm, attn_implementation="sdpa")
        cases = (CASE_NAMES[a.case],) if a.case else TIMING_CASES
        run_profile(obj, image, text, a.output, warmups, repeats, cases, a.probe_receipt)
        return
    image, text, obj, ids, kw, info = prepare(a.arm, a.mode, a.length)
    info["profile_kind"] = "smoke" if quick else "formal"
    if a.mode in ("probe", "counts"):
        if a.mode == "probe":
            profile_probe(a.arm, obj, ids, kw, info)
        else:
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
        rows = []
        with a.output.with_suffix(".csv").open("x", newline="") as f:
            for row in timing_rows(obj, image, text, a.mode, a.length, warmups, repeats):
                if not rows:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
        info["stats"], tokens = timing_stats(rows)
        if tokens is not None:
            info["tokens"] = tokens
    a.output.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
