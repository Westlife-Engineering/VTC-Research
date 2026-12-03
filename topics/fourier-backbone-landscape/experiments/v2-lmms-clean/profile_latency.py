"""Isolated fixed-length timing for the pinned V2 checkpoints."""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import patch


ROOT = Path("/root/autodl-tmp/vtc-lmms-clean")
DOCVQA = "539088ef8a8ada01ac8e2e6d4e372586748a265e"
W0 = "Qwen2.5-VL-3B-Instruct/66285546d2b821cf421d4f5eb2576359d3770cd3"
W1 = "Fourier-Qwen2.5-VL-3B-0.67/efa34af7f4a8a63503d700e5e8595235960f8a67"
FOURIER = "3e30ffa8dd24fde54f1326cacf217529344f6a16"
NATIVE_CAPS = (256, 512, 1024, 1536, 2304)
LENGTHS = (16, 64)
TIMED_REPETITIONS = 3
FACTOR = 28
PHASES = ("preprocess", "vision", "compressor", "prefill", "decode")


def resized_hw(height, width, cap):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    return smart_resize(height, width, factor=FACTOR,
                        min_pixels=NATIVE_CAPS[0] * FACTOR**2, max_pixels=cap * FACTOR**2)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def prepare(args):
    import pyarrow.parquet as pq
    from PIL import Image

    shards = sorted((args.root / "data" / "DocVQA" / DOCVQA / "DocVQA").glob("validation-*.parquet"))
    if len(shards) != 6:
        raise ValueError(f"Expected six pinned DocVQA shards, got {shards}")
    best = None
    selected = None
    seen_rows = 0
    for shard in shards:
        offset = 0
        for batch in pq.ParquetFile(shard).iter_batches(
                batch_size=8, columns=["questionId", "question", "docId", "image"]):
            for row in batch.to_pylist():
                row_index = offset
                offset += 1
                seen_rows += 1
                raw = row["image"]["bytes"]
                if not raw or not row["question"]:
                    continue
                with Image.open(BytesIO(raw)) as image:
                    width, height = image.size
                if min(width, height) < FACTOR or max(width, height) > 200 * min(width, height):
                    continue
                grids = [resized_hw(height, width, cap) for cap in NATIVE_CAPS]
                tokens = [h * w // FACTOR**2 for h, w in grids]
                rank = (all(a < b for a, b in zip(tokens, tokens[1:])), tokens[-1], width * height)
                if best is None or rank > best:
                    best = rank
                    selected = (raw, {
                        "dataset": "lmms-lab/DocVQA", "revision": DOCVQA, "split": "validation",
                        "shard": str(shard), "row_index_zero_based": row_index,
                        "doc_id": row["docId"], "question_id": row["questionId"],
                        "question": row["question"], "source_image_path": row["image"]["path"],
                        "source_sha256": sha256(raw), "source_hw": [height, width],
                        "predicted_native_tokens": dict(zip(NATIVE_CAPS, tokens)),
                    })
    if selected is None:
        raise ValueError("No usable DocVQA image")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    raw, metadata = selected
    metadata["rows_screened"] = seen_rows
    (args.output_dir / "source-image.bin").write_bytes(raw)
    text = json.dumps(metadata, ensure_ascii=False, indent=2) + "\n"
    (args.output_dir / "input.json").write_text(text, encoding="utf-8")
    print(text, end="", flush=True)


class PhaseClock:
    def __init__(self, synchronize, continue_generation, progress):
        self.synchronize = synchronize
        self.continue_generation = continue_generation
        self.progress = progress
        self.durations = {}
        self.prefill_start = None
        self.first_logits = None
        self.first_token = None
        self.token_callbacks = 0

    def mark(self):
        self.synchronize()
        return time.perf_counter_ns()

    def measure(self, phase, function, *args, **kwargs):
        if phase in self.durations:
            raise RuntimeError(f"The {phase} phase ran more than once")
        self.progress["phase"] = phase
        start = self.mark()
        output = function(*args, **kwargs)
        self.durations[phase] = (self.mark() - start) / 1e6
        if phase in {"vision", "compressor"}:
            self.durations[f"{phase}_tokens"] = output.shape[0]
            self.progress["phase"] = "multimodal_assembly"
        return output

    def after_token(self, input_ids, scores, **kwargs):
        self.token_callbacks += 1
        if self.first_token is None:
            self.first_token = self.mark()
            self.progress["phase"] = "decode"
        return self.continue_generation

    def decoder_forward(self, original, *args, **kwargs):
        if self.prefill_start is None:
            if kwargs["inputs_embeds"].shape[-2] <= 1:
                raise RuntimeError("The first decoder call must process the full prompt")
            self.progress["phase"] = "prefill"
            self.prefill_start = self.mark()
        return original(*args, **kwargs)

    def head_forward(self, original, *args, **kwargs):
        logits = original(*args, **kwargs)
        if self.first_logits is None:
            self.first_logits = self.mark()
            self.progress["phase"] = "first_token_selection"
        return logits


def configure_generation(model, processor, original):
    eos = original.eos_token_id
    forbidden = set(eos if isinstance(eos, (list, tuple)) else [eos])
    forbidden.update((processor.tokenizer.eos_token_id, processor.tokenizer.convert_tokens_to_ids("<|im_end|>")))
    forbidden.discard(None)
    if not forbidden:
        raise ValueError("No EOS token IDs found in the checkpoint or tokenizer")
    generation = deepcopy(original)
    generation.do_sample = False
    generation.temperature = None
    generation.top_p = None
    generation.top_k = None
    generation.num_beams = 1
    generation.use_cache = True
    generation.eos_token_id = None
    generation.forced_eos_token_id = None
    generation.suppress_tokens = sorted(forbidden | set(generation.suppress_tokens or []))
    if generation.repetition_penalty != 1.05:
        raise ValueError("Pinned checkpoint did not provide repetition_penalty=1.05")
    model.generation_config = generation
    return sorted(forbidden)


def load_image(raw, upsample_hw, baseline_hw):
    from PIL import Image

    with Image.open(BytesIO(raw)) as source:
        image = source.convert("RGB")
    if upsample_hw is not None:
        image = image.resize(baseline_hw[::-1], Image.Resampling.BICUBIC)
        image = image.resize(upsample_hw[::-1], Image.Resampling.BICUBIC)
    return image


def prepare_inputs(processor, image, question):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    grid = inputs.image_grid_thw.tolist()
    return inputs.to("cuda"), grid


def make_timed_visual(model, processor, clock, fourier, native_forward):
    from fourier_compressor.integrations.qwen_vl.qwen2_5 import apply_to_qwen2_5_vl

    visual = model.visual
    def timed_vision(*args, **kwargs):
        return clock.measure("vision", native_forward, *args, **kwargs)

    if not fourier:
        return timed_vision

    # The official patch captures whichever visual.forward is present at installation.
    # Install it over the measured original for this call and restore the clean patch on exit.
    with patch.object(visual, "forward", timed_vision), patch.object(visual, "_fourier_compressor_patched", False):
        apply_to_qwen2_5_vl(model, processor, ratio=2/3)
        return visual.forward


def one_request(model, processor, native_forward, image, question, length, timed, fourier, progress):
    import torch
    from fourier_compressor.integrations.qwen_vl import monkey_patch

    generation_kwargs = {"min_new_tokens": length, "max_new_tokens": length}
    progress["phase"] = "request_setup"
    if timed:
        # W1 keeps the clean official forward installed between requests. Its saved pre-patch
        # forward is used only to reconstruct the identical call with a vision boundary.
        clock = PhaseClock(torch.cuda.synchronize, torch.zeros(1, device="cuda", dtype=torch.bool), progress)
        original_compress = monkey_patch.compress_visual_output
        original_decoder = model.model.forward
        original_head = model.lm_head.forward

        def timed_compress(*args, **kwargs):
            return clock.measure("compressor", original_compress, *args, **kwargs)

        def timed_decoder(*args, **kwargs):
            return clock.decoder_forward(original_decoder, *args, **kwargs)

        def timed_head(*args, **kwargs):
            return clock.head_forward(original_head, *args, **kwargs)

        active_forward = make_timed_visual(model, processor, clock, fourier, native_forward)
        generation_kwargs["stopping_criteria"] = [clock.after_token]
    with ExitStack() as stack:
        if timed:
            stack.enter_context(patch.object(model.visual, "forward", active_forward))
            stack.enter_context(patch.object(monkey_patch, "compress_visual_output", timed_compress))
            stack.enter_context(patch.object(model.model, "forward", timed_decoder))
            stack.enter_context(patch.object(model.lm_head, "forward", timed_head))
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        reserved_before = torch.cuda.memory_reserved()
        torch.cuda.reset_peak_memory_stats()
        progress["phase"] = "preprocess"
        start = time.perf_counter_ns()
        inputs, grid = prepare_inputs(processor, image, question)
        progress["phase"] = "generation_setup" if timed else "clean_generation"
        if timed:
            preprocessed = clock.mark()
        result = model.generate(**inputs, **generation_kwargs)
        torch.cuda.synchronize()
        end = time.perf_counter_ns()
        peak = torch.cuda.max_memory_allocated()
        reserved_peak = torch.cuda.max_memory_reserved()
    n_prompt = inputs.input_ids.shape[-1]
    generated = result[0, n_prompt:].tolist()
    if len(generated) != length or set(generated).intersection(model.generation_config.suppress_tokens):
        raise RuntimeError(f"Expected {length} EOS-free tokens, got {generated}")
    compressed_grid = inputs.image_grid_thw.tolist()
    actual = int((inputs.input_ids == model.config.image_token_id).sum())
    original = math.prod(grid[0]) // 4
    if actual != math.prod(compressed_grid[0]) // 4 or (not fourier and grid != compressed_grid):
        raise RuntimeError(f"Inconsistent placeholders and processed grids: {grid}, {compressed_grid}, {actual}")
    if fourier and actual >= original:
        raise RuntimeError(f"Fourier did not reduce image tokens: {original} -> {actual}")
    row = {
        "measurement": "segmented" if timed else "clean", "output_tokens": len(generated),
        "generated_ids_sha256": sha256(json.dumps(generated).encode()),
        "grid_thw": grid[0], "compressed_grid_thw": compressed_grid[0],
        "original_visual_tokens": original, "prefix_visual_tokens": actual,
        "text_and_special_tokens": n_prompt - actual, "e2e_ms": (end - start) / 1e6,
        "baseline_alloc_bytes": before, "peak_alloc_bytes": peak, "peak_delta_bytes": peak - before,
        "baseline_reserved_bytes": reserved_before, "peak_reserved_bytes": reserved_peak,
        "peak_reserved_delta_bytes": reserved_peak - reserved_before,
    }
    if timed:
        if clock.token_callbacks != length or clock.first_token is None or clock.first_logits is None:
            raise RuntimeError(f"Expected a first-token boundary and {length} token callbacks")
        vision = clock.durations["vision"]
        compressor = clock.durations.get("compressor", 0.0)
        if clock.durations["vision_tokens"] != original:
            raise RuntimeError("Original vision tower output disagrees with pre-compression grid")
        if clock.durations.get("compressor_tokens") != (actual if fourier else None):
            raise RuntimeError("Compressor boundary disagrees with model arm or resulting token count")
        preprocess = (preprocessed - start) / 1e6
        ttft = (clock.first_token - start) / 1e6
        prefill = (clock.first_logits - clock.prefill_start) / 1e6
        decode = (end - clock.first_token) / 1e6
        residual = ttft - preprocess - vision - compressor - prefill
        if min(prefill, decode) <= 0 or residual < 0:
            raise RuntimeError(f"Invalid timing boundaries: prefill={prefill}, decode={decode}")
        row.update(preprocess_ms=preprocess, vision_ms=vision, compressor_ms=compressor,
                   prefill_ms=prefill, ttft_ms=ttft, decode_ms=decode,
                   decode_steps=length - 1, tpot_ms=decode / (length - 1),
                   first_token_selection_region_ms=(clock.first_token - clock.first_logits) / 1e6,
                   residual_ms=residual)
    return row


def run(args):
    import torch
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from fourier_compressor.integrations.qwen_vl.qwen2_5 import apply_to_qwen2_5_vl

    if transformers.__version__ != "4.51.3" or str(torch.__version__) != "2.5.1+cu124":
        raise RuntimeError(f"Wrong V2 environment: {transformers.__version__}, {torch.__version__}")
    if torch.cuda.device_count() != 1 or "RTX 4090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected one exposed RTX 4090")
    if args.upsample is not None and args.caps is not None:
        raise ValueError("Use --upsample for an isolated upper tier or --caps for original-image tiers")
    caps = [args.upsample] if args.upsample else args.caps or NATIVE_CAPS
    lengths = (args.pressure_length,) if args.upsample else LENGTHS
    if list(caps) != sorted(set(caps)):
        raise ValueError("Pass original-image caps in increasing order without duplicates")
    raw = (args.input_dir / "source-image.bin").read_bytes()
    metadata = json.loads((args.input_dir / "input.json").read_text(encoding="utf-8"))
    if sha256(raw) != metadata["source_sha256"]:
        raise ValueError("Fixed source image differs from its recorded hash")

    def record(**fields):
        stream.write(json.dumps(fields, ensure_ascii=False) + "\n")

    fourier = args.arm == "W1"
    checkpoint = args.root / "models" / (W1 if fourier else W0)
    current = {"arm": args.arm, "mode": "upsample" if args.upsample else "native"}
    progress = {"phase": "model_load"}
    with args.output.open("x", encoding="utf-8", buffering=1) as stream:
        record(kind="run", **current, source=metadata, checkpoint=str(checkpoint),
               processor_checkpoint=str(args.root / "models" / W0), fourier_revision=FOURIER,
               cuda_device=torch.cuda.get_device_name(0), torch_version=str(torch.__version__),
               transformers_version=transformers.__version__, dtype="bfloat16", attention="sdpa",
               batch_size=1, caps=caps, lengths=lengths, measured_repetitions=1 if args.upsample else TIMED_REPETITIONS,
               warmups=0 if args.upsample else 1, repetition_penalty=1.05,
               e2e_scope="decoded RGB and raw DocVQA question to GPU token IDs; excludes disk, interpolation, text decode",
               pid=os.getpid(), command=sys.argv, started_utc=datetime.now(timezone.utc).isoformat())
        try:
            if args.deadline_epoch is not None and time.time() >= args.deadline_epoch:
                record(kind="deadline", **current, phase=progress["phase"])
                return 3
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                checkpoint, local_files_only=True, torch_dtype=torch.bfloat16,
                attn_implementation="sdpa", device_map={"": "cuda:0"},
            ).eval()
            if model.dtype != torch.bfloat16 or model.config._attn_implementation != "sdpa":
                raise RuntimeError("Loaded model dtype or attention backend differs from V2")
            native_forward = model.visual.forward
            original_generation = model.generation_config
            baseline_hw = resized_hw(*metadata["source_hw"], NATIVE_CAPS[-1])
            previous_tokens = 0
            for cap in caps:
                current["cap"] = cap
                upsample_hw = None
                if args.upsample:
                    scale = math.sqrt(cap / (math.prod(baseline_hw) / FACTOR**2))
                    # Explicit two-pass interpolation from the regular 2304-cap effective image.
                    upsample_hw = tuple(int(math.floor(side * scale / FACTOR)) * FACTOR for side in baseline_hw)
                    if math.prod(upsample_hw) <= math.prod(baseline_hw):
                        raise RuntimeError("The requested upper tier did not increase effective resolution")
                expected_hw = resized_hw(*(upsample_hw or metadata["source_hw"]), cap)
                expected_tokens = math.prod(expected_hw) // FACTOR**2
                if expected_tokens <= previous_tokens:
                    record(kind="saturated", **current, previous_visual_tokens=previous_tokens,
                           candidate_original_visual_tokens=expected_tokens, candidate_hw=expected_hw)
                    break
                progress["phase"] = "processor_setup"
                processor = AutoProcessor.from_pretrained(
                    args.root / "models" / W0, local_files_only=True, use_fast=False,
                    min_pixels=NATIVE_CAPS[0] * FACTOR**2, max_pixels=cap * FACTOR**2,
                )
                if processor.image_processor.max_pixels != cap * FACTOR**2:
                    raise RuntimeError("Fresh processor ignored the requested pixel cap")
                eos = configure_generation(model, processor, original_generation)
                if fourier:
                    apply_to_qwen2_5_vl(model, processor, ratio=2/3)
                image = load_image(raw, upsample_hw, baseline_hw)
                record(kind="tier", **current, expected_hw=expected_hw, upsample_hw=upsample_hw,
                       upsample_baseline_hw=baseline_hw if args.upsample else None, suppressed_eos_ids=eos)
                repeats = (1,) if args.upsample else range(TIMED_REPETITIONS + 1)
                for length in lengths:
                    current["length"] = length
                    for repeat in repeats:
                        current["repeat"] = repeat
                        rows = {}
                        measurements = (True,) if args.upsample else ((False, True) if repeat % 2 == 0 else (True, False))
                        for timed in measurements:
                            if args.deadline_epoch is not None and time.time() >= args.deadline_epoch:
                                record(kind="deadline", **current, phase="before_request")
                                return 3
                            with torch.inference_mode():
                                row = one_request(model, processor, native_forward, image, metadata["question"],
                                                  length, timed, fourier, progress)
                            expected_grid = [1, expected_hw[0] // 14, expected_hw[1] // 14]
                            if row["grid_thw"] != expected_grid or row["original_visual_tokens"] != expected_tokens:
                                raise RuntimeError(f"Unexpected original grid: {row['grid_thw']} vs {expected_grid}")
                            record(kind="sample", **current, warmup=repeat == 0, **row)
                            rows[timed] = row
                        if not args.upsample and rows[False]["generated_ids_sha256"] != rows[True]["generated_ids_sha256"]:
                            raise RuntimeError("Instrumentation changed greedy token IDs")
                    current.pop("repeat")
                current.pop("length")
                previous_tokens = expected_tokens
        except torch.cuda.OutOfMemoryError as error:
            record(kind="oom", **current, phase=progress["phase"], error=str(error))
            raise
        except Exception as error:
            record(kind="error", **current, phase=progress["phase"], error=str(error))
            raise
        record(kind="end", **current, ended_utc=datetime.now(timezone.utc).isoformat())
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    subs = parser.add_subparsers(dest="action", required=True)
    select = subs.add_parser("prepare", help="Select one real page from the six existing DocVQA shards")
    select.add_argument("--output-dir", type=Path, required=True)
    select.set_defaults(function=prepare)
    bench = subs.add_parser("run", help="Run one arm on native tiers or on one isolated upsample tier")
    bench.add_argument("--input-dir", type=Path, required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--arm", choices=("W0", "W1"), required=True)
    bench.add_argument("--caps", type=int, nargs="+", choices=NATIVE_CAPS)
    bench.add_argument("--upsample", type=int, choices=(3072, 4096))
    bench.add_argument("--pressure-length", type=int, choices=LENGTHS, default=16)
    bench.add_argument("--deadline-epoch", type=float)
    bench.set_defaults(function=run)
    args = parser.parse_args()
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
