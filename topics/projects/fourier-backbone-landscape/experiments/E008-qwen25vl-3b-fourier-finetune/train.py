"""Full-parameter Qwen2.5-VL SFT with differentiable Fourier compression."""

import argparse
from array import array
from collections import defaultdict
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
from PIL import Image
import torch
from accelerate.data_loader import SeedableRandomSampler
from torch.utils.data import Dataset, Sampler
from transformers import AutoProcessor, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
from transformers import __version__ as transformers_version
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from export_weights import FINGERPRINT, state_fingerprints, verify_fingerprints
from fourier_training import FourierQwenForTraining, MERGE_SIZE, compressed_grid, compression_config, parse_ratio

MODEL_VERSION = "4.51.3"
MIN_PIXELS = 200704
MAX_PIXELS = 1806336
ASSISTANT_START = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>"
ROLE = {"human": "user", "gpt": "assistant", "system": "system"}
RESERVED = re.compile(r"<\|[^<>\n]+\|>")
IGNORE_INDEX = -100


class Manifest(Dataset):
    def __init__(self, manifest, *, verify_length_cache=False):
        self.path = Path(manifest)
        self.offsets = array("Q")
        digest = hashlib.sha256() if verify_length_cache else None
        with self.path.open("rb") as stream:
            offset = 0
            for line in stream:
                self.offsets.append(offset)
                offset += len(line)
                if digest is not None:
                    digest.update(line)
        self.sha256 = digest.hexdigest() if digest is not None else None
        if not self.offsets:
            raise ValueError(f"Training manifest is empty: {self.path}")
        self.padding = 0

    def __len__(self):
        return len(self.offsets) + self.padding

    def __getitem__(self, index):
        if len(self.offsets) <= index < len(self):
            return None  # Virtual row with no supervised targets.
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())


class WithinUpdateLengthSampler(Sampler):
    """Group similar lengths while keeping every optimizer update's sample set fixed."""

    def __init__(self, dataset, keys, global_batch, seed):
        self.random = SeedableRandomSampler(dataset, data_seed=seed)
        self.keys = keys
        self.global_batch = global_batch

    def set_epoch(self, epoch):
        self.random.set_epoch(epoch)

    def __len__(self):
        return len(self.random)

    def __iter__(self):
        rows = iter(self.random)
        while group := list(islice(rows, self.global_batch)):
            yield from sorted(group, key=self.keys.__getitem__)


def read_length_keys(path, dataset, args):
    with np.load(path, allow_pickle=False) as cache:
        keys = cache["lengths"]
        metadata = json.loads(cache["metadata"].item())
    expected = dict(manifest_sha256=dataset.sha256, rows=len(dataset.offsets), ratio=str(args.ratio),
                    min_pixels=args.min_pixels, max_pixels=args.max_pixels,
                    image_root=str(args.image_root.resolve()))
    if (any(metadata.get(key) != value for key, value in expected.items())
            or keys.shape != (len(dataset.offsets),)
            or not np.issubdtype(keys.dtype, np.integer)
            or np.any(keys <= 0)):
        raise ValueError("Length cache does not match the training manifest and preprocessing")
    return np.pad(keys, (0, dataset.padding)).tolist()


def load_processor(model_dir, min_pixels, max_pixels):
    processor = AutoProcessor.from_pretrained(
        model_dir, local_files_only=True, use_fast=False, min_pixels=min_pixels, max_pixels=max_pixels
    )
    processor.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    if processor.image_processor.merge_size != MERGE_SIZE:
        raise ValueError("The processor must use Qwen's 2-by-2 spatial merger")
    image_processor = processor.image_processor
    if (image_processor.min_pixels, image_processor.max_pixels) != (min_pixels, max_pixels):
        raise ValueError(f"Unexpected processor resize settings: {image_processor.min_pixels, image_processor.max_pixels}")
    # from_pretrained overrides min_pixels/max_pixels after reading the base
    # size. Keep both representations in sync for serialization.
    image_processor.size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
    if not processor.tokenizer.is_fast:
        raise ValueError("The pinned Qwen fast tokenizer is required for character offsets")
    processor.tokenizer.padding_side = "right"
    return processor


def row_messages(row):
    images = row.get("image") or []
    if isinstance(images, str):
        images = [images]
    if not isinstance(images, list) or any(not isinstance(image, str) or not image for image in images):
        raise ValueError("Expected an image path, a list of image paths, or no image")

    messages = []
    consumed = 0
    expected_next = "user"
    for index, turn in enumerate(row["conversations"]):
        role = ROLE[turn["from"]]
        value = turn["value"]
        if not isinstance(value, str) or RESERVED.search(value):
            raise ValueError("Conversation values must be strings without Qwen control tokens")
        if index == 0 and role == "system":
            if "<image>" in value:
                raise ValueError("Image markers belong to user turns")
            messages.append({"role": role, "content": value})
            continue
        if role != expected_next:
            raise ValueError("Expected alternating user and assistant turns")
        expected_next = "assistant" if role == "user" else "user"
        chunks = value.split("<image>")
        if len(chunks) > 1 and role != "user":
            raise ValueError("Image markers belong to user turns")
        consumed += len(chunks) - 1
        content = []
        for position, chunk in enumerate(chunks):
            if position:
                content.append({"type": "image"})
            if chunk:
                content.append({"type": "text", "text": chunk})
        messages.append({"role": role, "content": content})

    if expected_next != "user" or not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Conversation must end with an assistant response")
    if consumed != len(images):
        raise ValueError(f"Found {consumed} image markers for {len(images)} images")
    return messages, images


class FourierCollator:
    def __init__(self, processor, image_root, ratio, max_length, probe_ids=False):
        self.probe_ids = probe_ids
        self.processor = processor
        self.image_root = Path(image_root).resolve() if image_root is not None else None
        self.ratio = ratio
        self.max_length = max_length

    def image_paths(self, names):
        for name in names:
            path = Path(name)
            if self.image_root is None or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Expected a relative image path under --image-root: {name}")
            path = (self.image_root / path).resolve()
            if not path.is_relative_to(self.image_root):
                raise ValueError(f"Image path escapes --image-root: {name}")
            yield path

    def image_inputs(self, paths, header_only):
        if not paths:
            return {}
        processor = self.processor.image_processor
        if header_only:
            rows = []
            for path in paths:
                with Image.open(path) as image:
                    h, w = smart_resize(
                        image.height, image.width,
                        factor=processor.patch_size * processor.merge_size,
                        min_pixels=processor.min_pixels, max_pixels=processor.max_pixels,
                    )
                rows.append((1, h // processor.patch_size, w // processor.patch_size))
            return {"image_grid_thw": torch.tensor(rows)}

        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        return dict(processor(images=images, return_tensors="pt"))

    def encode(self, row, *, header_only=False):
        try:
            messages, names = row_messages(row)
            image_inputs = self.image_inputs(list(self.image_paths(names)), header_only)
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            image_token = self.processor.image_token
            grid = image_inputs.get("image_grid_thw")
            if grid is not None:
                llm_grid = compressed_grid(grid, self.ratio)
                lengths = (llm_grid[:, 0] * (llm_grid[:, 1] // MERGE_SIZE) * (llm_grid[:, 2] // MERGE_SIZE))
                parts = text.split(image_token)
                if len(parts) != len(lengths) + 1:
                    raise ValueError("Rendered Qwen template has unexpected image marker count")
                text = "".join(
                    part + image_token * count for part, count in zip(parts[:-1], lengths.tolist(), strict=True)
                ) + parts[-1]

            assistant_spans = []
            for match in re.finditer(re.escape(ASSISTANT_START), text):
                start = match.end()
                stop = text.index(TURN_END, start) + len(TURN_END)
                assistant_spans.append((start, stop))
            assistant_count = sum(message["role"] == "assistant" for message in messages)
            if len(assistant_spans) != assistant_count:
                raise ValueError("Rendered Qwen template has unexpected assistant markers")

            tokenizer = self.processor.tokenizer
            tokenized = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = tokenized["input_ids"]
            if len(ids) > self.max_length:
                raise ValueError(f"Sequence has {len(ids)} tokens, above --max-seq-length={self.max_length}")
            labels = [IGNORE_INDEX] * len(ids)
            span_index = 0
            end_count = 0
            end_id = tokenizer.convert_tokens_to_ids(TURN_END)
            for index, (left, right) in enumerate(tokenized["offset_mapping"]):
                while span_index < len(assistant_spans) and left >= assistant_spans[span_index][1]:
                    span_index += 1
                if span_index == len(assistant_spans):
                    break
                start, stop = assistant_spans[span_index]
                if left < stop and right > start:
                    # The tokenizer may merge the role's trailing newline with
                    # leading answer whitespace. Keep that indivisible token.
                    if right > stop or (left < start and not text[left:start].isspace()):
                        raise ValueError("An assistant span cuts across a tokenizer boundary")
                    labels[index] = ids[index]
                    end_count += int(ids[index] == end_id)
            if end_count != len(assistant_spans) or labels[0] != IGNORE_INDEX:
                raise ValueError("Missing supervised Qwen turn terminator or invalid first-token label")

            if grid is not None:
                image_count = ids.count(tokenizer.convert_tokens_to_ids(image_token))
                if image_count != int(lengths.sum()):
                    raise ValueError("Tokenized image placeholder count differs from compressed grid")
            return {"input_ids": ids, "labels": labels, **image_inputs}
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise ValueError(f"Training row {row.get('id', '<no id>')}: {error}") from error

    def __call__(self, examples):
        synthetic = {"input_ids": [self.processor.tokenizer.eos_token_id], "labels": [IGNORE_INDEX]}
        encoded = [self.encode(example) if example is not None else synthetic for example in examples]
        text = [{"input_ids": example["input_ids"]} for example in encoded]
        batch = dict(self.processor.tokenizer.pad(text, padding=True, return_tensors="pt"))
        length = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([
            example["labels"] + [IGNORE_INDEX] * (length - len(example["labels"]))
            for example in encoded
        ])
        for key in ("pixel_values", "image_grid_thw"):
            tensors = [example[key] for example in encoded if key in example]
            if tensors:
                batch[key] = torch.cat(tensors, dim=0)
        if self.probe_ids:
            batch["_row_ids"] = [row["id"] if row is not None else None for row in examples]
        return batch


def emit(event, *, evidence=None, **fields):
    line = json.dumps({"event": event, **fields}, allow_nan=False) + "\n"
    if evidence is not None:
        with evidence.open("a") as stream:
            stream.write(line)
    sys.stdout.write(line)
    sys.stdout.flush()


def finite_or_none(value):
    return value if value is not None and math.isfinite(value) else None


class UpdateAudit(TrainerCallback):
    """Reject a formal run that silently consumes an overflowed accumulation group."""

    def on_step_end(self, args, state, control, optimizer, **kwargs):
        zero = getattr(optimizer, "optimizer", optimizer)
        skipped = bool(zero.overflow)
        norm = finite_or_none(float(zero._global_grad_norm))
        if state.is_world_process_zero:
            emit("formal_update", evidence=Path(args.output_dir) / "optimizer-updates.jsonl",
                 step=state.global_step, overflow=skipped, loss_scale=float(zero.loss_scale),
                 global_grad_norm_unclipped=norm)
        if skipped or norm is None:
            raise FloatingPointError(f"Rejected optimizer boundary {state.global_step}: overflow={skipped}, norm={norm}")


class Probe(TrainerCallback):
    PARAMS = {
        "vit": "visual.patch_embed.proj.weight",
        "merger": "visual.merger.mlp.2.weight",
        "llm": "model.layers.0.self_attn.q_proj.weight",
    }

    def __init__(self, ratio, args, zero_stage):
        self.ratio = ratio
        self.zero_stage = zero_stage
        self.handles = []
        self.device, self.rank = args.device, args.process_index
        self.step = None
        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.evidence = output / f"probe-rank-{self.rank:02d}.jsonl"
        self.evidence.touch(exist_ok=False)

    def on_train_begin(self, args, state, control, model, **kwargs):
        params = dict(model.named_parameters())
        self.params = {group: params[name] for group, name in self.PARAMS.items()}
        self.optimizer = getattr(kwargs["optimizer"], "optimizer", kwargs["optimizer"])
        for group, param in self.params.items():
            self.handles.append(param.register_hook(self.gradient_hook(group)))

    def master_samples(self):
        from deepspeed.utils import safe_get_local_fp32_param

        samples = {}
        for group, param in self.params.items():
            if self.zero_stage == 2:
                # DeepSpeed 0.16.4 links each locally owned ZeRO-2 fragment to
                # its master storage. Some ranks own no part of this tensor.
                mapping = param._hp_mapping
                if mapping is None:
                    continue
                shard = mapping.get_hp_fragment()
            else:
                shard = safe_get_local_fp32_param(param)
            if shard is None or shard.dtype != torch.float32:
                raise RuntimeError(f"Cannot read ZeRO-{self.zero_stage} FP32 master shard for {group}")
            count = min(512, shard.numel())
            stride = max(1, shard.numel() // count)
            samples[group] = shard.detach().reshape(-1)[::stride][:count].clone()
        return samples

    def gradient_hook(self, group):
        def observe(gradient):
            self.gradients[group].append(gradient.detach().float().norm())
        return observe

    def on_step_begin(self, args, state, control, **kwargs):
        self.step = state.global_step + 1
        self.gradients = defaultdict(list)
        self.batch_sizes, self.lengths, self.targets, self.row_ids = [], [], [], []
        self.unpadded_tokens = []
        self.original_tokens, self.compressed_tokens = [], []
        self.before = self.master_samples()
        self.lr = {group["name"]: group["lr"] for group in self.optimizer.param_groups}
        self.old_loss_scale = float(self.optimizer.loss_scale)
        torch.cuda.synchronize(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)
        emit("probe_step_start", evidence=self.evidence, rank=self.rank, step=self.step)
        self.started_epoch = time.time()
        self.started = time.monotonic()

    def observe_batch(self, inputs):
        self.row_ids.extend(inputs.pop("_row_ids"))
        self.batch_sizes.append(inputs["input_ids"].shape[0])
        self.lengths.append(inputs["input_ids"].shape[1])
        self.targets.append(inputs["labels"].ne(IGNORE_INDEX).sum())
        self.unpadded_tokens.append(inputs["attention_mask"].sum())
        grid = inputs.get("image_grid_thw")
        if grid is not None:
            self.original_tokens.append((grid[:, 0] * (grid[:, 1] // MERGE_SIZE) * (grid[:, 2] // MERGE_SIZE)).sum())
            grid = compressed_grid(grid, self.ratio)
            self.compressed_tokens.append((grid[:, 0] * (grid[:, 1] // MERGE_SIZE) * (grid[:, 2] // MERGE_SIZE)).sum())

    def memory(self):
        if not torch.cuda.is_initialized():
            return {}
        return {
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
        }

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize(self.device)
        elapsed = time.monotonic() - self.started
        grad_norm = {
            name: [float(value) for value in self.gradients[name]]
            for name in self.PARAMS
        }
        after = self.master_samples()
        change = {group: float((after[group] - self.before[group]).abs().max()) if group in after else 0.0
                  for group in self.PARAMS}
        overflow = bool(getattr(self.optimizer, "overflow", False))
        unclipped = float(self.optimizer._global_grad_norm) if not overflow else None
        clip_coeff = (max(1.0, (unclipped + 1e-6) / args.max_grad_norm)
                      if finite_or_none(unclipped) is not None else None)
        emit(
            "probe_step_end",
            evidence=self.evidence,
            rank=self.rank, step=state.global_step, seconds=elapsed, **self.memory(),
            started_epoch=self.started_epoch, ended_epoch=self.started_epoch + elapsed,
            row_ids=self.row_ids, per_micro_samples=self.batch_sizes, per_micro_padded_length=self.lengths,
            assistant_targets=sum(map(int, self.targets)),
            unpadded_input_tokens=sum(map(int, self.unpadded_tokens)), sampled_master_groups=sorted(after),
            original_visual_tokens=sum(map(int, self.original_tokens)),
            compressed_visual_tokens=sum(map(int, self.compressed_tokens)),
            gradient_norms={name: [finite_or_none(value) for value in values] for name, values in grad_norm.items()},
            loss_scale_before=self.old_loss_scale,
            loss_scale_after=float(self.optimizer.loss_scale), overflow=overflow,
            global_grad_norm_unclipped=finite_or_none(unclipped),
            global_grad_norm_clipped=unclipped / clip_coeff if clip_coeff is not None else None,
            learning_rates=self.lr, master_abs_max_delta={name: finite_or_none(value) for name, value in change.items()},
        )
        self.step = None
        if unclipped is not None and not math.isfinite(unclipped):
            raise RuntimeError(f"Nonfinite global gradient norm on rank {self.rank}")
        if not all(math.isfinite(value) for value in change.values()):
            raise RuntimeError(f"Nonfinite FP32 master parameter delta on rank {self.rank}")
        for name, values in grad_norm.items():
            if not values or (not overflow and not all(math.isfinite(value) for value in values)):
                raise RuntimeError(f"Missing or nonfinite {name} gradient on rank {self.rank}")

    def on_train_end(self, args, state, control, **kwargs):
        for handle in self.handles:
            handle.remove()


class FourierTrainer(Trainer):
    def __init__(self, *args, merger_learning_rate, optimizer_offload, probe=None, length_keys=None, **kwargs):
        self.length_keys = length_keys
        self.merger_learning_rate = merger_learning_rate
        self.optimizer_offload = optimizer_offload
        self.probe = probe
        super().__init__(*args, **kwargs)

    def _get_train_sampler(self):
        if self.length_keys is None:
            return super()._get_train_sampler()
        batch = self.args.train_batch_size * self.args.world_size * self.args.gradient_accumulation_steps
        return WithinUpdateLengthSampler(self.train_dataset, self.length_keys, batch, self.args.data_seed)

    def _load_rng_state(self, checkpoint):
        # 4.51.3 loads RNG state with weights_only=True but only applies this
        # NumPy RNG allowlist on PyTorch >=2.6. The same reader is active in 2.5.
        if torch.__version__.startswith("2.5."):
            core = np._core if int(np.__version__.split(".")[0]) >= 2 else np.core
            allowed = [core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))]
            with torch.serialization.safe_globals(allowed):
                return super()._load_rng_state(checkpoint)
        return super()._load_rng_state(checkpoint)

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer
        with_decay = set(self.get_decay_parameter_names(self.model))
        groups = defaultdict(list)
        for name, param in self.model.named_parameters():
            is_merger = name.startswith("visual.merger.")
            lr = self.merger_learning_rate if is_merger else self.args.learning_rate
            decay = self.args.weight_decay if name in with_decay else 0.0
            groups[("merger" if is_merger else "vit_llm", lr, decay)].append(param)
        if self.optimizer_offload:
            from deepspeed.ops.adam import DeepSpeedCPUAdam

            optimizer_class = DeepSpeedCPUAdam
        else:
            optimizer_class = torch.optim.AdamW
        self.optimizer = optimizer_class([
            {"params": params, "name": name, "lr": lr, "weight_decay": decay}
            for (name, lr, decay), params in groups.items()
        ], betas=(self.args.adam_beta1, self.args.adam_beta2), eps=self.args.adam_epsilon)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.probe:
            self.probe.observe_batch(inputs)
        return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--deepspeed", type=Path)
    parser.add_argument("--ratio", type=parse_ratio, default=parse_ratio("2/3"))
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="bf16")
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-seq-length", type=int, required=True)
    parser.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
    parser.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--merger-learning-rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--weight-decay", type=float, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--length-cache", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--preflight", action="store_true", help="Scan exact token lengths using image headers")
    args = parser.parse_args()

    if args.max_seq_length < 2 or not 0 < args.min_pixels <= args.max_pixels:
        parser.error("Sequence and pixel limits must be positive and ordered")
    if not args.preflight and (args.output_dir is None or args.deepspeed is None):
        parser.error("Training requires --output-dir and --deepspeed")
    if args.probe and args.max_steps <= 0:
        parser.error("--probe requires a positive --max-steps")
    if args.probe and args.resume_from_checkpoint:
        parser.error("--probe starts from the pinned input checkpoint")
    return args


def main():
    args = arguments()
    if transformers_version != MODEL_VERSION:
        raise RuntimeError(f"Expected transformers {MODEL_VERSION}, got {transformers_version}")
    processor = load_processor(args.model_dir, args.min_pixels, args.max_pixels)
    dataset = Manifest(args.train_manifest, verify_length_cache=args.length_cache is not None)
    collator = FourierCollator(processor, args.image_root, args.ratio, args.max_seq_length, probe_ids=args.probe)
    if args.preflight:
        maximum = (0, None)
        for row in dataset:
            encoded = collator.encode(row, header_only=True)
            length = len(encoded["input_ids"])
            if length > maximum[0]:
                maximum = (length, row.get("id"))
        emit("preflight_passed", samples=len(dataset), max_length=maximum[0], max_length_id=maximum[1])
        return

    if not torch.cuda.is_available():
        raise RuntimeError("This ZeRO training entrypoint requires CUDA")
    ds_config = json.loads(args.deepspeed.read_text())
    zero = ds_config["zero_optimization"]
    zero_stage = zero["stage"]
    if zero_stage not in (2, 3) or ds_config.get("optimizer") is not None:
        raise ValueError("Expected ZeRO-2 or ZeRO-3 with the Python-defined optimizer groups")
    if zero_stage == 3 and not args.probe and not zero.get("stage3_gather_16bit_weights_on_model_save"):
        raise ValueError("Model export requires ZeRO-3 16-bit weight gathering")
    optimizer_offload = zero.get("offload_optimizer", {}).get("device") == "cpu"

    if (args.output_dir / "export").exists() or (args.output_dir.exists()
        and any(args.output_dir.glob("checkpoint-*")) and not args.resume_from_checkpoint):
        raise ValueError(f"Output directory already contains an export or checkpoint: {args.output_dir}")
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        deepspeed=str(args.deepspeed),
        per_device_train_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        fp16=args.precision == "fp16",
        bf16=args.precision == "bf16",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        save_strategy="no" if args.probe else "steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_safetensors=True,
        report_to="none",
        logging_steps=1,
        logging_nan_inf_filter=False,
        remove_unused_columns=False,
        dataloader_num_workers=args.workers,
        average_tokens_across_devices=True,
        seed=args.seed,
        data_seed=args.seed,
    )
    global_batch = args.micro_batch_size * args.gradient_accumulation_steps * training_args.world_size
    # Trainer 4.51.3 uses a global row count to size the final local accumulation
    # group. Full groups also preserve exact update boundaries when resuming.
    real_rows = len(dataset)
    dataset.padding = -real_rows % global_batch
    length_keys = read_length_keys(args.length_cache, dataset, args) if args.length_cache else None
    set_seed(args.seed)
    model = FourierQwenForTraining.from_pretrained(
        args.model_dir, torch_dtype=getattr(torch, "float16" if args.precision == "fp16" else "bfloat16"),
        attn_implementation="sdpa", local_files_only=True,
    )
    model.config.fourier_compression = compression_config(args.ratio)
    if not all(param.requires_grad for param in model.parameters()):
        raise RuntimeError("Expected every model parameter to be trainable")

    probe = Probe(args.ratio, training_args, zero_stage) if args.probe else None
    trainer = FourierTrainer(
        model=model, args=training_args, train_dataset=dataset, data_collator=collator,
        processing_class=processor, callbacks=[probe] if probe else [UpdateAudit()],
        merger_learning_rate=args.merger_learning_rate, optimizer_offload=optimizer_offload, probe=probe,
        length_keys=length_keys,
    )
    emit(
        "training_ready", evidence=probe.evidence if probe is not None else None,
        rank=training_args.process_index, world_size=training_args.world_size,
        rows=real_rows, tail_padding_rows=dataset.padding, ratio=str(args.ratio), precision=args.precision,
        optimizer="DeepSpeedCPUAdam" if optimizer_offload else "AdamW",
        learning_rate=args.learning_rate, merger_learning_rate=args.merger_learning_rate,
        global_batch=global_batch, zero_stage=zero_stage, group_by_length=length_keys is not None,
    )
    try:
        trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    except Exception as error:
        if probe is not None:
            emit("probe_failed", evidence=probe.evidence, rank=training_args.process_index, step=probe.step,
                 error=str(error), **probe.memory())
        raise
    if args.probe:
        return

    export_dir = args.output_dir / "export"
    staging = args.output_dir / f".export-step-{trainer.state.global_step}"
    if staging.exists():
        raise ValueError(f"Interrupted export directory already exists: {staging}")
    state_dict = trainer.accelerator.get_state_dict(trainer.deepspeed)
    if training_args.should_save:
        tied = model.config.tie_word_embeddings
        expected = state_fingerprints(state_dict, tied_word_embeddings=tied)
        model.save_pretrained(staging, state_dict=state_dict, safe_serialization=True)
        del state_dict
        processor.save_pretrained(staging)
        config_path = staging / "config.json"
        config = json.loads(config_path.read_text())
        config["architectures"] = ["Qwen2_5_VLForConditionalGeneration"]
        config_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        count = verify_fingerprints(staging, expected, tied_word_embeddings=tied)
        encoded = (json.dumps(expected, indent=2, sort_keys=True) + "\n").encode()
        (staging / FINGERPRINT).write_bytes(encoded)
        staging.rename(export_dir)
        emit("export_saved", step=trainer.state.global_step, path=str(export_dir), verified_tensors=count,
             fingerprint_sha256=hashlib.sha256(encoded).hexdigest())
    trainer.accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
