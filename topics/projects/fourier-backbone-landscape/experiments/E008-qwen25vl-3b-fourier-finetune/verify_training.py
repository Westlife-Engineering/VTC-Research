"""Numerical parity against pinned Fourier and acceptance of a consolidated export."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from safetensors import safe_open
import torch
from transformers import AutoConfig, AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration

from fourier_compressor.integrations.qwen_vl.helpers import compress_visual_output
from fourier_compressor.integrations.qwen_vl.monkey_patch import apply_to_qwen_vl
from export_weights import FINGERPRINT, verify_fingerprints, weight_map
from fourier_training import FourierQwenForTraining, compress_visual, compressed_grid, compression_config
from train import FourierCollator, IGNORE_INDEX, MAX_PIXELS, MIN_PIXELS, Probe, load_processor, parse_ratio, row_messages


def fixture_rows(root):
    Image.new("RGB", (140, 84), (100, 23, 200)).save(root / "rect.png")
    Image.new("RGB", (56, 56), (42, 123, 250)).save(root / "square.png")
    return [
        {"id": "single", "image": "rect.png", "conversations": [
            {"from": "human", "value": "<image>\nDescribe the image."},
            {"from": "gpt", "value": "A rectangle."},
        ]},
        {"id": "text", "conversations": [
            {"from": "system", "value": "Answer briefly."},
            {"from": "human", "value": "Repeat my word, café."},
            {"from": "gpt", "value": "café"},
        ]},
        {"id": "multi", "image": ["rect.png", "square.png"], "conversations": [
            {"from": "human", "value": "<image>\nFirst shape?"},
            {"from": "gpt", "value": "Rectangle."},
            {"from": "human", "value": "<image>\nSecond shape?"},
            {"from": "gpt", "value": "Square."},
        ]},
    ]


def verify_operator(ratio, dtype):
    # Include rectangular grids, odd inverse dimensions, temporal slices, and 1-by-1 clamping.
    grid = torch.tensor([[1, 10, 14], [2, 6, 10], [1, 2, 2]])
    tokens = sum(t * (h // 2) * (w // 2) for t, h, w in grid.tolist())
    features = torch.randn(tokens, 16, dtype=dtype, requires_grad=True)
    reference_features = features.detach().clone().requires_grad_()
    actual_grid = compressed_grid(grid, ratio)
    reference_grid = grid.clone()
    expected = compress_visual_output(reference_features, reference_grid, float(ratio), "ortho")
    result = compress_visual(features, grid, actual_grid)

    torch.testing.assert_close(actual_grid, reference_grid, rtol=0, atol=0)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    upstream_grad = torch.randn(result.shape, dtype=torch.float32)
    (expected.float() * upstream_grad).sum().backward()
    (result.float() * upstream_grad).sum().backward()
    torch.testing.assert_close(features.grad, reference_features.grad, rtol=0, atol=0)
    assert torch.isfinite(features.grad).all() and features.grad.norm() > 0
    return result.shape[0]


def tiny_config(source):
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    config.hidden_size = 32
    config.intermediate_size = 64
    config.num_attention_heads = 4
    config.num_key_value_heads = 2
    config.num_hidden_layers = 2
    config.rope_scaling["mrope_section"] = [1, 1, 2]
    config.vision_config.hidden_size = 32
    config.vision_config.intermediate_size = 64
    config.vision_config.out_hidden_size = config.hidden_size
    config.vision_config.num_heads = 4
    config.vision_config.depth = 2
    config.vision_config.fullatt_block_indexes = [1]
    config._attn_implementation = "sdpa"
    config.vision_config._attn_implementation = "sdpa"
    return config


def verify_mask(tokenizer, labels, expected):
    for row, text in zip(labels, expected, strict=True):
        supervised = tokenizer.decode(row[row.ne(IGNORE_INDEX)], skip_special_tokens=False)
        if supervised != text:
            raise AssertionError(f"Unexpected supervised span {supervised!r}; expected {text!r}")


def verify_parity(source, ratio):
    torch.manual_seed(42)
    tokens = {str(dtype): verify_operator(ratio, dtype) for dtype in (torch.bfloat16, torch.float16)}
    config = tiny_config(source)
    config.fourier_compression = compression_config(ratio)
    actual = FourierQwenForTraining(config).to(torch.bfloat16).eval()
    expected = Qwen2_5_VLForConditionalGeneration(config).to(torch.bfloat16).eval()
    expected.load_state_dict(actual.state_dict(), strict=True)
    processor = load_processor(source, 3136, 25600)
    reference_processor = load_processor(source, 3136, 25600)
    apply_to_qwen_vl(expected, reference_processor, float(ratio))
    with TemporaryDirectory(prefix="vtc-e008-parity-") as scratch:
        root = Path(scratch)
        rows = fixture_rows(root)
        collator = FourierCollator(processor, root, ratio, 256)
        batch = collator(rows)
        verify_mask(processor.tokenizer, batch["labels"], [
            "A rectangle.<|im_end|>", "café<|im_end|>", "Rectangle.<|im_end|>Square.<|im_end|>",
        ])
        _, paths1 = row_messages(rows[0])
        _, paths2 = row_messages(rows[2])
        images = []
        for path in paths1 + paths2:
            with Image.open(root / path) as image:
                images.append(image.convert("RGB"))
        text = [reference_processor.apply_chat_template(
            row_messages(row)[0], tokenize=False, add_generation_prompt=False
        ) for row in rows]
        official = reference_processor(text=text, images=images, padding=True, return_tensors="pt")
        for name in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw"):
            torch.testing.assert_close(batch[name], official[name], rtol=0, atol=0)

        original_grid = batch["image_grid_thw"].clone()
        with torch.no_grad():
            reference = expected(**official, labels=batch["labels"], use_cache=False)
            _, out_positions, out_deltas = actual.prepare_multimodal_inputs(
                batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_grid_thw"]
            )
            ref_positions, ref_deltas = expected.get_rope_index(
                official.input_ids, image_grid_thw=official.image_grid_thw, attention_mask=official.attention_mask
            )
            torch.testing.assert_close(out_positions, ref_positions, rtol=0, atol=0)
            torch.testing.assert_close(out_deltas, ref_deltas, rtol=0, atol=0)
            torch.testing.assert_close(batch["image_grid_thw"], original_grid, rtol=0, atol=0)
            logits = actual(**{k: v for k, v in batch.items() if k != "labels"})["logits"]
            torch.testing.assert_close(logits.float(), reference.logits, rtol=0, atol=0)

        actual.train()
        actual.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        loss = actual(**batch)["loss"]
        # Sparse and dense vocabulary GEMMs can round differently on the GPU.
        torch.testing.assert_close(loss, reference.loss, rtol=1e-3, atol=1e-3)
        loss.backward()
        params = dict(actual.named_parameters())
        gradients = {name: float(params[key].grad.float().norm()) for name, key in Probe.PARAMS.items()}
        assert all(torch.isfinite(torch.tensor(v)) and v > 0 for v in gradients.values()), gradients

        # A padded rank can have zero targets while the global update has real targets.
        actual.zero_grad(set_to_none=True)
        zero = actual(**collator([None]), num_items_in_batch=torch.tensor(5))["loss"]
        assert zero.item() == 0.0
        zero.backward()
        assert all(params[key].grad is not None and params[key].grad.count_nonzero() == 0
                   for key in Probe.PARAMS.values())

        actual.eval()
        text_inputs = collator([rows[1]])
        labels = text_inputs.pop("labels")
        with torch.no_grad():
            text_logits = actual(**text_inputs)["logits"]
            expected_text = expected(**text_inputs, use_cache=False).logits
        torch.testing.assert_close(text_logits, expected_text, rtol=0, atol=0)

    print(json.dumps({
        "parity": "passed", "ratio": str(ratio), "operator_tokens": tokens,
        "loss": float(loss), "official_loss": float(reference.loss), "gradient_norms": gradients,
        "pure_text_targets": int(labels.ne(IGNORE_INDEX).sum()),
    }, sort_keys=True), flush=True)


def verify_export(args):
    expected_config = compression_config(args.ratio)
    config = AutoConfig.from_pretrained(args.export, local_files_only=True)
    if config.architectures != ["Qwen2_5_VLForConditionalGeneration"] or (
        config.fourier_compression != expected_config or not config.tie_word_embeddings
    ):
        raise ValueError("Export is missing the Qwen architecture or Fourier contract")
    initial = weight_map(args.base)
    saved = weight_map(args.export)
    if set(initial) != set(saved):
        raise ValueError("Export parameter names differ from the pinned base checkpoint")
    expected = json.loads((args.export / FINGERPRINT).read_text())
    count = verify_fingerprints(args.export, expected, tied_word_embeddings=config.tie_word_embeddings)
    dtype = {"bf16": "BF16", "fp16": "F16"}[args.precision]
    for name in set(saved.values()):
        with safe_open(args.export / name, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                with safe_open(args.base / initial[key], framework="pt", device="cpu") as base_shard:
                    old_shape = base_shard.get_slice(key).get_shape()
                view = shard.get_slice(key)
                if view.get_shape() != old_shape or view.get_dtype() != dtype:
                    raise ValueError(f"Unexpected shape or dtype for {key}: {view.get_shape()}, {view.get_dtype()}")

    base_processor = load_processor(args.base, args.min_pixels, args.max_pixels)
    saved_processor = AutoProcessor.from_pretrained(args.export, local_files_only=True, use_fast=False)
    saved_tokenizer = AutoTokenizer.from_pretrained(args.export, local_files_only=True, use_fast=True)
    if base_processor.chat_template != saved_processor.chat_template or (
        saved_processor.image_processor.min_pixels, saved_processor.image_processor.max_pixels
    ) != (args.min_pixels, args.max_pixels):
        raise ValueError("Exported chat template or pixel bounds changed")
    if base_processor.tokenizer.get_vocab() != saved_tokenizer.get_vocab() or (
        base_processor.tokenizer.special_tokens_map != saved_tokenizer.special_tokens_map
    ):
        raise ValueError("Exported vocabulary or special tokens changed")

    changes = {}
    for group, key in Probe.PARAMS.items():
        with safe_open(args.base / initial[key], framework="pt", device="cpu") as base_shard:
            old = base_shard.get_tensor(key)
        with safe_open(args.export / saved[key], framework="pt", device="cpu") as shard:
            current = shard.get_tensor(key)
        if not torch.isfinite(current).all():
            raise ValueError(f"Nonfinite weights in {key}")
        changes[group] = int(current.ne(old.to(current.dtype)).sum())
        if args.require_update and not changes[group]:
            raise ValueError(f"No saved weight changed in {key}")

    result = {"verified_tensors": count, "export": str(args.export), "changed_sampled_parameters": changes}
    if args.generate:
        model, info = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            args.export, torch_dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision],
            attn_implementation="sdpa", local_files_only=True, output_loading_info=True,
        )
        if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Qwen reload did not match the export: {info}")
        model = model.to(args.device).eval()
        apply_to_qwen_vl(model, saved_processor, float(args.ratio))
        text = saved_processor.apply_chat_template([{
            "role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Name one color."}],
        }], tokenize=False, add_generation_prompt=True)
        inputs = saved_processor(
            text=[text], images=[Image.new("RGB", (224, 280), "green")], return_tensors="pt"
        ).to(args.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=2, do_sample=False)
        new_ids = output[0, inputs.input_ids.shape[1]:].tolist()
        if not new_ids:
            raise ValueError("The reloaded Fourier model generated no tokens")
        result["new_ids"] = new_ids
    print(json.dumps(result, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    parity = subcommands.add_parser("parity")
    parity.add_argument("--base", type=Path, required=True)
    parity.add_argument("--ratio", type=parse_ratio, required=True)
    export = subcommands.add_parser("export")
    export.add_argument("--base", type=Path, required=True)
    export.add_argument("--export", type=Path, required=True)
    export.add_argument("--ratio", type=parse_ratio, required=True)
    export.add_argument("--precision", choices=("bf16", "fp16"), required=True)
    export.add_argument("--min-pixels", type=int, default=MIN_PIXELS)
    export.add_argument("--max-pixels", type=int, default=MAX_PIXELS)
    export.add_argument("--require-update", action="store_true")
    export.add_argument("--generate", action="store_true")
    export.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.command == "parity":
        verify_parity(args.base, args.ratio)
    else:
        verify_export(args)


if __name__ == "__main__":
    main()
