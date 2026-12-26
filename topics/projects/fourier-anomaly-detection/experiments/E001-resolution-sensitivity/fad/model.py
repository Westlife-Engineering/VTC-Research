"""Frozen Qwen2.5-VL vision matching and independent two-image language readouts."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from .geometry import Geometry, MERGE, PATCH, prepare


BLOCKS = (8, 16, 24, 32)
LAYER_KEYS = (*BLOCKS, "merger")
MATCH_BLOCK = 1024
YES_NO = (9454, 2753)
IMAGE_TOKEN = 151655
EOS = (151645, 151643)
PROMPT = (
    "The first image shows a normal reference.",
    "The second image is the product to inspect.",
    "Does the second image show a defective product or surface? Answer Yes or No only.",
)


def _section(stage, label):
    return nullcontext() if stage is None else stage(label)


def _finite(tensor, name):
    # A CUDA check can be enqueued without adding a sync to the wall-time path.
    torch._assert_async(torch.isfinite(tensor).all(), f"Non-finite {name}")


def _strict_precision():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _runtime():
    import transformers
    from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

    if transformers.__version__ != "4.49.0" or torch.__version__.split("+")[0] != "2.4.1":
        raise RuntimeError("E001 requires Torch 2.4.1 and Transformers 4.49.0")
    return AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration, Qwen2_5_VisionTransformerPretrainedModel


def _model_device(device, dtype):
    device = torch.device(device)
    dtype = torch.bfloat16 if dtype is None else dtype
    if device.type == "cuda":
        if dtype != torch.bfloat16 or torch.__version__ != "2.4.1+cu121":
            raise RuntimeError("E001 CUDA runs require Torch 2.4.1+cu121 and BF16")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    elif device.type != "cpu" or dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Expected CUDA BF16 or CPU BF16/FP32")
    _strict_precision()
    return device, dtype


def _processor(path):
    auto, _, _, _ = _runtime()
    processor = auto.from_pretrained(path, local_files_only=True, use_fast=False)
    p = processor.image_processor
    if (p.patch_size, p.merge_size, p.temporal_patch_size) != (PATCH, 2, 2):
        raise ValueError("Unexpected Qwen processor patch size or merger")
    return processor


def _pixel_geometry(batch, metas):
    expected = [(1, *meta.grid_shape(PATCH)) for meta in metas]
    grid, pixels = batch["image_grid_thw"], batch["pixel_values"]
    patches = sum(h * w for _, h, w in expected)
    if (grid.dtype != torch.long or grid.tolist() != [list(row) for row in expected]
            or pixels.shape != (patches, 3 * 2 * PATCH**2) or pixels.dtype != torch.float32):
        raise ValueError(f"Processor changed the prescribed image grids; expected {expected}")
    _finite(pixels, "processor pixels")
    return pixels, grid


def _vision_weights(path, target, *, device, dtype):
    """Load the pinned visual tensors alone from the checkpoint's safetensor index."""
    from safetensors import safe_open

    shards = defaultdict(list)
    index = path / "model.safetensors.index.json"
    if index.is_file():
        names = json.loads(index.read_text())["weight_map"]
        for key, shard in names.items():
            if key.startswith("visual."):
                shards[shard].append(key)
    else:
        shard = "model.safetensors"
        with safe_open(path / shard, framework="pt", device="cpu") as source:
            shards[shard] = [key for key in source.keys() if key.startswith("visual.")]

    expected = target.state_dict()
    if {key.removeprefix("visual.") for keys in shards.values() for key in keys} != set(expected):
        raise ValueError("Checkpoint visual tensor names do not match the official visual tower")
    state = {}
    for shard, keys in sorted(shards.items()):
        with safe_open(path / shard, framework="pt", device="cpu") as source:
            for key in keys:
                local = key.removeprefix("visual.")
                weight = source.get_tensor(key)
                if weight.shape != expected[local].shape or not weight.is_floating_point():
                    raise ValueError(f"Invalid visual checkpoint tensor {key}")
                state[local] = weight.to(device=device, dtype=dtype)
    target.load_state_dict(state, strict=True, assign=True)
    # Model buffers preserve the official constructor precision, including RoPE FP32.
    target.to(device=device)


def _validate_vision(tower, dtype, device):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionSdpaAttention

    if (tower.training or tower.patch_size != PATCH or tower.spatial_merge_size != 2
            or len(tower.blocks) != 32 or tower.window_size != 112 or tower.config.temporal_patch_size != 2
            or tower.fullatt_block_indexes != [7, 15, 23, 31]
            or any(not isinstance(block.attn, Qwen2_5_VLVisionSdpaAttention) for block in tower.blocks)
            or any(p.dtype != dtype or p.device != device for p in tower.parameters())):
        raise ValueError("Expected the 32-block Qwen2.5-VL SDPA vision tower")


def raster_patches(raw: torch.Tensor, order: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Undo Qwen's window permutation and expand each merge cell to raster patches."""
    h, w = shape
    cells = h * w
    if (raw.ndim != 2 or raw.shape[0] != 4 * cells or order.shape != (cells,)
            or order.dtype != torch.long or raw.device != order.device):
        raise ValueError("Qwen patch/window grid mismatch")
    inverse = order.argsort()
    torch._assert_async(
        (order[inverse] == torch.arange(cells, device=order.device)).all(), "Invalid Qwen window permutation"
    )
    return raw.reshape(cells, 4, raw.shape[-1])[inverse].reshape(h, w, 2, 2, -1).transpose(1, 2).reshape(
        2 * h, 2 * w, raw.shape[-1]
    )


def _unit(rows):
    rows = rows.float()
    _finite(rows, "visual features")
    norms = torch.linalg.vector_norm(rows, dim=-1, keepdim=True)
    _finite(norms, "visual feature norms")
    return rows / norms.clamp_min(1e-8)


@dataclass(frozen=True)
class Features:
    meta: Geometry
    layers: dict[int | str, torch.Tensor]


class Vision:
    """Direct, full forward of the official tower without instantiating the LLM."""

    def __init__(self, path, device="cuda", dtype=None):
        from accelerate import init_empty_weights

        _, config_cls, _, tower_cls = _runtime()
        self.device, self.dtype = _model_device(device, dtype)
        path = Path(path)
        self.processor = _processor(path)
        config = config_cls.from_pretrained(path, local_files_only=True).vision_config
        config._attn_implementation = "sdpa"
        with init_empty_weights():
            tower = tower_cls(config)
        _vision_weights(path, tower, device=self.device, dtype=self.dtype)
        self.tower = tower.eval()
        _validate_vision(self.tower, self.dtype, self.device)

    @torch.inference_mode()
    def encode(self, rgb, arm, layers, *, stage=None):
        layers = tuple(layers)
        if not layers or len(set(layers)) != len(layers) or any(key not in LAYER_KEYS for key in layers):
            raise ValueError(f"Invalid visual layers: {layers}")
        with _section(stage, "preprocess"):
            image, meta = prepare(rgb, arm)
            batch = self.processor.image_processor(images=[image], do_resize=False, return_tensors="pt")
            pixels, grid = _pixel_geometry(batch, [meta])
            order = self.tower.get_window_index(grid)[0].to(self.device) if any(k in BLOCKS for k in layers) else None
            pixels = pixels.to(device=self.device, dtype=self.dtype)
            grid = grid.to(self.device)

        with _section(stage, "vision"):
            taps = {}

            def capture(layer):
                def save(_module, _args, output):
                    taps[layer] = output
                return save

            handles = [
                self.tower.blocks[key - 1].register_forward_hook(capture(key))
                for key in layers if key in BLOCKS
            ]
            try:
                merged = self.tower(pixels, grid_thw=grid)
            finally:
                for handle in handles:
                    handle.remove()

        with _section(stage, "features"):
            cell_shape = meta.grid_shape(MERGE)
            if merged.shape != (meta.rows, self.tower.config.out_hidden_size):
                raise ValueError("Visual merger returned the wrong number of raster features")
            features = {}
            for key in layers:
                if key == "merger":
                    raw, step = merged.reshape(*cell_shape, -1), MERGE
                else:
                    if taps[key].shape != (4 * meta.rows, self.tower.config.hidden_size):
                        raise ValueError(f"Visual block {key} returned the wrong feature shape")
                    raw, step = raster_patches(taps[key], order, cell_shape), PATCH
                if raw.device != self.device or raw.dtype != self.dtype:
                    raise ValueError(f"Visual block {key} changed device or dtype")
                _finite(raw, f"layer {key}")
                valid_height, valid_width = _valid_shape(meta, step)
                features[key] = _unit(raw[:valid_height, :valid_width].reshape(-1, raw.shape[-1]))
        return Features(meta, features)


def _valid_shape(meta, step):
    return (meta.effective_height + step - 1) // step, (meta.effective_width + step - 1) // step


def _distance(query, reference, block=MATCH_BLOCK):
    if (query.ndim != 2 or reference.ndim != 2 or query.shape[1] != reference.shape[1]
            or query.size(0) == 0 or reference.size(0) == 0 or block < 1
            or query.device != reference.device or query.dtype != torch.float32 or reference.dtype != torch.float32):
        raise ValueError("Expected non-empty colocated FP32 query and reference features")
    if torch.get_float32_matmul_precision() != "highest" or torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError("E001 distance requires exact FP32 matmul with TF32 disabled")
    if torch.is_autocast_enabled(query.device.type):
        raise RuntimeError("E001 distance does not support autocast")
    scores = []
    for q in query.split(block):
        best = q.new_full((len(q),), -torch.inf)
        for ref in reference.split(block):
            best = torch.maximum(best, (q @ ref.T).amax(dim=1))
        _finite(best, "maximum cosine")
        scores.append(1.0 - best.clamp(-1.0, 1.0))
    return torch.cat(scores)


@torch.inference_mode()
def match(query: Features, ref: Features, *, stage=None, return_grids=True):
    """Compare layer-local valid rows. Fully padded cells carry a zero sentinel in raw grids."""
    if not query.layers.keys() <= ref.layers.keys() or not query.layers:
        raise ValueError("Reference lacks a requested vision layer")

    with _section(stage, "match"):
        native = {}
        for key, features in query.layers.items():
            if key not in LAYER_KEYS:
                raise ValueError(f"Unsupported visual layer: {key}")
            step = MERGE if key == "merger" else PATCH
            h, w = _valid_shape(query.meta, step)
            rh, rw = _valid_shape(ref.meta, step)
            if features.size(0) != h * w or ref.layers[key].size(0) != rh * rw:
                raise ValueError(f"Layer {key} features do not match the valid grid")
            native[key] = (_distance(features, ref.layers[key]).reshape(h, w), step)

        if 32 in native and "merger" in native:
            patch, _ = native[32]
            # Cosine distances are non-negative, so zero fill is neutral under max pooling.
            pooled = torch.nn.functional.max_pool2d(patch[None, None], 2, stride=2, ceil_mode=True)[0, 0]
            native["32_pool"] = pooled, MERGE

        readings = {}
        for key, (valid, step) in native.items():
            flattened = valid.flatten()
            k = (len(flattened) + 99) // 100
            top = flattened.topk(k, sorted=False).values
            readings[key] = (valid, step, torch.stack((top.mean(), top.amax())))

    with _section(stage, "host"):
        outputs = {}
        for key, (valid, step, readings_gpu) in readings.items():
            score, maximum = readings_gpu.tolist()
            grid = None
            if return_grids:
                grid = np.zeros(query.meta.grid_shape(step), dtype=np.float32)
                grid[:valid.shape[0], :valid.shape[1]] = valid.cpu().numpy()
            outputs[key] = grid, score, maximum
    return outputs


@dataclass(frozen=True)
class LanguageInput:
    ids: torch.Tensor
    mask: torch.Tensor
    pixels: torch.Tensor
    grid: torch.Tensor
    metas: tuple[Geometry, Geometry]
    template: str
    starts: tuple[int, int]


def _language_input(processor, rgb, reference, arm):
    if arm not in ("L", "S", "M", "H", "U"):
        raise ValueError(f"Unsupported language arm: {arm}")
    first, reference_meta = prepare(reference, "M")
    second, query_meta = prepare(rgb, arm)
    images = [first, second]
    metas = (reference_meta, query_meta)
    parts = [{"type": "text", "text": PROMPT[0]}, {"type": "image"},
             {"type": "text", "text": PROMPT[1]}, {"type": "image"},
             {"type": "text", "text": PROMPT[2]}]
    # 4.49.0 ProcessorMixin does not forward add_vision_id to the tokenizer.
    # Render the original checkpoint template through its underlying tokenizer.
    tok = processor.tokenizer
    template = tok.apply_chat_template(
        [{"role": "user", "content": parts}], chat_template=processor.chat_template,
        tokenize=False, add_vision_id=True, add_generation_prompt=True,
    )
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    prefix, middle, suffix = template.split(marker)
    if (not prefix.endswith(PROMPT[0] + "Picture 1: ") or middle != PROMPT[1] + "Picture 2: "
            or not suffix.startswith(PROMPT[2]) or not template.endswith("<|im_start|>assistant\n")):
        raise ValueError("Pinned template did not produce the prescribed reference/query/answer order")
    batch = processor(text=[template], images=images, do_resize=False, return_tensors="pt")
    pixels, grid = _pixel_geometry(batch, metas)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    if ids.ndim != 2 or ids.shape[0] != 1 or mask.shape != ids.shape or not (mask == 1).all():
        raise ValueError("Expected an unpadded, single-turn language input")
    values = ids[0].tolist()
    start_id, end_id = 151652, 151653
    starts = tuple(i + 1 for i, token in enumerate(values) if token == start_id)
    if (len(starts) != 2 or values.count(IMAGE_TOKEN) != sum(meta.rows for meta in metas)
            or values.count(end_id) != len(starts)):
        raise ValueError("Incorrect count of image spans or tokens")
    for start, meta in zip(starts, metas):
        end = start + meta.rows
        if values[start:end] != [IMAGE_TOKEN] * meta.rows or values[end:end + 1] != [end_id]:
            raise ValueError("Incorrect image span length or image ordering")

    unexpanded = tok.encode(template, add_special_tokens=False)
    if values[-5:] != unexpanded[-5:]:
        raise ValueError("Assistant prefix changed after image placeholder expansion")
    for text, expected in zip(("Yes", "No"), YES_NO):
        encoded = tok.encode(template + text, add_special_tokens=False)
        if tok.encode(text, add_special_tokens=False) != [expected] or encoded != unexpanded + [expected]:
            raise ValueError(f"{text!r} is not the pinned first-answer token")
    return LanguageInput(ids, mask, pixels, grid, metas, template, starts), images


def _positions(input, official_index):
    return official_index(input.ids, image_grid_thw=input.grid, attention_mask=input.mask)


def _confirm_language(input, images, processor, position_index):
    offset = 0
    for image, meta in zip(images, input.metas):
        solo = processor.image_processor(images=[image], do_resize=False, return_tensors="pt")
        pixels, _ = _pixel_geometry(solo, [meta])
        end = offset + len(pixels)
        if not torch.equal(pixels, input.pixels[offset:end]):
            raise ValueError("Single-image pixel values differ from the ordered double-image slice")
        offset = end

    position, delta = _positions(input, position_index)
    expected = torch.empty_like(position[:, 0])
    next_position = previous_end = 0
    for start, meta in zip(input.starts, input.metas):
        text = torch.arange(next_position, next_position + start - previous_end)
        expected[:, previous_end:start] = text
        next_position += len(text)
        h, w = meta.grid_shape(MERGE)
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        end = start + meta.rows
        expected[:, start:end] = torch.stack((torch.zeros(meta.rows, dtype=torch.long), y.flatten(), x.flatten())) + next_position
        next_position += max(h, w)
        previous_end = end
    expected[:, previous_end:] = torch.arange(next_position, next_position + input.ids.shape[1] - previous_end)
    if (not torch.equal(position[:, 0], expected)
            or delta.tolist() != [[int(expected.max()) + 1 - input.ids.shape[1]]]):
        raise ValueError("Official multimodal positions differ from the ordered raster spans")
    return dict(template=input.template, input_ids=input.ids[0].tolist(),
                grid=input.grid.tolist(), image_span_starts=input.starts,
                image_rows=[meta.rows for meta in input.metas],
                pixel_shape=list(input.pixels.shape), rope_delta=int(delta.item()),
                last_position=position[:, 0, -1].tolist(), yes_no_token_ids=list(YES_NO))


def precheck_language(path, rgb, reference, arm):
    """Verify the checkpoint processor, double-image pixels and official M-RoPE on CPU."""
    _, config_cls, model_cls, _ = _runtime()
    config = config_cls.from_pretrained(path, local_files_only=True)
    processor = _processor(path)
    input, images = _language_input(processor, rgb, reference, arm)

    def position_index(*args, **kwargs):
        return model_cls.get_rope_index(SimpleNamespace(config=config), *args, **kwargs)

    return _confirm_language(input, images, processor, position_index)


def answer_label(text):
    normalized = text.strip().removesuffix(".").casefold()
    return {"yes": 1, "no": 0}.get(normalized)


def _check_generation_scores(_ids, scores):
    _finite(scores, "greedy generation scores")
    return scores


@contextmanager
def _generation_stages(model, stage):
    if stage is None:
        yield
        return

    handles = []
    active = {}

    def instrument(module, names):
        labels = iter(names)

        def start(mod, _args):
            ctx = stage(next(labels))
            ctx.__enter__()
            active[mod] = ctx

        def finish(mod, _args, _output):
            active.pop(mod).__exit__(None, None, None)

        handles.append(module.register_forward_pre_hook(start))
        handles.append(module.register_forward_hook(finish))

    instrument(model.visual, ["vision"])
    instrument(model.model, ["prefill", *(["decode"] * 7)])
    instrument(model.lm_head, ["projection"] * 8)
    try:
        yield
    finally:
        exc = sys.exc_info()
        for handle in handles:
            handle.remove()
        for ctx in reversed(active.values()):
            ctx.__exit__(*exc)


class Language:
    """Same frozen checkpoint, both images online, one independent user message."""

    def __init__(self, path, device="cuda", dtype=None):
        _, _, model_cls, _ = _runtime()
        self.device, self.dtype = _model_device(device, dtype)
        self.processor = _processor(path)
        model, loaded = model_cls.from_pretrained(
            path, local_files_only=True, use_safetensors=True, torch_dtype=self.dtype,
            attn_implementation="sdpa", device_map={"": str(self.device)}, output_loading_info=True,
        )
        if any(loaded.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Unexpected language checkpoint state: {loaded}")
        self.model = model.eval()
        _validate_vision(self.model.visual, self.dtype, self.device)
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLSdpaAttention

        if (model.config.image_token_id != IMAGE_TOKEN or set(model.generation_config.eos_token_id) != set(EOS)
                or any(not isinstance(layer.self_attn, Qwen2_5_VLSdpaAttention) for layer in model.model.layers)
                or any(p.device != self.device or p.dtype != self.dtype for p in model.parameters())):
            raise ValueError("Unexpected language checkpoint token IDs, SDPA implementation, dtype or placement")

    def precheck(self, rgb, reference, arm):
        input, images = _language_input(self.processor, rgb, reference, arm)
        return _confirm_language(input, images, self.processor, self.model.get_rope_index)

    @torch.inference_mode()
    def first(self, rgb, reference, arm, *, stage=None):
        with _section(stage, "preprocess"):
            input, _ = _language_input(self.processor, rgb, reference, arm)
            ids = input.ids.to(self.device)
            mask = input.mask.to(self.device)
            pixels = input.pixels.to(device=self.device, dtype=self.dtype)
            grid = input.grid.to(self.device)
        with _section(stage, "vision"):
            image = self.model.visual(pixels, grid_thw=grid)
            if image.shape != (sum(meta.rows for meta in input.metas), self.model.config.hidden_size):
                raise ValueError("Language visual rows or hidden size mismatched")
            _finite(image, "language visual features")
        with _section(stage, "position_embed"):
            positions, _ = _positions(input, self.model.get_rope_index)
            positions = positions.to(self.device)
            embeddings = self.model.get_input_embeddings()(ids)
            offset = 0
            for start, meta in zip(input.starts, input.metas):
                embeddings[0, start:start + meta.rows] = image[offset:offset + meta.rows]
                offset += meta.rows
        with _section(stage, "prefill"):
            hidden = self.model.model(
                inputs_embeds=embeddings, position_ids=positions, attention_mask=mask,
                use_cache=False, return_dict=True,
            ).last_hidden_state
        with _section(stage, "projection"):
            logits = self.model.lm_head(hidden[:, -1:, :])[0, 0].float()
            _finite(logits, "first-answer logits")
        with _section(stage, "host"):
            yes, no = logits[list(YES_NO)].tolist()
        return dict(yes_logit=yes, no_logit=no, margin=yes - no, prompt_tokens=ids.shape[1],
                    reference_rows=input.metas[0].rows, query_rows=input.metas[1].rows)

    @torch.inference_mode()
    def generate(self, rgb, reference, arm, *, stage=None):
        from transformers import LogitsProcessorList

        with _section(stage, "preprocess"):
            input, _ = _language_input(self.processor, rgb, reference, arm)
            ids = input.ids.to(self.device)
            mask = input.mask.to(self.device)
            pixels = input.pixels.to(device=self.device, dtype=self.dtype)
            grid = input.grid.to(self.device)
        with _generation_stages(self.model, stage):
            output = self.model.generate(
                input_ids=ids, attention_mask=mask, pixel_values=pixels, image_grid_thw=grid,
                use_cache=True, max_new_tokens=8, do_sample=False, temperature=None,
                logits_processor=LogitsProcessorList([_check_generation_scores]),
            )
        with _section(stage, "host"):
            token_ids = output[0, ids.shape[1]:].tolist()
            if not 1 <= len(token_ids) <= 8 or any(token in EOS for token in token_ids[:-1]):
                raise ValueError("Unexpected greedy generation length or EOS placement")
            text = self.processor.decode(token_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        return dict(text=text, prediction=answer_label(text), token_ids=token_ids,
                    prompt_tokens=ids.shape[1], reference_rows=input.metas[0].rows, query_rows=input.metas[1].rows)
