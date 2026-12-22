"""E009's official Fourier arm and read-only post-merger spectral diagnostics."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import sys
import time

from PIL import Image
import torch


SOURCE_LOCK = (Path(__file__).resolve().parent
               / "../E008-qwen25vl-3b-fourier-finetune/models.lock.json")
SIDE = 672
ORIGINAL = 24
RESERVE = 16
RATIO = 2 / 3
ANSWER_IDS = (9454, 2753)
NORM = "ortho"


def load_upstream(root):
    """Load the existing Fourier package only after checking the locked source blobs."""
    root = Path(root).resolve()
    lock = json.loads(SOURCE_LOCK.read_text())["upstream"]["fourier_compressor"]
    for name, expected in lock["git_blob_sha1"].items():
        if not (name.startswith("fourier_compressor/") and name.endswith(".py")):
            continue
        raw = (root / name).read_bytes()
        header = f"blob {len(raw)}\0".encode()
        if hashlib.sha1(header + raw).hexdigest() != expected:
            raise ValueError(f"Fourier source blob differs from lock: {name}")

    if str(root) not in sys.path:
        sys.path.append(str(root))
    patch = importlib.import_module("fourier_compressor.integrations.qwen_vl.qwen2_5")
    operator = importlib.import_module("fourier_compressor.compress")
    for name, module in tuple(sys.modules.items()):
        if name == "fourier_compressor" or name.startswith("fourier_compressor."):
            source = Path(module.__file__).resolve()
            if not source.is_relative_to(root / "fourier_compressor"):
                raise ValueError(f"Fourier import came from an unverified location: {source}")
    return patch.apply_to_qwen2_5_vl, operator, lock["commit"]


@contextmanager
def observe_dct(operator):
    """Read the actual FP32 input and full coefficients used by the official crop."""
    original = operator.dct2
    captures = []

    def record(x, norm):
        coefficients = original(x, norm=norm)
        captures.append((x, coefficients, norm))
        return coefficients

    try:
        operator.dct2 = record
        yield captures
    finally:
        operator.dct2 = original


def frequency_diagnostics(capture, inverse, reserve=RESERVE):
    x, coefficients, norm = capture
    if norm != NORM or coefficients.dtype != torch.float32 or x.dtype != torch.float32:
        raise ValueError("Fourier diagnostics require the official FP32 orthonormal DCT")
    if x.ndim != 4 or x.shape != coefficients.shape or x.shape[0] != 1:
        raise ValueError("Expected one image with matching [1, channels, height, width] spectra")
    height, width = x.shape[-2:]
    if not 1 <= reserve <= min(height, width):
        raise ValueError("Fourier crop falls outside the DCT grid")

    power = coefficients.square()
    kept_power = power[..., :reserve, :reserve]
    # Sum the AC terms directly to avoid subtracting nearly equal DC-dominated sums.
    total_ac = power[..., 1:, :].sum() + power[..., 0, 1:].sum()
    kept_ac = kept_power[..., 1:, :].sum() + kept_power[..., 0, 1:].sum()

    low = torch.zeros_like(coefficients)
    low[..., :reserve, :reserve] = coefficients[..., :reserve, :reserve]
    squared_error = (x - inverse(low, norm=norm)).square()
    spatial_rms = squared_error.mean(dim=1)[0].sqrt()
    kept, total, ac_kept, ac_total, rms = torch.stack(
        [kept_power.sum(), power.sum(), kept_ac, total_ac, squared_error.mean().sqrt()]
    ).tolist()
    residual = spatial_rms.flatten().tolist()
    if not all(math.isfinite(value) for value in (kept, total, ac_kept, ac_total, rms, *residual)):
        raise ValueError("Non-finite Fourier diagnostic")
    return dict(
        dct_grid=[height, width],
        dct_crop=[[0, reserve], [0, reserve]],
        dct_norm=norm,
        energy=kept / total if total else None,
        energy_ac=ac_kept / ac_total if ac_total else None,
        rms=rms,
        residual=residual,
        coverage=None,
    )


def tensor_hash(tensor):
    raw = tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def expected_positions(begin, length, side=RESERVE):
    axis = torch.arange(side)
    visual = torch.stack((torch.zeros(side * side, dtype=torch.long),
                          axis.repeat_interleave(side), axis.repeat(side))) + begin
    prefix = torch.arange(begin).expand(3, -1)
    suffix_len = length - begin - side * side
    suffix = (torch.arange(suffix_len) + begin + side).expand(3, -1)
    return torch.cat((prefix, visual, suffix), dim=1).unsqueeze(1)


def _load_image(sample):
    raw = Path(sample["image_path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sample["sha256"]:
        raise ValueError(f"File SHA256 mismatch for {sample['id']}")
    with Image.open(io.BytesIO(raw)) as opened:
        image = opened.convert("RGB")
    if (tuple(sample["size"]) != image.size
            or hashlib.sha256(image.tobytes()).hexdigest() != sample["pixel_sha"]):
        raise ValueError(f"Decoded RGB mismatch for {sample['id']}")
    return image.resize((SIDE, SIDE), Image.Resampling.BICUBIC)


class Engine:
    """Isolate this engine in its own worker since the official processor patch is class-wide."""

    def __init__(self, cfg):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if cfg["keep"] != RESERVE**2:
            raise ValueError("E009 Fourier requires exactly 256 output rows")
        patch, self.operator, self.patch_commit = load_upstream(cfg["upstream"])
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(42)
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.processor = AutoProcessor.from_pretrained(cfg["fourier"], local_files_only=True)
        if getattr(type(self.processor), "_fourier_compressor_patched", False):
            raise RuntimeError("Fourier requires a fresh processor process")
        self.tokenizer = self.processor.tokenizer
        encoded = [self.tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
        if encoded != [[token] for token in ANSWER_IDS]:
            raise ValueError(f"Unexpected Fourier answer tokens: {encoded}")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            cfg["fourier"],
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map={"": self.device},
            local_files_only=True,
        ).eval()
        self.visual = self.model.visual
        self.first = self.model.model.layers[0]
        if (
            self.model.dtype != torch.bfloat16
            or self.model.config._attn_implementation != "sdpa"
            or len(self.visual.blocks) != 32
            or len(self.model.model.layers) != 36
            or type(self.visual.blocks[0].attn).__name__ != "Qwen2_5_VLVisionSdpaAttention"
            or type(self.first.self_attn).__name__ != "Qwen2_5_VLSdpaAttention"
            or self.model.config.vision_config.spatial_merge_size != 2
        ):
            raise ValueError("Expected the locked Qwen2.5-VL-3B BF16 SDPA path")
        patch(self.model, self.processor, ratio=RATIO, norm=NORM)
        if not (self.visual._fourier_compressor_patched
                and type(self.processor)._fourier_compressor_patched):
            raise RuntimeError("Official Fourier patch did not activate")

    def _forward(self, inputs, begin, *, diagnostics, smoke):
        # The official vision wrapper rewrites the patch grid in place for Qwen's mRoPE.
        model_inputs = {**inputs, "image_grid_thw": inputs["image_grid_thw"].clone()}
        merger, visual, first = [], [], []

        def first_layer(_layer, args, kwargs):
            hidden = args[0]
            actual_image_rows = hidden[0, begin:begin + RESERVE**2] if smoke else None
            first.append((hidden.shape[1], kwargs["position_ids"], actual_image_rows))

        handles = [
            self.visual.merger.register_forward_hook(
                lambda module, args, output: merger.append(tuple(output.shape))
            ),
            self.visual.register_forward_hook(lambda module, args, output: visual.append(output)),
            self.first.register_forward_pre_hook(first_layer, with_kwargs=True),
        ]
        observer = observe_dct(self.operator) if diagnostics else nullcontext()
        try:
            with observer as captured:
                first_logits = self.model(**model_inputs, use_cache=True).logits[0, -1]
        finally:
            for handle in handles:
                handle.remove()

        if len(merger) != 1 or len(visual) != 1 or len(first) != 1:
            raise ValueError("Expected one vision merger, Fourier output and first language-layer call")
        channels = self.model.config.hidden_size
        if merger[0] != (ORIGINAL**2, channels) or visual[0].shape != (RESERVE**2, channels):
            raise ValueError(f"Unexpected visual row shapes: {merger[0]}, {visual[0].shape}")

        grid = model_inputs["image_grid_thw"].tolist()
        if grid != [[1, 2 * RESERVE, 2 * RESERVE]]:
            raise ValueError(f"Unexpected Fourier mRoPE patch grid: {grid}")
        first_length, positions, image_rows = first[0]
        if first_length != inputs["input_ids"].shape[1]:
            raise ValueError("First language layer does not match processor image and text length")
        positions = positions.detach().cpu()
        if not torch.equal(positions, expected_positions(begin, first_length)):
            raise ValueError("First language layer did not receive the expected Fourier mRoPE positions")
        if smoke and not torch.equal(image_rows, visual[0]):
            raise ValueError("First language layer did not receive the official Fourier rows")

        if not bool(first_logits.isfinite().all()):
            raise ValueError("Non-finite first-answer logits")
        log_probs = torch.log_softmax(first_logits.float(), dim=-1)
        yes, no = log_probs[list(ANSWER_IDS)].tolist()
        result = dict(
            yes=yes,
            no=no,
            score=yes - no,
            answer_ids=list(ANSWER_IDS),
            logits_argmax=int(first_logits.argmax()),
            tokens=visual[0].shape[0],
            original_tokens=merger[0][0],
            retention=visual[0].shape[0] / merger[0][0],
            text_tokens=first_length - RESERVE**2,
            first_length=first_length,
            grid=grid[0],
            position_hash=tensor_hash(positions),
        )

        if diagnostics:
            start = time.monotonic()
            if len(captured) != 1 or captured[0][1].shape != (1, channels, ORIGINAL, ORIGINAL):
                raise ValueError("Expected exactly one full 24×24 DCT at the official crop")
            result.update(frequency_diagnostics(captured[0], self.operator.idct2))
            result["diagnostic_seconds"] = time.monotonic() - start
        return result

    @torch.inference_mode()
    def infer(self, sample, smoke=False):
        start = time.monotonic()
        image = _load_image(sample)
        prompt = self.processor.apply_chat_template(
            [dict(role="user", content=[dict(type="image", image=image),
                                        dict(type="text", text=sample["prompt"])])],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(text=[prompt], images=[image], return_tensors="pt")
        patch_grid = inputs["image_grid_thw"].tolist()
        if patch_grid != [[1, 2 * ORIGINAL, 2 * ORIGINAL]]:
            raise ValueError(f"Expected original 48×48 patch grid, got {patch_grid}")
        if inputs["input_ids"].shape[0] != 1 or not bool(inputs["attention_mask"].all()):
            raise ValueError("Expected a single unpadded input")
        image_ids = self.model.config.image_token_id
        indices = inputs["input_ids"][0].eq(image_ids).nonzero().flatten()
        if indices.numel() != RESERVE**2 or not bool((indices.diff() == 1).all()):
            raise ValueError("Expected 256 contiguous official image placeholders")
        begin, end = int(indices[0]), int(indices[-1])
        if smoke:
            ids = inputs["input_ids"][0].tolist()
            raw = self.tokenizer.encode(prompt, add_special_tokens=False)
            if ids[:begin] + [image_ids] + ids[end + 1:] != raw:
                raise ValueError("Fourier processor changed the text tokens")
            for word, token in zip(("Yes", "No"), ANSWER_IDS, strict=True):
                if self.tokenizer.encode(prompt + word, add_special_tokens=False) != raw + [token]:
                    raise ValueError(f"Fourier first-answer boundary changed for {word}")

        inputs["pixel_values"] = inputs["pixel_values"].to(dtype=torch.bfloat16)
        pixel_hash = tensor_hash(inputs["pixel_values"])
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        result = self._forward(inputs, begin, diagnostics=True, smoke=smoke)
        result.update(
            seconds=time.monotonic() - start,
            pixel_hash=pixel_hash,
            prompt_hash=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            patch_commit=self.patch_commit,
            side_ratio="2/3",
            original_grid=patch_grid[0],
            geometry={"original": list(sample["size"]), "canvas": [SIDE, SIDE], "resize": "bicubic"},
        )
        if smoke:
            off = self._forward(inputs, begin, diagnostics=False, smoke=True)
            if any(result[key] != off[key] for key in off):
                raise ValueError("Enabling Fourier diagnostics changed inference")
            result["diagnostics_off"] = {"yes": off["yes"], "no": off["no"], "score": off["score"]}
        return {"Fourier": result}
