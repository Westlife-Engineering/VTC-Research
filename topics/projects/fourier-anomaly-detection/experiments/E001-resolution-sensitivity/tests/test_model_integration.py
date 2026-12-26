"""CPU smoke with pinned processor assets and a locally generated small checkpoint."""
from contextlib import contextmanager
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from fad.geometry import prepare
from fad.model import Language, Vision, YES_NO, _language_input, _pixel_geometry, match, precheck_language


@pytest.fixture(scope="module")
def processor_path():
    fallback = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct"
    path = Path(os.environ.get("FAD_TEST_PROCESSOR", fallback))
    if not (path / "chat_template.json").is_file():
        pytest.skip("Set FAD_TEST_PROCESSOR to the pinned Qwen2.5-VL model directory")
    return path


@pytest.fixture(scope="module")
def small_checkpoint(processor_path, tmp_path_factory):
    from transformers import GenerationConfig, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    path = tmp_path_factory.mktemp("small-qwen25vl")
    config = Qwen2_5_VLConfig.from_pretrained(processor_path, local_files_only=True)
    config.hidden_size = 32
    config.intermediate_size = 64
    config.num_hidden_layers = 2
    config.num_attention_heads = 4
    config.num_key_value_heads = 2
    config.rope_scaling = {"rope_type": "default", "mrope_section": [1, 1, 2]}
    config.vision_config.hidden_size = 16
    config.vision_config.intermediate_size = 32
    config.vision_config.num_heads = 2
    config.vision_config.out_hidden_size = 32
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Qwen2_5_VLForConditionalGeneration(config)
    model.generation_config = GenerationConfig.from_pretrained(processor_path, local_files_only=True)
    model.save_pretrained(path, safe_serialization=True)
    for name in ("chat_template.json", "preprocessor_config.json", "tokenizer_config.json",
                 "tokenizer.json", "vocab.json", "merges.txt"):
        (path / name).symlink_to((processor_path / name).resolve())
    return path


@pytest.fixture(scope="module")
def synthetic_rgb():
    rng = np.random.default_rng(42)
    return (rng.integers(0, 256, (85, 141, 3), dtype=np.uint8),
            rng.integers(0, 256, (107, 73, 3), dtype=np.uint8))


def test_pinned_processor_uses_requested_image_grids_and_rope(processor_path, synthetic_rgb):
    query, ref = synthetic_rgb
    m = precheck_language(processor_path, query, ref, "M")
    h = precheck_language(processor_path, query, ref, "H")
    u = precheck_language(processor_path, query, ref, "U")
    assert m["grid"][0] == h["grid"][0] == u["grid"][0]
    assert m["grid"][1] != h["grid"][1] == u["grid"][1]
    assert h["input_ids"] == u["input_ids"]
    assert h["pixel_shape"][0] == 4 * sum(h["image_rows"])
    assert h["yes_no_token_ids"] == [9454, 2753]


def test_vision_and_language_stages_and_official_parity(small_checkpoint, synthetic_rgb):
    query, ref = synthetic_rgb
    vis = Vision(small_checkpoint, device="cpu", dtype=torch.float32)
    lang = Language(small_checkpoint, device="cpu", dtype=torch.float32)
    seen = []

    @contextmanager
    def stage(name):
        seen.append(name)
        yield

    # Separate tower loading preserves every official tensor and RoPE buffer.
    for key, value in vis.tower.state_dict().items():
        torch.testing.assert_close(value, lang.model.visual.state_dict()[key], atol=0, rtol=0)
    torch.testing.assert_close(vis.tower.rotary_pos_emb.inv_freq, lang.model.visual.rotary_pos_emb.inv_freq, atol=0, rtol=0)
    assert vis.tower.rotary_pos_emb.inv_freq.dtype == torch.float32

    reference = vis.encode(ref, "N", (8, 16, 24, 32, "merger"))
    candidates = vis.encode(query, "N", (8, 16, 24, 32, "merger"), stage=stage)
    with torch.inference_mode():
        image, meta = prepare(query, "N")
        batch = lang.processor.image_processor(images=[image], do_resize=False, return_tensors="pt")
        pixels, grid = _pixel_geometry(batch, [meta])
        official = lang.model.visual(pixels, grid)
        rows = official.reshape(*meta.grid_shape(28), -1)[:4, :6].reshape(-1, official.shape[-1])
        torch.testing.assert_close(candidates.layers["merger"], torch.nn.functional.normalize(rows), atol=1e-6, rtol=0)
    scores = match(candidates, reference, stage=stage)
    assert seen == ["preprocess", "vision", "features", "match", "host"]
    assert set(scores) == {8, 16, 24, 32, "merger", "32_pool"}
    assert all(np.isfinite(reads[0]).all() for reads in scores.values())
    assert all(len(block._forward_hooks) == 0 for block in vis.tower.blocks)

    seen.clear()
    first = lang.first(query, ref, "L", stage=stage)
    assert seen == ["preprocess", "vision", "position_embed", "prefill", "projection", "host"]

    p, _ = _language_input(lang.processor, query, ref, "L")
    with torch.inference_mode():
        official = lang.model(
            input_ids=p.ids, attention_mask=p.mask, pixel_values=p.pixels, image_grid_thw=p.grid, use_cache=False
        ).logits[0, -1, list(YES_NO)]
    torch.testing.assert_close(torch.tensor([first["yes_logit"], first["no_logit"]]), official, atol=1e-5, rtol=0)
    assert first == lang.first(query, ref, "L")

    seen.clear()
    generated = lang.generate(query, ref, "L", stage=stage)
    assert generated == lang.generate(query, ref, "L")
    assert seen[:4] == ["preprocess", "vision", "prefill", "projection"]
    assert seen[4:-1] == ["decode", "projection"] * (len(generated["token_ids"]) - 1)
    assert seen[-1] == "host"
    assert all(len(module._forward_hooks) == 0 for module in (lang.model.visual, lang.model.model, lang.model.lm_head))
    with torch.inference_mode():
        official_ids = lang.model.generate(
            input_ids=p.ids, attention_mask=p.mask, pixel_values=p.pixels, image_grid_thw=p.grid,
            use_cache=True, max_new_tokens=8, do_sample=False, temperature=None,
        )[0, p.ids.shape[1]:].tolist()
    assert generated["token_ids"] == official_ids
