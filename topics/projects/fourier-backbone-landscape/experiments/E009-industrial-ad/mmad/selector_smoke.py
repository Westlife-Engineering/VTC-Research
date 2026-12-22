"""Verify 3B scores and exact indices with the pinned author's scorer and visual forward."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch.nn import functional as F

from selector import CELLS, INPUT_WIDTH, KEEP, PROJECTION_WIDTH, VisionSelector
from selector_assets import HEAD, INDEX, LOCK, json_read, sha256_file, sha256_tensor, source_lock


def function_at(path, name, scope, class_name=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name is not None:
        body = next(item.body for item in body if isinstance(item, ast.ClassDef) and item.name == class_name)
    func = next(item for item in body if isinstance(item, ast.FunctionDef) and item.name == name)
    module = ast.Module(body=[func], type_ignores=[])
    env = {"torch": torch, "F": F, **scope}
    exec(compile(module, str(path), "exec"), env)
    return env[name]


def official_scorer(source, port, device):
    spec = importlib.util.spec_from_file_location(
        "upstream_visionselector_3b_scorer", source / "token_compression/selector_scorer.py",
    )
    implementation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(implementation)
    ref = implementation.TransformerScorer(in_features=INPUT_WIDTH, hidden_dim=PROJECTION_WIDTH)
    ref = ref.to(device=device, dtype=torch.bfloat16).eval()
    ref.load_state_dict(port.state_dict(), strict=True)
    return ref


def visual_model(host, config, device):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

    index = json_read(host / INDEX)["weight_map"]
    index = {name: shard for name,shard in index.items() if name.startswith("visual.")}
    with ExitStack() as stack:
        opened = {name: stack.enter_context(safe_open(host / name, framework="pt", device="cpu"))
                  for name in set(index.values())}
        weights = {name.removeprefix("visual."): opened[shard].get_tensor(name) for name,shard in index.items()}
        vision = Qwen2_5_VisionTransformerPretrainedModel._from_config(
            config.vision_config, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
        )
        vision.load_state_dict(weights, strict=True, assign=True)
    vision = vision.eval().to(device)
    if "Sdpa" not in type(vision.blocks[0].attn).__name__:
        raise ValueError("The smoke requires the frozen BF16 SDPA vision path")
    return vision


def same(left, right):
    torch.testing.assert_close(left, right, rtol=0, atol=0)


def parity(port, reference, pixels, grid, rows):
    expected = reference(rows.unsqueeze(0)).squeeze(0)
    actual = port.scores(rows)
    same(actual, expected)
    indices = port.select(pixels, grid, rows)
    same(indices, expected.topk(KEEP, dim=0).indices.sort().values)
    if len(indices) != KEEP or len(indices.unique()) != KEEP:
        raise ValueError("Wrong number of retained original indices")
    cutoff = expected.topk(KEEP + 1).values[-2:].float().tolist()
    return indices, {
        "pixel_sha256": sha256_tensor(pixels),
        "grid_thw": grid.cpu().tolist(),
        "merger_sha256": sha256_tensor(rows),
        "scores_sha256": sha256_tensor(expected),
        "selected_sha256": sha256_tensor(indices),
        "selected": indices.cpu().tolist(),
        "cutoff_and_next": cutoff,
        "tied_at_cutoff": cutoff[0] == cutoff[1],
    }


@torch.inference_mode()
def verify(assets, host, official, device):
    from transformers import Qwen2VLImageProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from types import SimpleNamespace
    from typing import Optional, Tuple
    import transformers

    lock = json_read(LOCK)
    source_lock(official, lock)
    receipt = json_read(assets / "asset-check.json")
    if sha256_file(assets / HEAD) != receipt["head_file_sha256"]:
        raise ValueError("Head bytes changed after release attestation")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    source = official / "qwen-evaluation"
    port = VisionSelector(assets / HEAD, device)
    reference = official_scorer(source, port, device)
    config = Qwen2_5_VLConfig.from_pretrained(host, local_files_only=True)
    published = Qwen2_5_VLConfig.from_pretrained(assets, local_files_only=True)
    proc = Qwen2VLImageProcessor.from_pretrained(host, local_files_only=True)
    official_proc = Qwen2VLImageProcessor.from_pretrained(assets, local_files_only=True)
    vision = visual_model(host, config, device)
    if not (config.vision_config.out_hidden_size == published.vision_config.out_hidden_size == INPUT_WIDTH):
        raise ValueError("Unexpected vision output width")
    solve = function_at(source / "token_compression/selector_model.py", "_find_ts", {"sigmoid": torch.sigmoid})
    upstream = function_at(
        source / "token_compression/selector_model.py", "forward",
        {"topk": lambda scores, k: solve(scores,k)[1]},
        "Qwen2_5_VisionTransformerPretrainedModel_Selector",
    )
    rope = function_at(
        source / "qwen25vl/modeling_qwen2_5_vl.py", "get_rope_index", {"Optional": Optional, "Tuple": Tuple},
        "Qwen2_5_VLForConditionalGeneration",
    )
    vision.importance_scorer = reference
    vision.budgets = KEEP / CELLS
    rng = np.random.default_rng(42)
    images = [Image.fromarray(rng.integers(0, 256, size=(672, 672, 3), dtype=np.uint8)) for _ in range(2)]
    samples = []
    for image in images:
        encoded = proc(images=image, return_tensors="pt")
        published_input = official_proc(images=image, return_tensors="pt")
        for key in ("pixel_values", "image_grid_thw"):
            same(encoded[key], published_input[key])
        pixels = encoded.pixel_values.to(device, dtype=torch.bfloat16)
        grid = encoded.image_grid_thw.to(device)
        rows = vision(pixels, grid_thw=grid)
        indices, result = parity(port, reference, pixels, grid, rows)
        returned, official_indices, n = upstream(vision, pixels, grid)
        same(indices, official_indices)
        same(rows.index_select(0, indices), returned)
        if n != CELLS:
            raise ValueError("Published visual path changed the merger grid")
        ids = torch.tensor([[198, config.vision_start_token_id] + [config.image_token_id] * n
                            + [config.vision_end_token_id, 198]], device=device)
        kwargs = dict(input_ids=ids, image_grid_thw=grid, attention_mask=torch.ones_like(ids))
        positions, delta = Qwen2_5_VLForConditionalGeneration.get_rope_index(SimpleNamespace(config=config), **kwargs)
        expected, expected_delta = rope(SimpleNamespace(config=published), **kwargs)
        same(positions, expected)
        same(delta, expected_delta)
        absolute = torch.cat((torch.where(ids[0] != config.image_token_id)[0], indices + 2)).sort().values
        result["retained_mrope_sha256"] = sha256_tensor(positions.index_select(2, absolute))
        samples.append(result)
    if samples[0]["selected"] == samples[1]["selected"]:
        raise ValueError("Independent image inputs unexpectedly produced identical selected index sets")
    torch.cuda.synchronize()
    return dict(device=str(device), torch_version=str(torch.__version__), transformers=transformers.__version__,
                head_file_sha256=receipt["head_file_sha256"],
                upstream_revision=lock["source_revision"], budget=KEEP, samples=samples,
                peak_allocated_bytes=torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", required=True, type=Path)
    cli.add_argument("--host", required=True, type=Path)
    cli.add_argument("--official-source", required=True, type=Path)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    assert torch.cuda.device_count() == 1
    print(json.dumps(verify(args.assets,args.host,args.official_source,torch.device(args.device)),
                     indent=2, sort_keys=True))
