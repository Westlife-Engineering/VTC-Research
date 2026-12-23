"""Check exact checkpoint score parity and original-coordinate selection."""

import argparse
import ast
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
from typing import Optional, Tuple

import numpy as np
from PIL import Image
from safetensors import safe_open
import torch
from torch.nn import functional as F
import transformers

from . import INPUT_WIDTH, HIDDEN_WIDTH, PREFIX, load, soft_selection
from .prepare import SHARD, tensor_sha256


CODE_REVISION = "0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1"


def upstream_function(path: Path, name: str, scope: dict, class_name: str | None = None):
    """Exercise the pinned function without importing upstream FlashAttention."""
    tree = ast.parse(path.read_text())
    statements = tree.body
    if class_name is not None:
        cls = next(node for node in statements if isinstance(node, ast.ClassDef) and node.name == class_name)
        statements = cls.body
    node = next(node for node in statements if isinstance(node, ast.FunctionDef) and node.name == name)
    snippet = ast.Module(body=[node], type_ignores=[])
    scope = {"torch": torch, "F": F, "Optional": Optional, "Tuple": Tuple, **scope}
    exec(compile(snippet, str(path), "exec"), scope)
    return scope[name]


def upstream_scorer(path: Path, head, device: str):
    spec = spec_from_file_location("upstream_visionselector_scorer", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    reference = module.TransformerScorer(in_features=INPUT_WIDTH, hidden_dim=HIDDEN_WIDTH).to(
        device=device, dtype=torch.bfloat16
    )
    reference.load_state_dict(head.state_dict(), strict=True)
    return reference.eval()


def verify_selection(head, reference, solve_soft, rows: torch.Tensor, label: str) -> dict:
    official = reference(rows.unsqueeze(0)).squeeze(0)
    matrix = head.scores(rows)
    torch.testing.assert_close(matrix, official, rtol=0, atol=0)
    torch.testing.assert_close(head.scores(rows), matrix, rtol=0, atol=0)
    assert official.shape == rows.shape[:1] and torch.isfinite(official).all().item()
    mean_key = head.scores(rows, implementation="mean_key")
    assert torch.isfinite(mean_key).all().item()
    result = {
        "sample": label,
        "row_shape": list(rows.shape),
        "row_sha256": tensor_sha256(rows),
        "official_scores_sha256": tensor_sha256(official),
        "mean_key_max_abs_score_delta": (mean_key.float() - official.float()).abs().max().item(),
        "budgets": [],
    }
    for ratio in (1 / 3, 1 / 8):
        k = int(len(rows) * ratio + 0.5)
        official_k = max(1, int(len(rows) * ratio))
        expected = official.topk(k).indices.sort().values
        picked = head.select_scores(matrix, k)
        no_soft = head.select_scores(matrix, k, include_soft_branch=False)
        low_cost = head.select_scores(mean_key, k, include_soft_branch=False)
        torch.testing.assert_close(picked, expected, rtol=0, atol=0)
        torch.testing.assert_close(no_soft, expected, rtol=0, atol=0)
        expected_soft = solve_soft(official.unsqueeze(0), k)[1].squeeze(0)
        torch.testing.assert_close(soft_selection(matrix, k), expected_soft, rtol=0, atol=0)
        cutoff = official.topk(k + 1).values[-2:].float().tolist()
        result["budgets"].append({
            "k": k,
            "upstream_floor_k": official_k,
            "official_matrix_selected_sha256": tensor_sha256(expected),
            "mean_key_selected_sha256": tensor_sha256(low_cost),
            "mean_key_replacements": (~torch.isin(low_cost, expected)).sum().item(),
            "kth_and_next_scores": cutoff,
            "tied_at_cutoff": cutoff[0] == cutoff[1],
        })
    return result


def check_host(args, head, reference, solve_soft, source: Path) -> list[dict]:
    from transformers import Qwen2VLImageProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel

    config = Qwen2_5_VLConfig.from_pretrained(args.host, local_files_only=True)
    official_config = Qwen2_5_VLConfig.from_pretrained(args.assets, local_files_only=True)
    assert config.vision_config.out_hidden_size == official_config.vision_config.out_hidden_size == INPUT_WIDTH
    processor = Qwen2VLImageProcessor.from_pretrained(args.host, local_files_only=True)
    published_processor = Qwen2VLImageProcessor.from_pretrained(args.assets, local_files_only=True)
    vision = Qwen2_5_VisionTransformerPretrainedModel._from_config(
        config.vision_config, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    assert "Sdpa" in type(vision.blocks[0].attn).__name__
    weight_map = json.loads((args.host / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for name in sorted({shard for key, shard in weight_map.items() if key.startswith("visual.")}):
        with safe_open(args.host / name, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                if key.startswith("visual."):
                    state[key.removeprefix("visual.")] = shard.get_tensor(key)
    vision.load_state_dict(state, strict=True, assign=True)
    vision = vision.eval().to(args.device)
    selector_forward = upstream_function(
        source / "token_compression" / "selector_model.py",
        "forward",
        {"topk": lambda scores, k: solve_soft(scores, k)[1]},
        "Qwen2_5_VisionTransformerPretrainedModel_Selector",
    )
    upstream_rope = upstream_function(
        source / "qwen25vl" / "modeling_qwen2_5_vl.py",
        "get_rope_index",
        {},
        "Qwen2_5_VLForConditionalGeneration",
    )

    rng = np.random.default_rng(42)
    results = []
    for h, w in ((672, 672), (340, 532)):
        img = Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8))
        prepared = processor(images=img, return_tensors="pt")
        other = published_processor(images=img, return_tensors="pt")
        for key in ("pixel_values", "image_grid_thw"):
            torch.testing.assert_close(prepared[key], other[key], rtol=0, atol=0)
        pixels = prepared.pixel_values.to(args.device, torch.bfloat16)
        grid = prepared.image_grid_thw.to(args.device)
        rows = vision(pixels, grid_thw=grid)
        n = int(grid.prod().item()) // config.vision_config.spatial_merge_size ** 2
        assert rows.shape == (n, INPUT_WIDTH) and rows.dtype == torch.bfloat16
        result = verify_selection(head, reference, solve_soft, rows, f"synthetic_rgb_{h}x{w}")
        result["grid_thw"] = grid.cpu().tolist()

        image_id = config.image_token_id
        ids = torch.tensor([[198, config.vision_start_token_id] + [image_id] * n
                            + [config.vision_end_token_id, 198]], device=args.device)
        mask = torch.ones_like(ids)
        local_get_rope = Qwen2_5_VLForConditionalGeneration.get_rope_index
        kwargs = {"input_ids": ids, "image_grid_thw": grid, "attention_mask": mask}
        positions, delta = local_get_rope(SimpleNamespace(config=config), **kwargs)
        upstream_positions, upstream_delta = upstream_rope(SimpleNamespace(config=official_config), **kwargs)
        torch.testing.assert_close(positions, upstream_positions, rtol=0, atol=0)
        torch.testing.assert_close(delta, upstream_delta, rtol=0, atol=0)

        vision.importance_scorer = reference
        for ratio, record in zip((1 / 3, 1 / 8), result["budgets"], strict=True):
            vision.budgets = ratio
            kept_rows, upstream_indices, total = selector_forward(vision, pixels, grid)
            expected_indices = head.select(rows, record["upstream_floor_k"])
            torch.testing.assert_close(upstream_indices, expected_indices, rtol=0, atol=0)
            torch.testing.assert_close(kept_rows, rows[expected_indices], rtol=0, atol=0)
            assert total == n
            selected = head.select(rows, record["k"])
            absolute = torch.cat((torch.where(ids[0] != image_id)[0], selected + 2)).sort().values
            assert absolute.numel() == record["k"] + 4
            record["retained_mrope_sha256"] = tensor_sha256(positions[:, :, absolute])
            record["upstream_floor_rows_sha256"] = tensor_sha256(kept_rows)
        results.append(result)
    return results


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--host", type=Path)
    args = parser.parse_args()
    official = args.assets / "official-code"
    head_file = args.assets / "visionselector-7b-head.safetensors"
    revision = subprocess.check_output(["git", "-C", official, "rev-parse", "HEAD"], text=True).strip()
    if revision != CODE_REVISION:
        raise ValueError(f"Unexpected upstream commit {revision}")
    subprocess.run(["git", "-C", official, "diff", "--exit-code", "HEAD"], check=True)
    source = official / "qwen-evaluation"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    head = load(head_file, args.device)
    with safe_open(args.assets / SHARD, framework="pt", device="cpu") as published:
        for name, tensor in head.state_dict().items():
            torch.testing.assert_close(tensor.cpu(), published.get_tensor(PREFIX + name), rtol=0, atol=0)
    reference = upstream_scorer(source / "token_compression" / "selector_scorer.py", head, args.device)
    solve_soft = upstream_function(
        source / "token_compression" / "selector_model.py", "_find_ts", {"sigmoid": torch.sigmoid}
    )
    rows = torch.randn((577, INPUT_WIDTH), device=args.device, dtype=torch.bfloat16)
    results = [verify_selection(head, reference, solve_soft, rows, "synthetic_merger_rows_seed42")]
    if args.host:
        results.extend(check_host(args, head, reference, solve_soft, source))
    if args.device.startswith("cuda"):
        torch.cuda.synchronize()
    print(json.dumps({
        "upstream_revision": CODE_REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": args.device,
        "checks": results,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if args.device.startswith("cuda") else None,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
