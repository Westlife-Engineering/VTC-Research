"""A synthetic CPU check of both tower directions and explicit versus implicit masks. No task scores."""

from types import SimpleNamespace
import torch
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from shared.engine import Engine, q, tensor_hash
from bridge_worker import compute


@torch.inference_mode()
def smoke(b):
    torch.manual_seed(42)
    cfg = Qwen2_5_VLConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=2048,
        image_token_id=121,
        video_token_id=122,
        vision_start_token_id=120,
        vision_config=dict(
            depth=2,
            hidden_size=32,
            intermediate_size=44,
            num_heads=2,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=1,
            window_size=16,
            out_hidden_size=64,
            fullatt_block_indexes=[1],
        ),
        rope_scaling={"type": "default", "mrope_section": [4, 6, 6]},
    )
    cfg._attn_implementation = b
    cfg.vision_config._attn_implementation = b
    e = object.__new__(Engine)
    e.model = Qwen2_5_VLForConditionalGeneration(cfg).bfloat16().eval()
    e.lm = e.model.model
    e.scale = "7B"
    e.layers = len(e.lm.layers)
    e.end = {127}
    e.answer = [11, 12]
    e.tok = SimpleNamespace(decode=lambda x, **kw: str(x))
    ids = torch.tensor([[1, 120] + [121] * 576 + [123, 2, 3]])
    g = torch.tensor([[1, 48, 48]])
    pv = torch.randn((48 * 48, 12), dtype=torch.bfloat16)
    attn = torch.ones_like(ids)
    pos, _ = e.model.get_rope_index(ids, g, attention_mask=attn)
    vis = e.model.visual(pv, g)
    h = e.model.get_input_embeddings()(ids)
    h[0, ids[0] == 121] = vis
    p = q.PreparedInput(ids, attn, pos, h, g, vis, 2, 127, None)
    e.prepare = lambda *a, **kw: (p, {}, pv)
    s = dict(id="test", source="KSDD2", split="test", sha256="synthetic", group_id="test", gold=1)
    from unittest.mock import patch

    with patch("bridge_worker.pixels", return_value=None):
        row = compute(e, s, dict(native=["test"], cross=True))
    n = row["native"]
    print(b, n["four"]["equal_kv_layers"], n["two"]["implicit"], n["two"]["max_logit_diff"])
    return row, tensor_hash(vis)


if __name__ == "__main__":
    assert torch.cuda.device_count() == 0
    e, ev = smoke("eager")
    s, sv = smoke("sdpa")
    assert e["other_visual"] == sv and s["other_visual"] == ev
    assert not e["native"]["two"]["implicit"] and s["native"]["two"]["implicit"]
    print("Both synthetic swaps verified")
