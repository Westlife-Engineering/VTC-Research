from types import SimpleNamespace
import pytest
import torch
from fad.sdpa import check_attention, enable_batch_axis, batched_attention


def test_batch_axis_does_not_cross_windows():
    assert check_attention('cpu')['math_max_abs'] == 0
    x = torch.rand(3, 8, 16)
    separate = torch.eye(8, dtype=torch.bool)[None]
    torch.testing.assert_close(batched_attention(x, x, x, separate, 0.), x)
    with pytest.raises(ValueError):
        batched_attention(x[None], x, x, separate, 0.)


def test_local_binding_on_official_vision_attention():
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionSdpaAttention as Attention
    blocks = [SimpleNamespace(attn=Attention(32, 4)) for _ in range(32)]
    untouched = Attention(32, 4)
    layer = blocks[0].attn
    args = torch.randn(12,32), torch.tensor([0,4,12])
    emb = (torch.ones(12,8), torch.zeros(12,8))
    expected = layer(*args, position_embeddings=emb)
    assert enable_batch_axis(SimpleNamespace(blocks=blocks)) == 32
    assert untouched.forward.__func__ is Attention.forward
    torch.testing.assert_close(layer(*args, position_embeddings=emb), expected, rtol=1e-5, atol=1e-6)
    with pytest.raises(RuntimeError):
        enable_batch_axis(SimpleNamespace(blocks=blocks))
