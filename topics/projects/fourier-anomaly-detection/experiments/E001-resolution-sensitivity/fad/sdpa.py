"""Keep the full Qwen mask and allow PyTorch's 4D SDPA dispatch at batch one."""
from types import FunctionType, MethodType, SimpleNamespace

import torch
import torch.nn.functional as F


def batched_attention(q, k, v, attn_mask, dropout_p):
    if (q.ndim != 3 or q.shape != k.shape or q.shape != v.shape or dropout_p != 0
            or attn_mask.dtype != torch.bool or attn_mask.shape != (1, q.shape[1], q.shape[1])):
        raise ValueError('Vision SDPA signature changed')
    return F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask[None],
                                          dropout_p=0.0)[0]


def enable_batch_axis(tower):
    """Bind only these vision modules, never the language stack or global torch functions."""
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionSdpaAttention

    original = Qwen2_5_VLVisionSdpaAttention.forward
    # Use the actual pinned forward, preserving mask construction, QKV, RoPE and output projection.
    local = {**original.__globals__, 'F': SimpleNamespace(scaled_dot_product_attention=batched_attention)}
    forward = FunctionType(original.__code__, local, original.__name__, original.__defaults__, original.__closure__)
    if len(tower.blocks) != 32:
        raise ValueError('Expected 32 vision blocks')
    for block in tower.blocks:
        layer = block.attn
        if getattr(layer.forward, '__func__', None) is not original:
            raise RuntimeError('Unexpected pre-existing vision attention override')
        layer.forward = MethodType(forward, layer)
    return len(tower.blocks)


@torch.inference_mode()
def check_attention(device):
    """Check equivalence under the same math kernel, and record native dispatch rounding separately."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    gen = torch.Generator(device=device).manual_seed(42)
    q, k, v = torch.randn((3, 16, 84, 80), generator=gen, device=device, dtype=torch.bfloat16)
    mask = torch.zeros((1, 84, 84), device=device, dtype=torch.bool)
    mask[:, :64, :64] = True
    mask[:, 64:, 64:] = True
    with sdpa_kernel(SDPBackend.MATH):
        original = F.scaled_dot_product_attention(q, k, v, mask)
        changed = batched_attention(q, k, v, mask, 0.)
    torch.testing.assert_close(changed, original, atol=0, rtol=0)
    actual = batched_attention(q, k, v, mask, 0.)
    torch.testing.assert_close(actual, original, atol=0.015625, rtol=0.016)
    return dict(layout='1,H,N,D', mask='1,1,N,N', math_max_abs=float((changed-original).abs().max()),
                dispatched_max_abs=float((actual-original).abs().max()))
