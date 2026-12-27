"""R126. Keep the dense vision SDPA math. Change only mask construction for one image."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import cache
import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode


MODES = ("native", "bounds", "reuse")
SOURCE_SHA = "076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7"
GLOBAL_BLOCKS = (7, 15, 23, 31)
EDGES = (532, 616, 672)
WIDTH, HEADS, DTYPE = 1280, 16, torch.bfloat16
_SCOPE = "_r126_mask_scope"


@cache
def _source():
    # Only the installed Python implementation is pinned across calls. No model or tensors.
    import transformers
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as hf
    path = Path(hf.__file__).resolve()
    if transformers.__version__ != "4.49.0" or hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA:
        raise RuntimeError("R126 requires the pinned Transformers 4.49.0 visual implementation")
    for cls in (hf.Qwen2_5_VisionTransformerPretrainedModel, hf.Qwen2_5_VLVisionBlock,
                hf.Qwen2_5_VLVisionSdpaAttention):
        assert Path(cls.forward.__code__.co_filename).resolve() == path
    return hf, hf.Qwen2_5_VLVisionSdpaAttention.forward


def _model(host):
    hf, forward = _source()
    vi = host.vi
    assert type(vi) is hf.Qwen2_5_VisionTransformerPretrainedModel and not vi.training
    assert (vi.patch_size, vi.spatial_merge_size, vi.spatial_merge_unit, vi.window_size) == (14, 2, 4, 112)
    assert len(vi.blocks) == 32 and tuple(vi.fullatt_block_indexes) == GLOBAL_BLOCKS
    assert hf.Qwen2_5_VLVisionSdpaAttention.forward is forward
    return vi, hf


def preflight(host):
    """Call before timing. No forwards, device reads or changes to the model."""
    vi, hf = _model(host)
    assert len({id(b.attn) for b in vi.blocks}) == 32
    for b in vi.blocks:
        a = b.attn
        assert type(b) is hf.Qwen2_5_VLVisionBlock and not b.training
        assert type(a) is hf.Qwen2_5_VLVisionSdpaAttention and not a.training
        assert "forward" not in vars(a) and a.num_heads == HEADS
        for lin, rows in ((a.qkv, 3*WIDTH), (a.proj, WIDTH)):
            assert lin.weight.shape == (rows, WIDTH) and lin.bias.shape == (rows,)
            assert lin.weight.dtype == lin.bias.dtype == DTYPE
            assert lin.weight.device == lin.bias.device == host.device
    return dict(source_sha=SOURCE_SHA, version="4.49.0", layers=32, global_blocks=list(GLOBAL_BLOCKS),
                width=WIDTH, heads=HEADS, dtype=str(DTYPE), edges=list(EDGES))


def geometry(edge):
    """Cumulative patch counts after window-order packing, including partial windows."""
    if type(edge) is not int or edge not in EDGES:
        raise ValueError("unsupported square RGB size")
    side = edge // 28
    local = [0]
    for y in range(0, side, 4):
        for x in range(0, side, 4):
            local.append(local[-1] + 4*min(4, side-y)*min(4, side-x))
    return {"local": local, "global": [0, 4*side*side]}


def _oracle(edge, kind):
    # Independent of cumulative boundaries. Assign each patch its original window
    # label, sort labels into packed order, then compare every pair of labels.
    side = edge // 28
    labels = sorted((y//8)*side + x//8 for y in range(2*side) for x in range(2*side))
    owner = torch.tensor(labels, device="cpu", dtype=torch.int32)
    if kind == "global":
        owner.zero_()
    return (owner[:, None] == owner[None, :]).unsqueeze(0)


def _build(bounds, device):
    rows = bounds[-1]
    mask = torch.zeros([1, rows, rows], device=device, dtype=torch.bool)
    for first, stop in zip(bounds, bounds[1:]):
        mask[..., first:stop, first:stop] = True
    return mask


class _Request:
    def __init__(self, host, mode, audit):
        self.device, self.mode, self.audit = host.device, mode, audit
        self.calls = self.layers = self.verified = 0
        self.running = self.complete = False
        self.cu, self.bounds, self.masks = {}, {}, {}
        self.expected, self.sha, self.visible = {}, {}, {}

    def begin(self, vi, args, kwargs):
        self.calls += 1
        assert self.calls == 1
        pixels = args[0] if args else kwargs["hidden_states"]
        grid = args[1] if len(args) > 1 else kwargs["grid_thw"]
        self.n = len(pixels)
        self.edge = {(e//14)**2:e for e in EDGES}[self.n]
        self.geometry = geometry(self.edge)
        assert pixels.shape == (self.n, 1176) and pixels.dtype == DTYPE
        assert pixels.device == grid.device == self.device and grid.shape == (1, 3)
        if self.audit:
            assert grid.tolist() == [[1, self.edge//14, self.edge//14]]
        self.running = True

    def visit(self, i, x, cu):
        assert self.running and i == self.layers
        assert x.shape == (self.n, WIDTH) and x.device == self.device and x.dtype == DTYPE
        kind = "global" if i in GLOBAL_BLOCKS else "local"
        if kind not in self.cu:
            assert cu.device == self.device and cu.dtype == torch.int32 and cu.ndim == 1
            # The only two boundary transfers on the timed paths.
            actual = cu.tolist()
            assert actual == self.geometry[kind]
            self.cu[kind], self.bounds[kind] = cu, actual
        else:
            assert self.cu[kind] is cu
        if self.audit:
            assert self.verified == i
        self.layers += 1
        return kind

    def reuse(self, module, kind, x, position):
        # HF Qwen2_5_VLVisionSdpaAttention.forward, external RoPE path, lines 297-324.
        n = self.n
        q, k, v = module.qkv(x).reshape(n, 3, module.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        cos, sin = position
        hf, _ = _source()
        q, k = hf.apply_rotary_pos_emb_vision(q, k, cos, sin)
        if kind not in self.masks:
            self.masks[kind] = _build(self.bounds[kind], q.device)
        q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
        out = F.scaled_dot_product_attention(q, k, v, self.masks[kind], dropout_p=0.0)
        return module.proj(out.transpose(0, 1).reshape(n, -1))

    def observe(self, args, kwargs):
        assert self.audit and self.verified + 1 == self.layers
        assert len(args) == 4 and kwargs == {"dropout_p": 0.0}
        q, k, v, mask = args
        assert q.shape == k.shape == v.shape == (HEADS, self.n, WIDTH // HEADS)
        assert q.dtype == k.dtype == v.dtype == DTYPE
        kind = "global" if self.verified in GLOBAL_BLOCKS else "local"
        if kind not in self.expected:
            ref = _oracle(self.edge, kind)
            self.expected[kind] = ref.to(self.device)
            self.sha[kind] = hashlib.sha256(memoryview(ref.numpy()).cast("B")).hexdigest()
            self.visible[kind] = int(ref.sum(dtype=torch.int64))
        assert mask.dtype == torch.bool and mask.device == self.device
        assert mask.shape == (1, self.n, self.n) and mask.is_contiguous() and mask.storage_offset() == 0
        assert torch.equal(mask, self.expected[kind])
        if self.mode == "reuse":
            assert mask is self.masks[kind]
        self.verified += 1

    def release(self):
        self.masks.clear()
        self.expected.clear()
        self.cu.clear()
        self.running = False

    def end(self, vi, args, result):
        assert self.running and self.layers == 32
        assert set(self.cu) == {"global", "local"} and self.cu["local"] is not self.cu["global"]
        assert result.shape[0] == self.n//4 and result.dtype == DTYPE
        assert len(self.masks) == (2 if self.mode == "reuse" else 0)
        self.release()
        self.complete = True

    def receipt(self):
        assert self.complete and self.calls == 1 and not self.running
        count = 2 if self.mode == "reuse" else 32
        one = self.n*self.n
        info = dict(mode=self.mode, edge=self.edge, patch_rows=self.n, layers=self.layers,
                    global_blocks=list(GLOBAL_BLOCKS), local_cu=self.bounds["local"],
                    global_cu=self.bounds["global"], mask_shape=[1, self.n, self.n],
                    mask_builds=count, mask_bytes_each=one, mask_bytes_built=count*one,
                    mask_bytes_retained=2*one if count == 2 else 0, source_sha=SOURCE_SHA)
        if self.audit:
            assert self.verified == self.layers and set(self.sha) == {"local", "global"}
            info.update(verified_calls=self.verified, mask_sha=self.sha, visible=self.visible)
        return info


class _Observe(TorchFunctionMode):
    """Thread-local, audit-only observation of the actual SDPA arguments, including HF."""
    def __init__(self, request):
        super().__init__()
        self.request = request

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if self.request.running and func is F.scaled_dot_product_attention:
            self.request.observe(args, kwargs)
        return func(*args, **kwargs)


def _watch(request, i):
    def observe(module, args, kwargs):
        request.visit(i, args[0], kwargs["cu_seqlens"])
    return observe


def _replacement(request, i, module):
    original = module.forward
    def forward(hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        kind = request.visit(i, hidden_states, cu_seqlens)
        assert rotary_pos_emb is None and position_embeddings is not None
        if request.mode == "bounds":
            return original(hidden_states, cu_seqlens=request.bounds[kind], rotary_pos_emb=None,
                            position_embeddings=position_embeddings)
        return request.reuse(module, kind, hidden_states, position_embeddings)
    return forward


@contextmanager
def mask_mode(host, mode, *, audit=False):
    """Wrap exactly one complete visual invocation. Read the JSON receipt after exit."""
    if mode not in MODES or type(audit) is not bool:
        raise ValueError("invalid vision mask mode")
    vi, hf = _model(host)
    if hasattr(vi, _SCOPE):
        raise RuntimeError("nested R126 context on the same vision tower")
    info = {}
    req = _Request(host, mode, audit)
    with ExitStack() as cleanup:
        setattr(vi, _SCOPE, True)
        cleanup.callback(delattr, vi, _SCOPE)
        cleanup.callback(req.release)
        cleanup.callback(vi.register_forward_pre_hook(req.begin, with_kwargs=True).remove)
        cleanup.callback(vi.register_forward_hook(req.end).remove)
        for i, block in enumerate(vi.blocks):
            attn = block.attn
            assert type(attn) is hf.Qwen2_5_VLVisionSdpaAttention and not attn.training
            assert "forward" not in vars(attn) and attn.num_heads == HEADS
            if mode == "native":
                handle = attn.register_forward_pre_hook(_watch(req, i), with_kwargs=True)
                cleanup.callback(handle.remove)
            else:
                attn.forward = _replacement(req, i, attn)
                cleanup.callback(delattr, attn, "forward")
        if audit:
            cleanup.enter_context(_Observe(req))
        yield info
        info.update(req.receipt())
