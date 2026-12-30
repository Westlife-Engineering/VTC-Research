"""Z2. Change the projected rows before block 1, leaving the stock tower in charge of geometry.

Each mode receives all 2,304 processor rows and runs its own native patch projection.
Only b and c replace the output of that projection, via a scoped per-instance hook.
"""
from contextlib import ExitStack

import torch

from .runlog import tensor_digest

MODES = ("a", "b", "c")
SIDES = {"a": 24, "b": 24, "c": 12}  # merger lattice
FULL = [8, 16, 24, 32]


def regrid(patch, mode):
    """Input is cell-major with four consecutive patches per original 28px cell."""
    assert mode in MODES and patch.shape[0] == 2304 and patch.dtype == torch.bfloat16
    mean = patch.reshape(576, 4, -1).float().mean(1).bfloat16()
    if mode == "a":
        return patch, mean
    if mode == "b":
        return mean.repeat_interleave(4, dim=0), mean
    # The 24x24 means are now individual patches. Group by new cell, then dy,dx.
    compact = mean.reshape(12, 2, 12, 2, -1).transpose(1, 2).reshape(576, -1)
    return compact, mean


def dose(patch, mean):
    """Measure before attention, aligning each mean to all four source rows."""
    original = patch.float().reshape(576, 4, -1)
    delta = mean.float()[:, None] - original
    # Sum row energies in double to avoid a single long FP32 reduction.
    original_norm = original.norm(dim=-1).double()
    mean_norm = mean.float().norm(dim=-1).double()
    before, after = original_norm.mean(), mean_norm.mean()
    total = original_norm.norm()
    assert total > 0 and torch.isfinite(delta).all()
    return dict(original_norm=float(before), mean_norm=float(after), norm_ratio=float(after / before),
                rms_ratio=float(2 * mean_norm.norm() / total), relative_l2=float(delta.norm(dim=-1).double().norm() / total),
                changed_rows=int((delta != 0).any(-1).sum()))


def coordinates(side, device):
    """Independent window -> raster cell and window patch -> (y,x) maps."""
    assert side in (12, 24)
    slot = torch.arange(side * side, device=device)
    win, local = slot // 16, slot % 16
    y = 4 * (win // (side // 4)) + local // 4
    x = 4 * (win % (side // 4)) + local % 4
    offset = torch.arange(4, device=device)
    xy = torch.stack([2 * y[:, None] + offset // 2, 2 * x[:, None] + offset % 2], -1)
    return y * side + x, xy.reshape(-1, 2)


def recover(h0, xy, mode):
    """Undo native windows from observed H0 and check every broadcast copy."""
    y, x = xy.unbind(1)
    if mode == "c":
        raster = 24 * y + x
    else:
        raster = 4 * (24 * (y // 2) + x // 2) + 2 * (y % 2) + x % 2
    order, inverse = raster.sort()
    assert torch.equal(order, torch.arange(len(h0), device=h0.device))
    rows = h0.index_select(0, inverse)
    if mode == "b":
        assert torch.equal(rows.view(torch.uint8), rows[::4].repeat_interleave(4, 0).view(torch.uint8))
        rows = rows[::4].contiguous()
    return rows


def _trace(vi, px, grid, mode):
    """Check real module entries and retain just the two taps and endpoint witnesses."""
    state, blocks, segments = {}, [], {}
    side = SIDES[mode]
    n = 4 * side * side

    def project(module, args, patch):
        assert not state and args[0] is px and patch.shape == (2304, 1280)
        rows, mean = regrid(patch, mode)
        state.update(patch=patch, mean=mean)
        if mode != "a":
            return rows

    def inspect(i):
        def block(module, args, kwargs, out):
            assert i == len(blocks) + 1 and args[0].shape == out.shape == (n, 1280)
            assert args[0].dtype == out.dtype == torch.bfloat16
            blocks.append(len(args[0]))
            if i == 1:
                state.update(h0=args[0], position=kwargs["position_embeddings"])
            # Native forward shares the same two segment tensors and phases across depth.
            cu = kwargs["cu_seqlens"]
            assert segments.setdefault(i in FULL, cu) is cu
            assert kwargs["position_embeddings"] is state["position"]
            if i in (16, 24):
                state[f"h{i}"] = out
        return block

    def merge(module, args, out):
        assert len(blocks) == 32 and "merged" not in state
        state.update(merger=len(args[0]), merged=out)

    with ExitStack() as hooks:
        hooks.enter_context(vi.patch_embed.register_forward_hook(project))
        for i, layer in enumerate(vi.blocks, 1):
            hooks.enter_context(layer.register_forward_hook(inspect(i), with_kwargs=True))
        hooks.enter_context(vi.merger.register_forward_hook(merge))
        z = vi(px, grid_thw=grid)
    assert blocks == [n] * 32 and state["merger"] == n
    assert segments[True].tolist() == [0, n] and segments[False].tolist() == list(range(0, n + 1, 64))
    return state, z, blocks, segments[False].tolist()


def _forward(vi, px, grid, mode):
    side = SIDES[mode]
    state, z, blocks, windows = _trace(vi, px, grid, mode)
    window, xy = coordinates(side, px.device)
    inverse = window.argsort()
    # Construct rotary phases directly from physical subpatch coordinates.
    phase = vi.rotary_pos_emb(2 * side)[xy].flatten(1).repeat(1, 2)
    cos, sin = state["position"]
    assert torch.equal(cos, phase.cos()) and torch.equal(sin, phase.sin())
    patch, mean, h0 = (state[k] for k in ("patch", "mean", "h0"))
    restored = recover(h0, xy, mode)
    expected = patch if mode == "a" else mean
    assert torch.equal(restored.view(torch.uint8), expected.view(torch.uint8))
    assert z.shape == (side * side, 3584) and z.dtype == torch.bfloat16
    assert torch.equal(z, state["merged"].index_select(0, inverse))
    features = {k: state[k].reshape(-1, 4, 1280).index_select(0, inverse) for k in ("h16", "h24")}
    features["z"] = z
    assert all(torch.isfinite(t).all() for t in features.values())
    tensors = dict(patch=patch, mean=mean, recovered=restored, h0=h0, window=window,
                   xy=xy, cos=cos, sin=sin, **features)
    proof = dict(grid=grid[0].tolist(), patch=len(patch), blocks=blocks, merger=state["merger"],
                 full=FULL, windows=windows, hashes={k: tensor_digest(t) for k, t in tensors.items()})
    return features, proof, dose(patch, mean) if mode == "a" else None


@torch.no_grad()
def encode(vi, pixels):
    px, grid = pixels
    assert grid.tolist() == [[1, 48, 48]] and px.shape == (2304, 1176) and px.dtype == torch.bfloat16
    assert len(vi.blocks) == 32 and [i + 1 for i in vi.fullatt_block_indexes] == FULL
    assert vi.spatial_merge_unit == 4
    features, proofs = {}, {}
    for mode in MODES:
        thw = grid.new_tensor([[1, 24, 24]]) if mode == "c" else grid
        features[mode], proofs[mode], change = _forward(vi, px, thw, mode)
        if mode == "a":
            measured = change
    for k in ("patch", "mean"):
        assert len({p["hashes"][k] for p in proofs.values()}) == 1
    return features, dict(pixels_sha256=tensor_digest(px), dose=measured, modes=proofs)
