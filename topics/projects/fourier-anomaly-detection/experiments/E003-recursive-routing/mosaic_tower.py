"""R97. Pack true mixed-resolution patch groups before the Qwen2.5-VL vision tower."""
from __future__ import annotations

from hashlib import sha256
import operator
from typing import NamedTuple

import numpy as np
from PIL import Image
import torch


HIGH = 576
LOW = 144
WIDTH = 3*2*14*14
GRID = [[1, 48, 48]]


class Layout(NamedTuple):
    corner: int
    fine: np.ndarray       # macro IDs
    keep: np.ndarray       # raster IDs on the 24x24 canvas
    source: np.ndarray     # 0..575 in the fine view, 576..719 in the coarse view
    window: np.ndarray     # compact raster to local-window traversal via x[window]
    cu: np.ndarray         # window boundaries in patches, including both endpoints


def views(image):
    """Use the same PIL views as the cue. Both views are direct resizes of the original."""
    if not isinstance(image, tuple):
        from mosaic_cues import views as resize
        image = resize(image)
    if len(image) != 2 or any(not isinstance(im, Image.Image) or im.mode != "RGB" or
                              im.size != (n, n) for im, n in zip(image, (672, 336), strict=True)):
        raise ValueError("expected a pair of RGB views in 672, 336 order")
    return image


def layout(fine, corner=0):
    if isinstance(fine, torch.Tensor):
        if fine.device.type != "cpu" or fine.dtype != torch.bool or fine.layout != torch.strided:
            raise ValueError("expected a dense CPU bool mask")
        fine = fine.numpy()
    if not isinstance(fine, np.ndarray) or fine.dtype != np.bool_ or fine.shape != (12, 12):
        raise ValueError("expected a 12x12 Boolean mask")
    if isinstance(corner, (bool, np.bool_)) or not 0 <= operator.index(corner) < 4:
        raise ValueError("corner must be 0, 1, 2 or 3")
    corner = operator.index(corner)
    y, x = np.divmod(np.arange(HIGH, dtype=np.int64), 24)
    macro = (y//2)*12 + x//2
    detailed = fine.ravel()[macro]
    keep = np.flatnonzero(detailed | ((y%2)*2 + x%2 == corner))
    source = np.where(detailed[keep], keep, HIGH + macro[keep])
    # Each macro lies in one 4x4 merger window. Window order is raster within raster.
    wid = (y[keep]//4)*6 + x[keep]//4
    window = np.argsort(wid, kind="stable")
    cu = np.zeros(37, dtype=np.int32)
    cu[1:] = 4*np.bincount(wid, minlength=36).cumsum()
    ids = np.flatnonzero(fine)
    assert len(keep) == LOW+3*len(ids) and cu[-1] == 4*len(keep)
    assert np.all(np.diff(cu) >= 16)
    return Layout(corner, ids, keep, source, window, cu)


def _cpu_pixels(x, cells):
    if (not isinstance(x, torch.Tensor) or x.device.type != "cpu" or x.dtype != torch.float32
            or x.shape != (4*cells, WIDTH) or not x.is_contiguous()):
        raise ValueError(f"expected {cells} contiguous CPU FP32 patch groups")
    return x.view(cells, 4, WIDTH)


def pack(high, low, plan):
    """Interleave complete row-major four-patch groups on the CPU, before H2D."""
    large = _cpu_pixels(high, HIGH)
    if len(plan.fine) == LOW:
        return high
    small = _cpu_pixels(low, LOW)
    if not len(plan.fine):
        return low
    source = torch.from_numpy(plan.source)
    fine = source < HIGH
    out = high.new_empty((len(source), 4, WIDTH))
    out[fine] = large.index_select(0, source[fine])
    out[~fine] = small.index_select(0, source[~fine]-HIGH)
    return out.view(-1, WIDTH)


def _sha(x):
    if isinstance(x, torch.Tensor):
        x = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _check_plan(vi, grid, plan):
    """Filter the library's rectangular window permutation solely for audit."""
    assert grid.tolist() == GRID
    original, bounds = vi.get_window_index(grid)
    cells = original.cpu().numpy()
    segments = np.unique(np.asarray(bounds, np.int64))//4
    selected = np.isin(cells, plan.keep)
    count = np.add.reduceat(selected.astype(np.int64), segments[:-1])
    assert np.array_equal(cells[selected], plan.keep[plan.window])
    assert np.array_equal(np.diff(plan.cu), 4*count)
    assert len(np.unique(plan.source)) == len(plan.keep)


@torch.inference_mode()
def tower(vi, pixels, grid, plan, *, check=False):
    """Use the installed HF modules. Only rotary coordinates use the full canvas."""
    n = len(plan.keep)
    if (pixels.shape != (4*n, WIDTH) or not pixels.is_contiguous()
            or grid.shape != (1, 3) or grid.device != pixels.device or vi.training
            or (vi.patch_size, vi.spatial_merge_size, vi.spatial_merge_unit, vi.window_size)
            != (14, 2, 4, 112)):
        raise ValueError("unexpected Qwen vision inputs or geometry")
    audit = {}
    if check:
        _check_plan(vi, grid, plan)
        audit["pixels_sha"] = _sha(pixels)
    state = vi.patch_embed(pixels)
    assert state.ndim == 2 and len(state) == 4*n
    if check:
        audit["embed_sha"] = _sha(state)
    rot = vi.rot_pos_emb(grid).reshape(HIGH, 4, -1)
    # Absolute 672 positions also for representatives from the 336 view.
    ids = plan.keep[plan.window]
    original = torch.from_numpy(ids).to(pixels.device)
    perm = torch.from_numpy(plan.window).to(pixels.device)
    state = state.reshape(n, 4, -1)[perm].reshape(4*n, -1)
    rot = rot[original].reshape(4*n, -1)
    emb = torch.cat((rot, rot), dim=-1)
    position = (emb.cos(), emb.sin())
    local = torch.from_numpy(plan.cu).to(pixels.device)
    full = torch.tensor([0, 4*n], device=pixels.device, dtype=torch.int32)
    if check:
        audit.update(rotary_sha=_sha(rot), window_embed_sha=_sha(state))
    rows, global_blocks = [], []
    for i, block in enumerate(vi.blocks):
        global_attention = i in vi.fullatt_block_indexes
        if global_attention:
            global_blocks.append(i)
        state = block(state, cu_seqlens=full if global_attention else local, position_embeddings=position)
        rows.append(len(state))
        assert len(state) == 4*n
    if check:
        audit["premerge_sha"] = _sha(state)
    merged = vi.merger(state)
    assert merged.ndim == 2 and len(merged) == n
    visual = merged[torch.argsort(perm), :]
    info = dict(corner=plan.corner, fine_count=len(plan.fine), coarse_count=LOW-len(plan.fine),
                patch_rows=len(pixels), merger_rows=len(merged), block_rows=rows,
                global_blocks=global_blocks, window_lengths=np.diff(plan.cu).tolist(),
                source_sha=_sha(plan.source), window_sha=_sha(ids))
    if check:
        assert torch.isfinite(visual).all() and torch.equal(visual[perm], merged)
        audit.update(merged_sha=_sha(merged), active_sha=_sha(visual))
        info["audit"] = audit
    return visual, info


def _prompt(host, buffers, text, visual, keep, ids, mask, pos, check):
    from ivt.model import Prompt
    qpos = torch.nonzero(ids[0] == host.vtoken).flatten()
    assert len(qpos) == HIGH and len(keep) == len(visual)
    # Shape-compatible placeholder canvas. Only keep is legal for LM compact().
    query = visual.new_zeros((HIGH, visual.size(1)))
    query.index_copy_(0, keep, visual)
    hidden = host.model.get_input_embeddings()(ids)
    hidden[0, qpos] = query
    p = Prompt(ids, mask, pos, hidden, query, (24, 24), qpos, 0, {}, None,
               buffers["image_grid_thw"].tolist(), text)
    if check:
        assert (mask == 1).all() and (qpos.diff() == 1).all() and (keep.diff() > 0).all()
        assert torch.equal(p.hidden[0, p.qpos], p.query)
        x, live, coords = host.compact(p, keep, True)
        used = torch.nonzero(p.inputs[0] != host.vtoken).flatten()
        chosen = p.qpos.index_select(0, keep)
        seq = torch.cat((chosen, used)).sort().values
        assert torch.equal(live, mask[:, seq]) and torch.equal(coords, pos[:, :, seq])
        assert torch.equal(x[0, ids[0, seq] == host.vtoken], visual)
    return p


@torch.inference_mode()
def prepare(host, image, fine, *, corner=0, check=False):
    """Build the original prompt canvas and explicit sorted keep for frontend.score."""
    from ivt.spec import PROMPT
    plan = layout(fine, corner)
    large, small = views(image)
    message = [dict(role="user", content=[dict(type="image", image=large),
                                          dict(type="text", text=PROMPT)])]
    proc = host.processor
    text = proc.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                    add_vision_id=False)
    b = proc(text=[text], images=[large], return_tensors="pt")
    if b["image_grid_thw"].tolist() != GRID:
        raise ValueError("processor changed the 672 canvas")
    low = None
    if len(plan.fine) != LOW:
        aux = proc.image_processor(images=[small], videos=None, return_tensors="pt")
        if aux["image_grid_thw"].tolist() != [[1, 24, 24]]:
            raise ValueError("processor changed the 336 canvas")
        low = aux["pixel_values"]
    packed = pack(b["pixel_values"], low, plan)
    ids, mask, grid = (b[k].to(host.device) for k in ("input_ids", "attention_mask", "image_grid_thw"))
    assert ids.shape == mask.shape == (1, 613)
    pixels = packed.to(device=host.device, dtype=torch.bfloat16)
    pos = host.q._build_position_ids(host.model, b, ids, mask, grid)
    visual, info = tower(host.vi, pixels, grid, plan, check=check)
    assert visual.shape == (len(plan.keep), 3584) and visual.dtype == torch.bfloat16
    assert info["block_rows"] == [len(pixels)]*32
    keep = torch.from_numpy(plan.keep).to(host.device)
    p = _prompt(host, b, text, visual, keep, ids, mask, pos, check)
    if check:
        info["audit"]["packed_sha"] = _sha(packed)
    return p, keep, info


def assert_full(p, legacy):
    """Check the all-fine control against a separately requested ordinary prepare."""
    for name in ("inputs", "mask", "pos", "hidden", "query", "qpos"):
        a, b = getattr(p, name), getattr(legacy, name)
        assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)), name
    for name in ("shape", "ref_n", "blocks", "inverse", "grid", "template"):
        assert getattr(p, name) == getattr(legacy, name), name
