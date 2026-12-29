"""ViT-level utilities shared by both towers: the stock prefix, block-by-block replay, and coordinate probes."""
from __future__ import annotations

import torch
from torch.nn import functional as F

TAPS = (7, 8, 15, 16, 23, 24, 31, 32)
CELLS = 576
PROBE = (0, 1, 23, 24, 25, 300, 552, 575)
GRID = [[1, 48, 48]]


def prefix(vi, pixel_values, grid_thw):
    """Replicates the stock vision forward up to the first block. Hidden states and RoPE come back in window order."""
    hidden = vi.patch_embed(pixel_values.to(vi.dtype))
    rotary = vi.rot_pos_emb(grid_thw)
    window_index, cu_window = vi.get_window_index(grid_thw)
    cu_window = torch.unique_consecutive(torch.tensor(cu_window, device=hidden.device, dtype=torch.int32))
    seq_len = hidden.size(0)
    unit = vi.spatial_merge_unit
    hidden = hidden.reshape(seq_len // unit, unit, -1)[window_index].reshape(seq_len, -1)
    rotary = rotary.reshape(seq_len // unit, unit, -1)[window_index].reshape(seq_len, -1)
    emb = torch.cat((rotary, rotary), -1)
    full = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(0, dtype=torch.int32)
    return hidden, (emb.cos(), emb.sin()), F.pad(full, (1, 0), value=0), cu_window, window_index


def blocks(vi, hidden, start, stop, cu, cu_window, position):
    """Run blocks `start` .. stop-1 (zero-based) exactly as the stock forward does."""
    for index in range(start, stop):
        segment = cu if index in vi.fullatt_block_indexes else cu_window
        hidden = vi.blocks[index](hidden, cu_seqlens=segment, position_embeddings=position)
    return hidden


def merge(vi, hidden, window_index):
    """Stock merger plus the single inverse permutation back to raster order."""
    return vi.merger(hidden)[torch.argsort(window_index)]


def inverse(window_index):
    """Raster cell -> window position; cell c then owns rows 4p .. 4p+3 of the window-ordered tensor."""
    return window_index.argsort()


def window_cells(cell, hw=(24, 24), size=4):
    """Cells of the `size` x `size` attention window that contains `cell`, without the cell itself."""
    h, w = hw
    r, c = divmod(cell, w)
    return [y * w + x for y in range(r // size * size, min(h, r // size * size + size))
            for x in range(c // size * size, min(w, c // size * size + size)) if y * w + x != cell]


def row_probe(vi, pixel_values, grid_thw=None):
    """Explicit row-number probe for the 576 cells and their 2x2 sub-blocks, in both directions.

    The processor emits rows in cell-major order: row 4c + s is cell c = 24 * row + col, sub-block
    s = 2 * dy + dx of the image (measured on a position-encoded image, 2026-12-28). In the window-ordered
    tensor a cell keeps its four rows consecutive at position argsort(window_index)[cell], and the merger maps
    four consecutive rows to one row before the stock inverse permutation. Each link is checked exactly.
    """
    grid_thw = torch.tensor(grid_thw or GRID, device=pixel_values.device)
    pixel_values = pixel_values.to(vi.dtype)
    with torch.no_grad():
        embedded = vi.patch_embed(pixel_values)
        hidden, _, _, _, window = prefix(vi, pixel_values, grid_thw)
        rows = torch.arange(2304, device=pixel_values.device)
        unit = torch.arange(4, device=pixel_values.device)
        moved = [(vi.patch_embed(perturb(pixel_values, cell)) - embedded).abs().amax(-1) > 0 for cell in PROBE]
        link = dict(pixel_to_patch=all(torch.equal(change, torch.isin(rows, 4 * cell + unit))
                                       for change, cell in zip(moved, PROBE)))
        link["raster_to_window"] = torch.equal(
            hidden.reshape(CELLS, 4, -1), embedded.reshape(CELLS, 4, -1).index_select(0, window.to(hidden.device)))
        merged = vi.merger(hidden)
        positions = inverse(window).to(hidden.device)
        moves = []
        for cell in (0, 25, 300, 575):
            changed = hidden.clone()
            position = int(positions[cell])
            changed[4 * position:4 * position + 4] = torch.roll(changed[4 * position:4 * position + 4], 7, dims=-1)
            moved = torch.nonzero((vi.merger(changed) - merged).abs().amax(-1) > 0).flatten()
            moves.append(moved.tolist() == [position] and int(window[position]) == cell)
        link["window_to_merger"] = all(moves)
        link["restored_order"] = torch.equal(merged[torch.argsort(window.to(merged.device))], merge(vi, hidden, window))
    return link


def perturb(pixel_values, cell):
    """Overwrite the four sub-patches of `cell` with a fixed ramp."""
    changed = pixel_values.clone()
    changed[4 * cell:4 * cell + 4] = torch.linspace(-4, 4, changed.shape[1], device=changed.device, dtype=changed.dtype)
    return changed
