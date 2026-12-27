"""Exact Qwen2.5-VL visual prefixes, no global patching.

Mirrors transformers 4.51.3 modeling_qwen2_5_vl.py:495-552. Execution stops at a
real block boundary. Keeping the cursor permits continuation without re-encoding.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from PIL import Image


@dataclass
class State:
    x: torch.Tensor
    rotary: tuple
    window: torch.Tensor
    full: torch.Tensor
    inverse: torch.Tensor
    layer: int
    side: int

    def raster(self):
        return self.x.reshape(-1, 4, 1280).index_select(0, self.inverse)


def pixels(engine, rgb, side):
    assert rgb.mode == "RGB" and side % 28 == 0
    resized = rgb.resize((side, side), Image.Resampling.BICUBIC)
    batch = engine.processor.image_processor(images=[resized], return_tensors="pt")
    assert batch["image_grid_thw"].tolist() == [[1, side//14, side//14]]
    return batch["pixel_values"].to(engine.device, dtype=torch.float16), batch["image_grid_thw"].to(engine.device)


def start(engine, rgb, side):
    px, grid = pixels(engine, rgb, side)
    return start_pixels(engine, px, grid, side)


def start_pixels(engine, px, grid, side):
    """Start with a preprocessed image. Also used for controlled pixel shifts."""
    vi = engine.vi
    x = vi.patch_embed(px)
    rot = vi.rot_pos_emb(grid)
    order, cu = vi.get_window_index(grid)
    win = torch.unique_consecutive(torch.tensor(cu, dtype=torch.int32, device=x.device))
    assert x.shape == ((side//14)**2, 1280)
    x = x.reshape(-1, 4, 1280)[order].reshape(-1, 1280)
    rot = rot.reshape(len(order), 4, -1)[order].reshape(len(x), -1)
    emb = torch.cat((rot, rot), dim=-1)
    full = torch.tensor([0, len(x)], device=x.device, dtype=torch.int32)
    return State(x, (emb.cos(), emb.sin()), win, full, order.argsort().to(x.device), 0, side)


def advance(engine, st, layer):
    assert st.layer <= layer <= len(engine.vi.blocks)
    for i in range(st.layer, layer):
        cu = st.full if i in engine.vi.fullatt_block_indexes else st.window
        st.x = engine.vi.blocks[i](st.x, cu_seqlens=cu, position_embeddings=st.rotary)
        st.layer += 1
    return st


def merger(engine, st):
    assert st.layer == len(engine.vi.blocks)
    return engine.vi.merger(st.x).index_select(0, st.inverse)


def visual_map(x, refs, far):
    """Unmerged query patches vs each reference. Average top cells only after retrieval."""
    n, q, d = x.shape
    z = F.normalize(x.float().reshape(-1,d),dim=-1)
    dist = None
    for bank in refs:
        sim = (z @ bank.T).view(n, q, n, q).amax(-1)
        local = sim.masked_fill_(far[:, None, :], -torch.inf).amax(2)
        dist = local if dist is None else torch.maximum(dist,local)
    return (1 - dist).amax(-1)


def normalized(x):
    return F.normalize(x.reshape(-1,x.shape[-1]).float(),dim=-1)


def top2(x):
    top = x.topk(2).values.double().mean()
    return float(top)
