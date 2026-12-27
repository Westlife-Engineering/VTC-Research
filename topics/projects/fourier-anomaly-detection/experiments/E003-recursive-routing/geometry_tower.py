"""R108. Cross window membership, vision RoPE and LM M-RoPE on the same 336 pixels."""
from __future__ import annotations

from contextlib import contextmanager
from typing import NamedTuple

import numpy as np
import torch

import mosaic_tower as mt


class Canvas(NamedTuple):
    text: str
    ids: torch.Tensor
    mask: torch.Tensor
    grid: torch.Tensor
    pos: torch.Tensor


class Batch(NamedTuple):
    pixels: torch.Tensor
    low: Canvas
    high: Canvas
    packed_sha: str | None


def _bit(x):
    if type(x) is not int or x not in (0,1):
        raise ValueError("expected a Python int in {0,1}")
    return x


def _same(x,y):
    assert (x.shape,x.device,x.dtype)==(y.shape,y.device,y.dtype)
    assert torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8))


def layout(w,r):
    """The rotary lookup is expressed on one common 24x24 merger canvas."""
    _bit(w)
    _bit(r)
    base = mt.layout(np.zeros((12,12),bool),corner=0)
    if w==0:
        # Traverse 3x3 local windows, each containing 4x4 four-patch groups.
        index = np.arange(144,dtype=np.int64).reshape(3,4,3,4).transpose(0,2,1,3).flatten()
        base = base._replace(window=index,cu=np.arange(0,577,64,dtype=np.int32))
    if r==0:
        # HF constructs the same frequencies on every grid. Consecutive 336
        # patch positions are the upper left 24x24 patches of the larger table.
        ids = np.arange(576,dtype=np.int64).reshape(24,24)[:12,:12].flatten()
        base = base._replace(keep=ids)
    return base


def _canvas(host,view,side):
    from ivt.spec import PROMPT
    proc = host.processor
    turns = [dict(role="user",content=[dict(type="image",image=view),dict(type="text",text=PROMPT)])]
    text = proc.apply_chat_template(turns,tokenize=False,add_generation_prompt=True,add_vision_id=False)
    b = proc(text=[text],images=[view],return_tensors="pt")
    if b["image_grid_thw"].tolist()!=[[1,2*side,2*side]]:
        raise ValueError("processor changed the vision grid")
    ids,mask,grid = (b[k].to(host.device) for k in ("input_ids","attention_mask","image_grid_thw"))
    pos = host.q._build_position_ids(host.model,b,ids,mask,grid)
    assert ids.shape==mask.shape==(1,37+side**2) and pos.shape==(3,1,37+side**2)
    assert ids.dtype==pos.dtype==torch.long
    return Canvas(text,ids,mask,grid,pos),b["pixel_values"]


@torch.inference_mode()
def inputs(host,image,*,check=False):
    large,small = mt.views(image)
    low,packed = _canvas(host,small,12)
    high,unused = _canvas(host,large,24)
    assert low.text==high.text
    mt._cpu_pixels(packed,144)
    if check:
        aux = host.processor.image_processor(images=[small],videos=None,return_tensors="pt")
        coarse = mt.pack(unused,aux["pixel_values"],layout(1,1))
        _same(packed,coarse)
    # Only 336 pixel values enter the device-side batch. The 672 processor
    # pass supplies the R97 template and coordinates, never vision features.
    pixels = packed.to(device=host.device,dtype=torch.bfloat16)
    return Batch(pixels,low,high,mt._sha(packed) if check else None)


@contextmanager
def _observe(vi,batch,plan,w,r):
    """Audit a single real invocation of mt.tower without replacing a model method."""
    px = batch.pixels
    if w:
        ref = layout(1,1)
        mt._check_plan(vi,batch.high.grid,ref)
        assert np.array_equal(plan.window,ref.window) and np.array_equal(plan.cu,ref.cu)
    else:
        index,bounds = vi.get_window_index(batch.low.grid)
        assert np.array_equal(index.cpu().numpy(),plan.window)
        assert np.array_equal(np.unique(bounds),plan.cu)
    window = torch.from_numpy(plan.window).to(px.device)
    indices = torch.from_numpy(plan.keep[plan.window]).to(px.device)
    theta = vi.rot_pos_emb(batch.high.grid).reshape(576,4,-1)[indices].reshape(576,-1)
    if not r:
        native = vi.rot_pos_emb(batch.low.grid).reshape(144,4,-1)[window].reshape(576,-1)
        _same(theta,native)
    emb = torch.cat((theta,theta),dim=-1)
    expected = (emb.cos(),emb.sin())
    audit = dict(packed_sha=batch.packed_sha,rotary_sha=mt._sha(theta))
    assert audit["packed_sha"] is not None
    seen,handles = [],[]

    def embedded(module,args,out):
        _same(args[0],px)
        assert out.ndim==2 and len(out)==576
        audit["embed_sha"] = mt._sha(out)
        audit["window_embed_sha"] = mt._sha(out.reshape(144,4,-1)[window].reshape(576,-1))

    def before(module,args,kwargs):
        i = len(seen)
        assert module is vi.blocks[i] and len(args[0])==576
        cu = kwargs["cu_seqlens"]
        assert cu.dtype==torch.int32
        assert cu.tolist()==([0,576] if i in vi.fullatt_block_indexes else plan.cu.tolist())
        for actual,ref in zip(kwargs["position_embeddings"],expected,strict=True):
            _same(actual,ref)
        if i==0:
            assert mt._sha(args[0])==audit["window_embed_sha"]
        seen.append(i)

    def merged(module,args,out):
        assert len(args[0])==576 and len(out)==144
        audit.update(premerge_sha=mt._sha(args[0]),merged_sha=mt._sha(out),
                     active_sha=mt._sha(out[torch.argsort(window)]))
    try:
        handles.append(vi.patch_embed.register_forward_hook(embedded))
        for block in vi.blocks:
            handles.append(block.register_forward_pre_hook(before,with_kwargs=True))
        handles.append(vi.merger.register_forward_hook(merged))
        yield audit
        assert seen==list(range(len(vi.blocks)))
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def _run(vi,batch,w,r,check):
    plan = layout(w,r)
    px = batch.pixels
    if px.shape!=(576,mt.WIDTH) or not px.is_contiguous() or px.dtype!=torch.bfloat16:
        raise ValueError("expected the 576 contiguous BF16 source patches")
    if batch.high.grid.tolist()!=mt.GRID or batch.low.grid.tolist()!=[[1,24,24]]:
        raise ValueError("unexpected prompt grids")
    # R97's built-in audit assumes that W and R refer to the same sparse
    # canvas. Audit the independent axes here, with the same underlying tower.
    if check:
        with _observe(vi,batch,plan,w,r) as audit:
            visual,raw = mt.tower(vi,px,batch.high.grid,plan)
    else:
        visual,raw = mt.tower(vi,px,batch.high.grid,plan)
    assert raw["window_sha"]==mt._sha(plan.keep[plan.window])
    info = {k:raw[k] for k in ("patch_rows","merger_rows","block_rows","global_blocks","window_lengths")}
    info.update(w=w,r=r,window_sha=mt._sha(plan.window),rotary_ids_sha=mt._sha(plan.keep),
                pixels_sha=mt._sha(px),active_sha=mt._sha(visual))
    if check:
        assert torch.isfinite(visual).all() and audit["active_sha"]==info["active_sha"]
        info["audit"] = dict(audit,pixels_sha=info["pixels_sha"])
    return visual,info


def tower(host,batch,w,r,*,check=False):
    visual,info = _run(host.vi,batch,w,r,check)
    assert visual.shape==(144,3584) and visual.dtype==torch.bfloat16
    assert info["block_rows"]==[576]*32 and info["global_blocks"]==[7,15,23,31]
    return visual,info


@torch.inference_mode()
def prompt(host,batch,visual,l,*,check=False):
    """Keep the original 336 prompt or compact the 672 prompt using the R97 upper-left IDs."""
    from ivt.model import Prompt
    _bit(l)
    if visual.shape!=(144,3584) or visual.dtype!=torch.bfloat16 or visual.device!=batch.pixels.device:
        raise ValueError("expected 144 real BF16 merger rows on the input device")
    text,ids,mask,grid,pos = batch.high if l else batch.low
    if l:
        keep = torch.from_numpy(layout(1,1).keep).to(visual.device)
        p = mt._prompt(host,{"image_grid_thw":grid},text,visual,keep,ids,mask,pos,check)
    else:
        keep = None
        qpos = torch.nonzero(ids[0]==host.vtoken).flatten()
        assert len(qpos)==144
        hidden = host.model.get_input_embeddings()(ids)
        hidden[0,qpos] = visual
        p = Prompt(ids,mask,pos,hidden,visual,(12,12),qpos,0,{},None,grid.tolist(),text)
    if check:
        assert (mask==1).all() and (p.qpos.diff()==1).all() and torch.isfinite(visual).all()
        x,m,coords = host.compact(p,keep,True)
        assert x.shape==(1,181,3584) and m.shape==(1,181) and coords.shape==(3,1,181)
        start = int(p.qpos[0])
        _same(x[0,start:start+144],visual)
    return p,keep


@torch.inference_mode()
def check_pair(host,batch,visual):
    """Same compact tokens and active embeddings. Only numerical M-RoPE positions may differ."""
    low,k0 = prompt(host,batch,visual,0,check=True)
    high,k1 = prompt(host,batch,visual,1,check=True)
    x0,m0,p0 = host.compact(low,k0,True)
    x1,m1,p1 = host.compact(high,k1,True)
    _same(x0,x1)
    _same(m0,m1)
    first = int(low.qpos[0])
    assert 0<first<37 and first==int(high.qpos[0])
    live = torch.ones(613,dtype=torch.bool,device=visual.device)
    live[high.qpos] = False
    live[high.qpos[k1]] = True
    _same(low.inputs,high.inputs[:,live])
    assert torch.count_nonzero(high.hidden[0,~live])==0
    for p,scale in ((p0,1),(p1,2)):
        image = torch.arange(144,device=p.device)
        end = first+144
        text = torch.arange(37,device=p.device)
        visual_ids = torch.stack((torch.zeros_like(image),image//12,image%12))
        assert torch.equal(p[:,0,:first],text[:first].expand(3,-1))
        assert torch.equal(p[:,0,first:end],first+scale*visual_ids)
        assert torch.equal(p[:,0,end:],(text[first:]+12*scale).expand(3,-1))


@torch.inference_mode()
def check_diagonal(host,image,w,p,keep):
    """Deliberate extra unshared R97 parent forward for small-batch verification."""
    from ivt.spec import PROMPT
    if _bit(w):
        parent,ids,_ = mt.prepare(host,image,np.zeros((12,12),bool),corner=0,check=True)
        _same(ids,keep)
    else:
        parent = host.prepare(image,PROMPT,edge=336,check=True)
        assert keep is None
    mt.assert_full(p,parent)


def prepare(host,image,w,r,l,*,check=False):
    _bit(w)
    _bit(r)
    _bit(l)
    batch = inputs(host,image,check=check)
    visual,info = tower(host,batch,w,r,check=check)
    p,keep = prompt(host,batch,visual,l,check=check)
    return p,keep,info
