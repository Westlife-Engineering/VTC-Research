"""B1 single-image Qwen2.5-VL 3B prefixes with independent local SDPA batches.

No global or instance patches. Inputs and state follow E001 vision.prefix.
Grouping follows E008 fourier_training._block_diagonal_sdpa, except that
the partition is computed once on CPU for a known square grid and retained.
"""
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch.nn.functional import scaled_dot_product_attention

from vision import prefix


@dataclass(frozen=True)
class Plan:
    lengths: tuple
    groups: tuple
    masks: tuple=()


@lru_cache(maxsize=24)
def plan(side):
    if side<56 or side%28:
        raise ValueError("expected square side divisible by 28")
    width=side//28
    # 112px = 4×4 merger cells per full window, each cell contains four patches.
    sizes=[min(4,width-i) for i in range(0,width,4)]
    lengths=tuple(4*h*w for h in sizes for w in sizes)
    groups=tuple((k,tuple(i for i,s in enumerate(lengths) if s==k))
                 for k in sorted(set(lengths),reverse=True))
    return Plan(lengths,groups)


@lru_cache(maxsize=12)
def segmented(side,device,tile=64):
    """Combine neighboring windows until an aligned cut; never join attention domains."""
    schedule=plan(side)
    if len(schedule.groups)==1:
        return schedule
    pieces=[]
    pending=[]
    current=0
    for length in schedule.lengths:
        pending.append(length)
        current+=length
        if current%tile==0:
            pieces.append(tuple(pending))
            pending=[]
    if pending:
        pieces.append(tuple(pending))
    lengths=tuple(map(sum,pieces))
    groups=tuple((n,tuple(i for i,s in enumerate(lengths) if s==n))
                 for n in sorted(set(lengths),reverse=True))
    masks=[]
    for length,positions in groups:
        if all(len(pieces[i])==1 for i in positions):
            masks.append(None)
        else:
            labels=torch.tensor([[k for k,size in enumerate(pieces[i]) for _ in range(size)]
                                 for i in positions],device=device)
            masks.append((labels[:,:,None]==labels[:,None,:])[:,None])
    return Plan(lengths,groups,tuple(masks))


@lru_cache(maxsize=4)
def dense_masks(side,device):
    seq=plan(side).lengths
    labels=torch.tensor([j for j,size in enumerate(seq) for _ in range(size)],device=device)
    local=(labels[:,None]==labels)[None]
    return local,torch.ones_like(local)


def batch(q,k,v,mask=None):
    """Apply SDPA to independent (B,L,H,D) sequences and restore token order."""
    z=scaled_dot_product_attention(q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),
                                   attn_mask=mask,dropout_p=0.0,is_causal=False)
    return z.transpose(1,2).flatten(0,1)


def attention(q,k,v,schedule):
    """Q,K,V are already in window order. None denotes a full-attention block."""
    if isinstance(schedule,torch.Tensor):
        return batch(q[None],k[None],v[None],mask=schedule)
    if schedule is None:
        return batch(q[None],k[None],v[None])
    lengths=schedule.lengths
    if len(schedule.groups)==1 and not schedule.masks:
        return batch(*(x.reshape(len(lengths),lengths[0],*x.shape[1:]) for x in (q,k,v)))
    chunks=[x.split(lengths,dim=0) for x in (q,k,v)]
    result=[None]*len(lengths)
    for j,(size,positions) in enumerate(schedule.groups):
        mask=schedule.masks[j] if schedule.masks else None
        z=batch(*(torch.stack([xs[i] for i in positions]) for xs in chunks),mask=mask)
        for i,part in zip(positions,z.split(size),strict=True):
            result[i]=part
    return torch.cat(result)


def _step(block,x,rotary,schedule):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
    mod=block.attn
    q,k,v=mod.qkv(block.norm1(x)).reshape(len(x),3,mod.num_heads,-1).unbind(1)
    q,k=apply_rotary_pos_emb_vision(q,k,*rotary)
    y=x+mod.proj(attention(q,k,v,schedule).reshape(len(x),-1))
    return y+block.mlp(block.norm2(y))


def _check_model(e):
    v=e.vi
    assert not v.training and (v.window_size,v.patch_size,v.spatial_merge_size)==(112,14,2)
    assert len(v.blocks)==32 and list(v.fullatt_block_indexes)==[7,15,23,31]


def geometry(e,px,grid,side,check=False):
    _check_model(e)
    vi=e.vi
    assert px.shape==((side//14)**2,1176) and grid.shape==(1,3)
    x=vi.patch_embed(px)
    rot=vi.rot_pos_emb(grid)
    order,cu=vi.get_window_index(grid)
    win=torch.unique_consecutive(torch.tensor(cu,dtype=torch.int32,device=x.device))
    x=x.reshape(-1,4,1280)[order].reshape(-1,1280)
    rot=rot.reshape(len(order),4,-1)[order].reshape(len(x),-1)
    emb=torch.cat((rot,rot),-1)
    st=prefix.State(x,(emb.cos(),emb.sin()),win,torch.tensor([0,len(x)],device=x.device,dtype=torch.int32),
                    order.argsort().to(x.device),0,side)
    if check:
        assert grid.tolist()==[[1,side//14,side//14]]
        assert tuple(win.diff().tolist())==plan(side).lengths
        assert torch.equal(order.sort().values,torch.arange((side//28)**2,device=order.device))
    return st


@torch.inference_mode()
def start(engine,rgb,side,check=False):
    """Begin a prefix without text processing, using exactly the T01 preprocessor."""
    px,grid=prefix.pixels(engine,rgb,side)
    return geometry(engine,px,grid,side,check)


@torch.inference_mode()
def advance(engine,st,layer,tile=None):
    """Mutate and return the cursor. st.raster() reads that layer in merger order."""
    _check_model(engine)
    assert st.layer<=layer<=32 and st.x.shape==((st.side//14)**2,1280)
    if tile==0:
        schedule,full=dense_masks(st.side,st.x.device)
    else:
        schedule=plan(st.side) if tile is None else segmented(st.side,st.x.device,tile)
        full=None
    for i in range(st.layer,layer):
        current=full if i in engine.vi.fullatt_block_indexes else schedule
        st.x=_step(engine.vi.blocks[i],st.x,st.rotary,current)
        st.layer=i+1
    return st


@torch.inference_mode()
def prepare(engine,image,side=672,taps=(),check=False,tile=None):
    """Return an Engine.read-compatible bundle after the complete grouped tower."""
    p=engine.inputs(image,side)
    pos,_=engine.model.get_rope_index(p["ids"],p["grid"],attention_mask=p["mask"])
    st=geometry(engine,p["pixels"],p["grid"],side,check)
    blocks={}
    assert len(set(taps))==len(taps) and all(1<=v<=32 for v in taps)
    for target in sorted(taps):
        blocks[target]=advance(engine,st,target,tile).raster()
    visual=prefix.merger(engine,advance(engine,st,32,tile))
    embeds=engine.model.get_input_embeddings()(p["ids"])
    pre,n=p["prefix"],p["n"]
    p.update(visual=visual,pos=pos,blocks=blocks,before=embeds[:,:pre].clone(),
             after=embeds[:,pre+n:].clone())
    return p
