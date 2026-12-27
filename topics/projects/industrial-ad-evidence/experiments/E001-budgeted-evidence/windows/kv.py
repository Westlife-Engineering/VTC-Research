"""Block-16 experiments. Every query here originates from the same high-resolution frame."""
import math
import torch
from kernels import packed
from windows.local import take


def project(block,x,rot):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision
    q,k,v=block.attn.qkv(block.norm1(x)).view(len(x),3,block.attn.num_heads,-1).unbind(1)
    q,k=apply_rotary_pos_emb_vision(q,k,*rot)
    return q,k,v


def finish(block,selected,q,k,v,mask=None):
    x=packed.batch(q[None],k[None],v[None],mask).reshape(len(selected),-1)
    y=selected+block.attn.proj(x)
    return y+block.mlp(block.norm2(y))


def background(ids):
    assert len(ids)==9
    occupied=torch.zeros(36,dtype=torch.bool,device=ids.device)
    occupied[ids]=True
    return occupied.int().argsort(stable=True)[:27]


def replace(all_rows,selected,ids):
    shape=all_rows.shape
    return all_rows.reshape(36,64,-1).index_copy(0,ids,selected.reshape(len(ids),64,-1)).view(shape)


def mean_features(x,rest,kind):
    z=take(x,rest).view(27,64,-1).float()
    y=z.mean(1,keepdim=True) if kind=="per_window" else z.mean((0,1),keepdim=True)
    return replace(x,y.expand_as(z).to(x.dtype),rest)


def attention_mask(keep,remaining,device,dtype):
    # Queries have one key per patch in active windows. All other windows have one representative.
    end=keep+remaining
    pad=(-end)%8
    bias=torch.full((1,1,1,end+pad),-torch.inf,dtype=dtype,device=device)
    bias[:,:,:,:keep]=0
    bias[:,:,:,keep:end]=math.log(64)
    return bias


def window_mean(x,ids):
    return take(x,ids).view(len(ids),64,*x.shape[1:]).float().mean(1).to(x.dtype)


def compact(x,ids,rest,pad):
    return torch.cat([take(x,ids),window_mean(x,rest),x.new_zeros((pad,*x.shape[1:]))])


def cached(block,selected,rot,ids,memory):
    q,k,v=project(block,selected,rot)
    return finish(block,selected,q,replace(memory[0],k,ids),replace(memory[1],v,ids))


def variant(name,block,selected,q,own,real,ids,rest,x,rot,mask):
    k,v=own
    if name=="own":
        pass
    elif name=="real":
        k,v=real
    elif name=="real_key":
        k=real[0]
    elif name=="real_value":
        v=real[1]
    elif name in ("per_window","pooled"):
        _,k,v=project(block,mean_features(x,rest,name),rot)
    elif name=="repeat":
        def averaged(t):
            avg=window_mean(t,rest)
            return replace(t,avg[:,None].expand(-1,64,-1,-1),rest)
        k,v=averaged(k),averaged(v)
    elif name=="compress":
        pad=mask.shape[-1]-len(selected)-len(rest)
        return finish(block,selected,q,compact(k,ids,rest,pad),compact(v,ids,rest,pad),mask)
    else:
        raise ValueError(name)
    return finish(block,selected,q,k,v)
