"""672² Qwen2.5-VL, select whole windows after block 16. No layer rewriting."""
from functools import lru_cache
import torch
from kernels import packed


def lattice(device):
    return torch.arange(576,device=device).view(6,4,6,4).permute(0,2,1,3).reshape(36,16)


def verify(e,state,cells):
    assert list(e.vi.fullatt_block_indexes)==[7,15,23,31] and state.side==672
    assert (state.window.diff()==64).all() and len(state.window)==37
    assert torch.equal(cells.flatten(),state.inverse.argsort())


def rank(scores,cells):
    z=scores[cells]
    return z.topk(2,dim=-1).values.mean(1).argsort(descending=True,stable=True)


@lru_cache(maxsize=36)
def schedule(n):
    assert 1<=n<=36
    return packed.Plan((64,)*n,((64,tuple(range(n))),))


def take(x,ids):
    return x.reshape(36,64,*x.shape[1:]).index_select(0,ids).flatten(0,1)


@torch.inference_mode()
def local(e,st,ids,taps=(20,),counterexample=False):
    assert st.side==672 and st.layer==16 and ids.dtype==torch.long and ids.ndim==1
    assert tuple(sorted(set(taps)))==taps and 17<=min(taps)<=max(taps)<24
    assert list(e.vi.fullatt_block_indexes)==[7,15,23,31]
    current=schedule(len(ids))
    x=take(st.x,ids)
    rot=tuple(take(z,ids) for z in st.rotary)
    out={}
    for i in range(16,max(taps)):
        x=packed._step(e.vi.blocks[i],x,rot,current)
        if i+1 in taps:
            out[i+1]=x.view(-1,4,1280)
    if counterexample:
        # The selected subset attends only to itself. This violates block 24 semantics.
        assert max(taps)==23
        out[24]=packed._step(e.vi.blocks[23],x,rot,None).view(-1,4,1280)
    return out


def distance(x,bank,far,idx=None):
    """H01 raw eight. Partial queries still compare to all references, adjacent cells included."""
    if idx is not None:
        far=far.index_select(0,idx)
    n=len(x)
    q=torch.nn.functional.normalize(x.float(),dim=-1)
    sim=q.reshape(n*4,-1) @ bank.view(-1,1280).T
    sim=sim.view(n,4,8,len(bank[0]),4).amax(-1)
    sim.masked_fill_(far[:,None,None,:],-torch.inf)
    return (1-sim.amax(-1).amax(-1)).amax(-1)
