"""ON02. Hold all rows entering the language model fixed apart from explicit manipulations."""
import torch

# How to treat the internal end/start pairs, which visual axes, and which final text positions.
VARIANTS={
    'split': ('none','v',False),
    'shift': ('none','v',True),
    'bare': ('none','i',True),
    'mark': ('interleaved','v',True),
    'images': ('interleaved','i',True),
    'stack_v': ('stack','v',True),
    'stack_i': ('stack','i',True),
    'blank_v': ('blank','v',True),
    'blank_i': ('blank','i',True),
    'time': ('interleaved','t',True),
    'space': ('interleaved','s',True),
}

def layout(t,arm,ix):
    markers,axes,late=VARIANTS[arm]
    loc=t['loc'].reshape(4,196)
    assert (loc-loc[:,0:1]==torch.arange(196,device=loc.device)).all()
    middle=(loc[:3,-1:]+loc.new_tensor([1,2])).flatten()
    assert (loc[1:,0]==loc[:3,-1]+3).all()
    want=loc.flatten()[ix]
    k=torch.arange(t['ids'].numel(),device=loc.device)
    last=loc[-1,-1]+1
    live=(k<loc[0,0])|(k>=last)
    live[want]=True
    if markers in ('interleaved','blank'):
        live[middle]=True
    if markers=='stack':
        idx=torch.cat([k[live&(k<last)],middle,k[k>=last]])
    else:
        idx=k[live]
    pos=t['pos'].clone()
    rel=pos[:,0,loc]-pos[0,0,loc[0,0]]
    g=torch.arange(196,device=loc.device)
    j=torch.arange(4,device=loc.device)
    assert (rel==16*j[None,:,None]+torch.stack([g*0,g//14,g%14])[:,None,:]).all()
    if axes in ('v','s'):
        pos[0,0,loc]-=15*j[:,None]
    if axes in ('v','t'):
        pos[1:,0,loc]-=16*j[None,:,None]
    if not late:
        assert axes=='v' and markers=='none'
        pos[:,:,k>=last]-=48
    is_visual=torch.zeros_like(k,dtype=torch.bool)
    is_visual[want]=True
    assert torch.equal(idx[is_visual[idx]],want)
    is_blank=torch.zeros_like(is_visual)
    if markers=='blank':
        is_blank[middle]=True
    return idx,pos[:,:,idx],is_visual[idx],is_blank[idx]
