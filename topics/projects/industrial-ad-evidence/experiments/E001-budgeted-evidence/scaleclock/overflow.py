"""MF01z arithmetic on demand, with no hash in the latency path."""
import torch
from multitask.precision import residual32

def guarded(e,px,grid,side,v):
    good=torch.isfinite(v).all(-1)
    if good.all():
        return v,None
    block=e.vi.blocks[-1]
    merge=e.vi.merger
    parts={}
    def capture(name):
        def store(module,args):parts[name]=args[0].clone()
        return store
    hooks=[mod.register_forward_pre_hook(capture(name)) for mod,name in
          [(block.norm2,'skip'),(block.mlp.down_proj,'x'),(merge,'original')]]
    def check_tap(mod,args,out):
        parts['ok']=torch.isfinite(out).all()
    hooks.append(e.vi.blocks[15].register_forward_hook(check_tap))
    try:
        z=e.vi(px,grid_thw=grid)
    finally:
        for h in hooks:h.remove()
    assert parts['ok'] and torch.equal(z.isfinite(),v.isfinite()) and torch.equal(z[good],v[good])
    proj=block.mlp.down_proj
    y,stats=residual32(parts['x'],parts['original'],proj.bias,proj.weight,parts['skip'])
    norm=merge.ln_q
    normalized=(y*torch.rsqrt(y.square().mean(-1,keepdim=True)+norm.variance_epsilon)).half()*norm.weight
    rebuilt=merge.mlp(normalized.view(-1,merge.hidden_size))[e.inverse(side)]
    assert torch.isfinite(rebuilt).all() and torch.equal(rebuilt[good],v[good])
    return rebuilt,dict(**stats,unchanged=int(good.sum()),bad_rows=(~good).nonzero().flatten().tolist(),finite_unchanged=True)
