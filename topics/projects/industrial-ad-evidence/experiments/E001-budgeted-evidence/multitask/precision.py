"""MF01z. Replay a final vision MLP overflow using a wider accumulator only for invalid scalars."""
import torch
from engine import tensor_hash


def residual32(x, original, bias, weights, skip):
    # x is the intact post-gate hidden state. A finite post-residual scalar
    # remains byte-for-byte the original half-precision result.
    assert torch.isfinite(x).all() and torch.isfinite(skip).all()
    bad = ~torch.isfinite(original)
    assert bad.any() and bad.sum()<16
    rows,cols = bad.nonzero(as_tuple=True)
    values = (x[rows].float()*weights[cols].float()).sum(1) + bias[cols].float()
    check = (x[rows].double()*weights[cols].double()).sum(1) + bias[cols].double()
    assert torch.allclose(values.double(),check,rtol=2e-6,atol=1e-4)
    values = values+skip[rows,cols].float()
    result = original.float()
    result[rows,cols] = values
    assert torch.isfinite(result).all()
    return result,dict(raw=check.tolist(),repaired=values.tolist(),rows=rows.tolist(),cols=cols.tolist())


def recover(e,p):
    vis = p["visual"]
    good = vis.isfinite().all(-1)
    if good.all():
        return None
    assert torch.isfinite(p["blocks"][16]).all()
    block = e.vi.blocks[-1]
    merge = e.vi.merger
    parts = {}
    def capture(name):
        def callback(module,args):
            parts[name] = args[0].clone()
        return callback
    handles = [m.register_forward_pre_hook(capture(k)) for m,k in
               ((block.norm2,"skip"),(block.mlp.down_proj,"x"),(merge,"original"))]
    try:
        duplicate = e.vi(p["pixels"],grid_thw=p["grid"])
    finally:
        for h in handles:
            h.remove()
    assert torch.equal(duplicate[good],vis[good]) and torch.equal(duplicate.isfinite(),vis.isfinite())
    proj = block.mlp.down_proj
    y,stats = residual32(parts["x"],parts["original"],proj.bias,proj.weight,parts["skip"])
    # Native merger uses a float32 mean-square then rounds before the RMSNorm weight.
    norm = merge.ln_q
    normalized = (y*torch.rsqrt(y.square().mean(-1,keepdim=True)+norm.variance_epsilon)).half()*norm.weight
    rebuilt = merge.mlp(normalized.view(-1,merge.hidden_size))[e.inverse(p["side"])]
    assert torch.equal(rebuilt[good],vis[good]) and rebuilt.isfinite().all()
    p["visual"] = rebuilt
    return dict(**stats,unchanged=int(good.sum()),bad_rows=(~good).nonzero().flatten().tolist(),
                digest=tensor_hash(rebuilt),finite_unchanged=True)
