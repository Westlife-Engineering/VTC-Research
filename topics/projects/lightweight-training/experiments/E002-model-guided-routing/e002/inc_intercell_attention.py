"""O3/K10: change only the strict query-image predecessor reads at prefill.

Each cell retains its live self edge and the complete normal/text prefix.
Post-image readers and the decoding cache use the evolving, mixed cells.
The counterfactual adds a float32 attention difference to stock BF16 SDPA.
"""
import base64
from contextlib import contextmanager

import torch

from . import inc_text_source_attention as ops, lm as engine
from .inc_label_inputs import require

ARMS = ("11","00","10","01","mask","value")
ANCHORS = ARMS[:2]
SLOT = ops.SLOT
LAYERS = ops.LAYERS
DOSE = ["prior_before","prior_after","attention_tv","delta_l2"]
ERRORS = ["probability_sum","stock_vs_float","modified_vs_float"]


def masks(device):
    i = torch.arange(SLOT.start,SLOT.stop,device=device)[:,None]
    j = torch.arange(SLOT.stop,device=device)[None,:]
    strict = (j>=SLOT.start) & (j<i)
    return j<=i,strict


def layer(stock,query,key,value,prior,arm,allowed,strict):
    """Return stock with a row-local correction, and on-device evidence.

    Prior is [K,V] from an unmodified endpoint, covering the 24 query slots.
    No donor column replaces the live diagonal. The second term below
    updates values only where the corresponding changed weight is legal.
    """
    require(arm in ARMS and (prior is not None)==(arm in ("10","01","value")),
            "wrong prior source")
    local = torch.stack((key[:,:,SLOT],value[:,:,SLOT]))
    dk,dv = local if prior is None else prior
    use_k = dk if arm in ("10","01") else local[0]
    use_v = dv if arm in ("10","01","value") else local[1]
    used = torch.stack((use_k,use_v))
    diff = (used[...,:-1,:]!=local[...,:-1,:]).any(-1).any(2).sum(-1).flatten()

    # 4 KV heads, 7 queries each. Retain the batch dimension for GQA.
    q = query[:,:,SLOT].float()
    k = key[:,:,:SLOT.stop]
    v = value[:,:,:SLOT.stop]
    def expand(x):
        return engine.repeat_kv(x,7).float()

    def logits(x):
        return (q @ expand(x).transpose(-2,-1)) * (128**-.5)

    base = logits(k).masked_fill(~allowed,-torch.inf)
    if arm=="mask":
        switched = base.masked_fill(strict,-torch.inf)
    else:
        # Equal matrix shapes for the identity replay and all K substitutions.
        alt = torch.cat((k[:,:,:SLOT.start],use_k),dim=2)
        switched = torch.where(strict,logits(alt),base)
    p = base.softmax(-1)
    w = switched.softmax(-1)
    prefix = strict[:,SLOT]
    before = p[...,SLOT]*prefix
    after = w[...,SLOT]*prefix
    live_v = expand(v)
    y = p @ live_v
    other = (w @ live_v) + after @ expand(use_v.float()-local[1].float())
    delta = other-y
    original = stock[:,SLOT].transpose(1,2)
    moved = (original.float()+delta).to(stock.dtype)
    out = stock.clone()
    out[:,SLOT] = moved.transpose(1,2)

    changed = (out!=stock).flatten(2).any(-1)[0]
    dose = torch.stack((before.sum(-1),after.sum(-1),(w-p).abs().sum(-1)*.5,
                        torch.linalg.vector_norm(delta,dim=-1)),dim=-1)[0,:,1:].mean(1)
    errors = torch.stack((torch.maximum((w.sum(-1)-1).abs().amax(),(p.sum(-1)-1).abs().amax()),
                          (original.float()-y).abs().amax(),(moved.float()-other).abs().amax()))
    scales = torch.stack((y.abs().amax(),other.abs().amax()))
    ok = (~changed[:SLOT.start+1].any() & ~changed[SLOT.stop:].any()
          & (delta[:,:,0]==0).all() & (w.masked_fill(allowed,0)==0).all())
    if arm in ANCHORS or arm=="value":
        ok &= (p==w).all()
    if arm in ANCHORS:
        ok &= (delta==0).all() & ~changed.any()
    if arm=="mask":
        ok &= (after==0).all()
    # Verify the actual operand tensor and the active value channels.
    if prior is not None:
        ok &= (used[1]==prior[1]).all() & (used[0]==(local[0] if arm=="value" else prior[0])).all()
    return out,local,(ok,changed.sum(),diff,dose,errors,scales)


def summarize(evidence,arm,edges):
    ok,changed,diff,dose,errors,scales = (torch.stack(x) for x in zip(*evidence,strict=True))
    require(len(evidence)==LAYERS and edges==list(range(24)) and dose.shape==(LAYERS,28,4)
            and ok.all().item() and torch.isfinite(dose).all().item()
            and torch.isfinite(errors).all().item() and torch.isfinite(scales).all().item(),
            "intercell bounds or nonfinite output")
    require((errors[:,0]<=2e-6).all().item() and (errors[:,1]<=.02*scales[:,0]+1e-5).all().item()
            and (errors[:,2]<=errors[:,1]*1.005+.005*scales[:,1]+1e-5).all().item(),
            "intercell numerical residual")
    if arm not in ANCHORS:
        require(changed.sum().item()>0,"intercell intervention had no effect")
    if arm in ("10","01","value"):
        require((diff[:,1]>0).all().item() and (diff[:,0]>0 if arm!="value" else diff[:,0]==0).all().item(),
                "wrong changed predecessor operands")
    encoded = base64.b64encode(dose.cpu().numpy().astype("<f4",copy=False).tobytes()).decode("ascii")
    return dict(checked=True,unchanged=True,edges=edges,changed=changed.tolist(),kv_diff=diff.tolist(),
                errors=errors.tolist(),scales=scales.tolist(),dose=encoded)


@contextmanager
def mixed(lm,pack,arm,prior=None):
    """Capture the two endpoint trajectories or replay a frozen predecessor."""
    n = ops.boundaries(pack)[-1]
    require(arm in ARMS and lm.n_layers==LAYERS and not torch.backends.cuda.matmul.allow_tf32
            and (prior is not None)==(arm in ("10","01","value")),"unexpected arm, TF32 or prior")
    if prior is not None:
        require(prior.shape==(LAYERS,2,1,4,24,128) and prior.dtype==torch.bfloat16,"wrong source cache")
    allowed,strict = masks(pack.embeds.device)
    table,name = engine.ALL_ATTENTION_FUNCTIONS,engine.ATTENTION_NAME
    original = table[name]
    require(original is engine._attention and engine._REQUEST is None,"inherited instrumentation")
    local,evidence,checks = [],[],[]
    state = {}

    def attention(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,is_causal=None,**kw):
        i = module.layer_idx
        require(i==len(local) and query.shape==(1,28,n,128) and key.shape==value.shape==(1,4,n,128)
                and query.dtype==key.dtype==value.dtype==torch.bfloat16 and module.is_causal
                and module.num_key_value_groups==7 and attention_mask is None and not dropout
                and is_causal is not False and scaling==128**-.5 and kw.get("sliding_window") is None,
                "unexpected prefill")
        stock,extra = original(module,query,key,value,attention_mask,dropout,scaling,is_causal,**kw)
        out,block,report = layer(stock,query,key,value,None if prior is None else prior[i],arm,allowed,strict)
        local.append(block)
        evidence.append(report)
        return out,extra

    def cache(module,args,output):
        require(len(local)==LAYERS,"incomplete prefill")
        if not checks:
            state["kv"] = torch.stack(local)
        now = ops.query_cache(output.past_key_values,n+len(checks))
        checks.append((now==state["kv"]).all())

    hook = lm.text.register_forward_hook(cache)
    table[name] = attention
    try:
        yield state
    finally:
        table[name] = original
        hook.remove()
    require(checks and torch.stack(checks).all().item(),"non-live image KV in prefill or decoding")
    live = state["kv"]
    require(torch.isfinite(live).all().item(),"nonfinite live cache")
    hashes = ops.digest_pair(live)
    state.update(summarize(evidence,arm,strict.sum(1).tolist()))
    state.update(live=hashes,initial=ops.digest_pair(live[:1]),first=ops.digest_pair(live[...,:1,:]),
                 prior=ops.digest_pair(prior) if prior is not None else hashes if arm in ANCHORS else None,
                 steps=len(checks),cache_checked=True)
