"""Same FP32 correction and checks; instrument precision of the mass witness on a resumed shard."""
import argparse
import json
import math
from pathlib import Path
import shutil
import torch
from . import inc_weight as impl
from .config import run_dir,digest
from .runlog import write_json


def inspect(q,k,ref,scale,odds,p0,p1):
    # Distinguish finite precision in logit addition from the posterior sum and
    # the subtraction of near-equal floats in 1 + (odds - 1) * p0.
    cut=int(ref[-1])+1
    logits=torch.bmm(q[:,cut:].float(),k.float().transpose(1,2))*scale
    axis=torch.arange(q.shape[1],device=q.device)
    logits.masked_fill_((axis[None,:]>axis[cut:,None])[None],-torch.inf)
    exact=logits.double()
    before=exact.softmax(-1)[:,:,ref].sum(-1)
    expected=odds*before/(1+(odds-1.)*before)
    exact[:,:,ref]+=math.log(odds)
    logits[:,:,ref]+=math.log(odds)
    ideal=exact.softmax(-1)[:,:,ref].sum(-1)
    implemented=logits.double().softmax(-1)[:,:,ref].sum(-1)
    errors=dict(prior_fp32=float((p0-before).abs().max()),
                ideal_check=float((ideal-expected).abs().max()),
                rounding=float((implemented-ideal).abs().max()),
                post_fp32=float((p1-implemented).abs().max()),
                observed=float((p1-expected).abs().max()))
    return errors


def stabilized(q,k,v,ref,scale,odds):
    """Center before adding log(odds) to avoid cancellation at large positive logits."""
    cut=int(ref[-1])+1
    logits=torch.bmm(q[:,cut:].float(),k.float().transpose(1,2))*scale
    axis=torch.arange(q.shape[1],device=q.device)
    logits.masked_fill_((axis[None,:]>axis[cut:,None])[None],-torch.inf)
    orig=logits.softmax(-1)
    logits=logits-logits.amax(-1,keepdim=True)
    logits[:,:,ref]+=math.log(odds)
    edited=logits.softmax(-1)
    p0=orig[:,:,ref].sum(2)
    p1=edited[:,:,ref].sum(2)
    delta=torch.bmm(edited-orig,v.float()).transpose(0,1)
    residual=(p1-odds*p0/(1.+(odds-1.)*p0)).abs().amax()
    return delta,p0,p1,residual


def main():
    parser=argparse.ArgumentParser()
    for name in ("source","pairs","previous"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--arms",required=True,nargs="+")
    parser.add_argument("--stabilize",action="store_true")
    args=parser.parse_args()
    prior=args.previous.resolve(strict=True)
    root=run_dir()
    assert prior.is_relative_to(root.parents[2]/"work") and prior!=root
    prefix=prior/"answers/native.jsonl"
    target=root/"answers/native.jsonl"
    assert digest(args.pairs)==digest(prior/"pairs.json") and not target.exists()
    assert not json.loads((prior/"logs/latest.json").read_text())["passed"]
    assert json.loads((prior/"provenance/native.json").read_text())["weight"]==digest(impl.__file__)
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(prefix,target)
    assert digest(prefix)==digest(target)
    m=dict(previous=str(prior),sha256=digest(prefix),rows=sum(1 for _ in prefix.open()),checks=[])
    out=root/"provenance/precision.json"
    write_json(out,m)
    correction=impl.correction
    def instrument(q,k,v,ref,scale,odds):
        delta,p0,p1,error=correction(q,k,v,ref,scale,odds)
        if not bool(torch.isfinite(error)) or error.item()>=1.9e-5:
            stats=inspect(q,k,ref,scale,odds,p0,p1)
            m["checks"].append(dict(odds=odds,original=error.item(),**stats))
            write_json(out,m)
            if args.stabilize and stats["observed"]>=2.e-5:
                # Only the failed layer. Preserve the original failed witness, validated prefix
                # and all earlier outputs. Centering leaves the intended odds exactly unchanged.
                delta,p0,p1,error=stabilized(q,k,v,ref,scale,odds)
                stats=inspect(q,k,ref,scale,odds,p0,p1)
                m["checks"][-1]["centered"]=dict(residual=error.item(),**stats)
                write_json(out,m)
                assert error.item()<2.e-5
            # Same 2e-5 condition on the applied mass.
            assert stats["ideal_check"]<1.e-10 and stats["observed"]<2.e-5
            error=error.new_tensor(stats["observed"])
        return delta,p0,p1,error
    impl.correction=instrument
    try:
        impl.run(args)
    finally:
        impl.correction=correction
    assert digest(prior/"provenance/native.json")==digest(root/"provenance/native.json")
    with prefix.open("rb") as src, target.open("rb") as dst:
        assert src.read()==dst.read(prefix.stat().st_size)


if __name__=="__main__":
    main()
