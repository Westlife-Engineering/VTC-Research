"""R123. Every quality record gets a separate 672 RGB, tower, upload, real prefix, LM and score."""
import torch

from budget_clock import BudgetOnline
from budget_rgb_verify import validate
from control import append,digest
from frontend import Host,score
from mosaic_worker import capture
from route_arms import canonical
from runio import Shard,product,rgb,rows,sha_tensor
from timing_budget_evidence import SMALL,check_library,check_request,match_path
from timing_path_budget import ARMS,check_quality,check_fit
from worker import balanced,mask_evidence


def bare(online,host,image,s,arm):
    key=product(s)
    with capture(host.vi,True) as counts:
        result=online.request(host,image,key,arm)
    torch.cuda.synchronize()
    assert counts==[2304]*34+[576]
    row=online.describe(result,key,arm)
    row.update(role=s["role"],id=s["id"],sha256=s["sha256"],arm=arm)
    check_request(row,online.meta[arm][key],product=key)
    return row


def process(online,host,image,s,arm,audit):
    key=product(s)
    with capture(host.vi,audit) as counts:
        p,order,trace=online.source[key,arm].route(host,image,192,inspect=True)
    if audit:
        assert counts==[2304]*34+[576]
        assert host.options(p,["Yes","No"])==[9454,2753]
    keep=canonical(order,p,trace["steps"])
    ans=score(host,p,keep,audit=audit)
    torch.cuda.synchronize()
    row=online.describe((p,keep,trace,ans),key,arm)
    active=p.hidden[0,p.qpos[keep]]
    assert active.shape==(len(order),3584) and torch.equal(active,p.query[keep])
    row.update(role=s["role"],id=s["id"],sha256=s["sha256"],arm=arm,active_sha=sha_tensor(active),
               order=order.tolist(),readout_arm=arm,**mask_evidence(s,row["selected"]))
    meta=online.meta[arm][key]
    check_quality(row,meta,audit=audit)
    check_fit(key,row,meta)
    if audit:
        match_path(bare(online,host,image,s,arm),row)
    return row


@torch.inference_mode()
def main():
    ex=Shard()
    cfg=ex.cfg
    validate(cfg,ex.f)
    audit=cfg["audit"]
    host=Host()
    data=balanced(rows(cfg["samples"]),ex.i,ex.n)
    arms=ARMS+([SMALL] if audit else [])
    log,meta,static=(ex.w/(k+".jsonl") for k in ("predictions","products","static"))
    active=None
    for i,s in enumerate(data):
        key=product(s)
        if key!=active:
            active=key
            bank=BudgetOnline(arms,[key],192,cfg["extensions"])
            frozen={a:bank.meta[a][key] for a in arms}
            for a,m in frozen.items():
                check_library(a,key,m)
            append(meta,dict(product=key,library=frozen,execution_payload_bytes=bank.execution_payload_bytes))
        with rgb(s) as image:
            image.load()
            for a in ARMS:
                append(log,process(bank,host,image,s,a,audit))
            if audit:
                append(static,bare(bank,host,image,s,SMALL))
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),predictions=(i+1)*len(ARMS),
                        peak=torch.cuda.max_memory_allocated(),id=s["id"])
    count=len(data)*len(ARMS)
    ex.finish([log,meta]+([static] if audit else []),images=len(data),rows=count,primary_forwards=count,
              audited_online=count if audit else 0,static=len(data) if audit else 0,
              id_hash=digest([s["id"] for s in data]),arms=ARMS,audit=audit)


if __name__=="__main__":
    main()
