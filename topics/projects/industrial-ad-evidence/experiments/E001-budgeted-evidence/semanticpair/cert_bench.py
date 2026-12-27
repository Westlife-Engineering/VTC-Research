"""C15c. Paired resident-feature to host-answer times including bounds and abstention."""
import json,sys
import numpy as np
import torch
from common import expired,parent_file,read_jsonl,save,OUT
from scorecard import read,parents,table
from accelerated.bench import stamp,timed
from smalltower.encoder import Small
from smalltower.resize import Tiles
from smalltower.search import Bank,feature,MARGIN
from roles.data import load_rgb
from semanticpair.cert_plan import P,original
from semanticpair.cert import readout,SIZE,MARGIN as SAFETY
from semanticpair.cert_runtime import ARMS,run,query
from timing import observe,stat


def trial(tower,curve,freeze,cuts,fits,p,out,pilot):
    rows,refs,x,_,fit=original(curve,p)
    assert fit==fits[p]
    expected=[query(y) for y in x]
    cut=max(z["score"] for z in expected[:16])
    assert cut==cuts[p]["D784"]
    imgs=list(map(load_rgb,refs))
    ref,t=timed(lambda:torch.stack([feature(tower,784,im) for im in imgs]))
    bank,b=timed(lambda:Bank(ref,(4,)))
    setup=dict(product=p,ref_ms=t["seconds"]*1.e3,bank_ms=b["seconds"]*1.e3,
           full=bank.keys.untyped_storage().nbytes(),extra=bank.bytes()[4],cut=cut)
    del ref
    events=[]
    for i,r in enumerate(rows[:24] if pilot else rows):
        expired()
        feat=feature(tower,784,load_rgb(r))
        uid=r["id"]
        alert=expected[i]["score"]>cut
        if i>=16:
            pos=freeze.pop(uid)
            assert pos["alert"]==alert and pos["product"]==p
        offset=i%len(ARMS)
        order=ARMS[offset:]+ARMS[:offset]
        for phase in (("forward","reverse") if i>=16 else ("fit",)):
            for arm in order:
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
                start=stamp()
                z,steps,y,u=run(bank,feat,arm,cut)
                raised=z["score"]>cut
                ms=(stamp()-start)*1.e-6
                peak=torch.cuda.max_memory_allocated()-base
                mask=np.isfinite(y)
                assert mask.sum()==sum(steps) and raised==alert
                err=float(np.abs(x[i][mask]-y[mask]).max())
                gap=float((x[i]-u).max()) if u is not None else 0.
                mode=arm.split(".")[1]
                check=expected[i]
                if mode!="pair" and (not arm.startswith("alarm.") or alert):
                    check=readout(x[i],mode,fit)
                    if i>=16:
                        assert check=={k:v for k,v in pos["pred"][mode].items() if k!="need"}
                assert err==0 and gap<=0 and z==check,(p,i,arm,err,gap,z,check)
                event=dict(id=uid,product=p,arm=arm,phase=phase,ms=ms,work=sum(steps),
                      rounds=steps,peak=peak,err=err,gap=gap,alert=alert,**z)
                print(json.dumps(event,allow_nan=False),file=out)
                events.append(event)
            order=order[::-1]
        if i%50==0:
            print(p,i,flush=True)
    return events,setup


@torch.inference_mode()
def main():
    asset,source,score,pixels=parents()[:4]
    pilot="pilot" in sys.argv
    cfg=read(source)
    assert read(score)["source"]==source and 784 in read(pixels)["usable"] and MARGIN==SAFETY
    curve=read(cfg["curve"])
    cuts=read(cfg["source"])["cuts"]
    freeze={r["id"]:r for r in read_jsonl(parent_file(source,"predictions.jsonl"))}
    setup=[];events=[]
    pool=Tiles(4)
    try:
        with observe(),(OUT/"timing.jsonl").open("x") as out:
            tower=Small(asset)
            tower.resize=pool
            for p in (P[:1] if pilot else P):
                es,b=trial(tower,curve,freeze,cuts,cfg["fit"],p,out,pilot)
                events+=es
                setup.append(b)
    finally:
        pool.close()
    assert pilot or (not freeze and len(events)==(506*2+96)*len(ARMS))
    report=[]
    for arm in ARMS:
        dev=[e for e in events if e["arm"]==arm and e["phase"]!="fit"]
        for part in ("all","alert","noalert"):
            r=[e for e in dev if part=="all" or e["alert"]==(part=="alert")]
            if not r:
                continue
            row=dict(arm=arm,pool=part,**stat([e["ms"] for e in r]),
                 work=np.mean([e["work"] for e in r]),rounds=np.mean([len(e["rounds"]) for e in r]),
                 max_work=max(e["work"] for e in r),fallback=sum(e["work"]==SIZE for e in r),
                 peak_mib=max(e["peak"] for e in r)/2**20)
            report.append(row)
            if part=="all":
                print(arm,*(round(row[k],3) for k in ("mean_ms","p95_ms","work","rounds","fallback")))
    table("times.csv",report)
    table("setup.csv",setup)
    save("summary.json",dict(source=source,score=score,pilot=pilot,arms=ARMS,checks=len(events),
          work="Exact rows, excludes 512 dot products per row for t4 unless dense.",
          max_bound_violation=max(e["gap"] for e in events),margin=MARGIN,
          max_verified_error=max(e["err"] for e in events),
          note="Normalized retrieval from resident FP16 patch features to host, including online control and joint location."))
if __name__=="__main__":
    main()
