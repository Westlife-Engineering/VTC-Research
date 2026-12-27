"""DINO37e1. Compare sparse and dense FP32 distances on the same RGB and bank."""
import numpy as np
import torch
import torch.nn.functional as F
from common import expired,parent_file,save
from contrast.score import P
from evidence.verify import groups
from fastpixels import device_rgb,prepare
from reexpand.stage import programs,build,plan
from roles.data import load_rgb
from scorecard import parents,read,table,dump_metrics,metric
from smalltower.service import upload
from smalltower.encoder import Small
from subpatch.online import grid,local


@torch.inference_mode()
def main():
    job=parents()[0]
    cfg=read(job)
    choices=plan()["fixed"]
    assert list(sorted(cfg["routes"]))==sorted(s.name for s in choices)
    prepare(sorted({r.side for r in choices}))
    tower=Small(cfg["asset"])
    stages,taps=programs(tower,choices)
    obs=[]
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        assert read(job,p+".json")["ids"]==[r["id"] for r in rows+h]
        banks=build(stages,taps,[device_rgb(load_rgb(r)) for r in refs])
        lookups={s.side:grid(s.side) for s in choices}
        with np.load(parent_file(job,p+".npz")) as f:
            data={r:[f[r.name+"."+k] for k in ("score","ix","near")] for r in choices}
        for j,row in enumerate(rows):
            expired()
            rgb=device_rgb(load_rgb(row))
            for r,stage in stages.items():
                bank=banks[r][0]
                s,ids,near=data[r]
                z=upload(stage,rgb)[0]
                q=F.normalize(z.float().view(-1,384),dim=1)
                d=bank.whole(q)
                score,_,ix=bank.choose(d,"far32")
                value,pair,work,rounds=bank.complete(z,"far32")
                assert float(score)==s[j] and np.array_equal(ix.cpu().numpy(),ids[j])
                loc=local(bank,q,ix,lookups[r.side])[0].cpu().numpy()
                record=dict(arm=r.name,product=p,index=j,subset="fit" if j<16 else "dev",
                            dense=s[j],sparse=float(value),peak_error=abs(float(value)-s[j]),
                            center_diff=int(not torch.equal(pair,ix)),neighbor_error=float(abs(loc-near[j]).max()),
                            near_diff=(loc!=near[j]).sum(),work=work,rounds=rounds)
                assert max(record["neighbor_error"],record["peak_error"])<3.e-6
                obs.append(record)
        print(p,len(obs),flush=True)
    table("by.csv",obs)
    totals=[]
    for r in choices:
        v=[q for q in obs if q["arm"]==r.name]
        n=len(v)
        alarms=0
        for p in P:
            records=[q for q in v if q["product"]==p]
            thresholds={k:max(q[k] for q in records[:16]) for k in ("dense","sparse")}
            alarms+=sum((q["dense"]>thresholds["dense"])!=(q["sparse"]>thresholds["sparse"]) for q in records[16:])
        totals.append(dict(arm=r.name,n=n,score_diff=sum(q["peak_error"]>0 for q in v),
            score_max=max(q["peak_error"] for q in v),location_diff=sum(q["center_diff"] for q in v),
            neighbor_diff=sum(q["near_diff"] for q in v),neighbor_max=max(q["neighbor_error"] for q in v),
            first_error=v[16]["peak_error"],independent_flag_diff=alarms))
    table("macro.csv",totals)
    dump_metrics([metric("DINO37e1","trainfit-dev",r["arm"],"score_error",r["score_max"],"absolute","macro.csv") for r in totals])
    save("summary.json",dict(job=job,arms=len(totals),n=len(obs),tolerance=3.e-6,
         note="Same input and bank. Lookup shape alone changes. Compare each fitted max against its own output."))


if __name__=="__main__":
    main()
