"""Replay measured per-stage scores through Online. This verifies no timing claim."""
from types import SimpleNamespace
import torch
from common import save
from contrast.score import P
from scorecard import parents,read
from accelerated.bench_fusion import check_original
from accelerated.fusion import Online,ROUTES,LABEL,FUSED,schedule
from accelerated.verify import dev


def main():
    root,m06=parents()[:2]
    rows=[]
    for p in P:
        cfg=read(root,p+".json")
        truth=check_original(p,cfg,read(m06,p+".json"))
        z=cfg["z"]
        runtime=SimpleNamespace(cut={k:max(v[:16]) for k,v in z.items()},norm={k:(0.,1.) for k in z})
        runner=Online(runtime,None)
        checks=0
        for row in dev(p):
            idx=cfg["ids"].index(row["id"])
            for arm,mode in schedule():
                called=[]
                def synthetic(image,key,striped,previous=None,x=None):
                    assert previous==x
                    assert striped==(mode=="parallel")
                    called.append(key)
                    return SimpleNamespace(top=torch.tensor(z[key][idx],dtype=torch.double),hidden=key)
                runner.submit=synthetic
                score,extra=runner.run(None,arm,mode)
                expected,request,cut=truth[arm,row["id"]]
                assert score==expected
                assert extra==(request or arm in FUSED)
                want=list(FUSED[arm]) if arm in FUSED else list(ROUTES[arm]) if request else [arm.split("+")[0]]
                assert called==want
                checks+=1
        rows.append(dict(product=p,requests=checks))
    save("summary.json",dict(labels=LABEL,length=len(schedule()),rows=rows,total=sum(r["requests"] for r in rows)))


if __name__=="__main__":
    main()
