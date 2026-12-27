"""C15b. Reveal dev masks only after the dense and idealized positions agree."""
import numpy as np
from common import OUT,expired,parent_file,read_jsonl,product_rows,save
from scorecard import read,parents,table
from evidence.verify import mask_pixels
from semanticpair.cert import BASE,SIDE,SIZE
from semanticpair.score_box import P,touch


def main():
    source,control=parents()[:2]
    cfg=read(source)
    assert cfg["modes"]==list(BASE) and read(control)["source"]==cfg["source"]
    old=np.load(parent_file(control,"items.npz"),allow_pickle=False)
    pos=old["cov"][:,list(old["models"]).index("D784"),list(old["sides"]).index(SIDE),list(old["arms"]).index("AD")]
    prior=dict(zip(old["ids"],pos,strict=True))
    frozen={z["id"]:z for z in read_jsonl(parent_file(source,"predictions.jsonl"))}
    data=[]
    for p in P:
        expired()
        for r in product_rows(p,"manifest" if p in P[:2] else "extension",("dev",))["dev"]:
            uid=r["id"]
            rec=frozen.pop(uid)
            assert rec["product"]==p
            rect=np.array([rec["pred"][k]["rect"] for k in BASE])
            assert np.all(np.prod(rect[:,2:]-rect[:,:2],1)==SIDE**2)
            c=None
            if r["label"]:
                xy=mask_pixels(r["mask_path"],r["mask_sha256"])
                c=touch(xy,rect)/len(xy[0])
                assert c[0]==prior.pop(uid)
            data.append(dict(uid=uid,product=p,cover=c,alert=rec["alert"],tiny=r["tiny"],
                    change=(rect!=rect[:1]).any(1),need=[rec["pred"][k]["need"] for k in BASE]))
    assert len(data)==506 and not frozen and not prior
    positive=[t for t in data if t["cover"] is not None]
    rng=np.random.default_rng(1515)
    report=[];work=[]
    for p in ("all",*P):
        for pool in ("all","tiny","other"):
            r=[t for t in positive if (p=="all" or t["product"]==p) and (pool=="all" or bool(t["tiny"])==(pool=="tiny"))]
            if not r:
                continue
            c=np.stack([t["cover"] for t in r])
            alarms=np.array([t["alert"] for t in r],bool)
            strata=np.array([t["product"]+str(t["tiny"]) for t in r])
            boot=np.column_stack([rng.choice(np.flatnonzero(strata==s),size=(4096,(strata==s).sum()))
                                  for s in np.unique(strata)])
            for j,k in enumerate(BASE):
                v=c[:,j];z=v-c[:,0]
                h=(v>.5).astype(int)-(c[:,0]>.5)
                lo,hi=np.quantile(z[boot].mean(1),[.025,.975])
                report.append(dict(product=p,pool=pool,mode=k,n=len(r),cover=v.mean(),half=int((v>.5).sum()),hit=int((v>0).sum()),
                     alerts=alarms.sum(),alert_cover=(alarms*v).mean(),alert_half=int((alarms&(v>.5)).sum()),
                     delta=z.mean(),lo=lo,hi=hi,gain=(h>0).sum(),loss=(h<0).sum()))
        for pool in ("all","alert","noalert"):
            r=[t for t in data if (p=="all" or t["product"]==p) and (pool=="all" or bool(t["alert"])==(pool=="alert"))]
            if not r:
                continue
            for j,k in enumerate(BASE):
                v=np.array([t["need"][j] for t in r])
                work.append(dict(product=p,pool=pool,mode=k,n=len(v),change=sum(t["change"][j] for t in r),
                         ideal=v.mean(),fraction=v.mean()/SIZE,p95=np.percentile(v,95),maximum=v.max()))
    table("coverage.csv",report)
    table("ideal.csv",work)
    np.savez_compressed(OUT/"items.npz",modes=BASE,ids=[v["uid"] for v in positive],cover=[v["cover"] for v in positive])
    for k in BASE:
        print(*(next(r for r in report if r["product"]=="all" and r["pool"]=="tiny" and r["mode"]==k)[a] for a in ("mode","cover","half","alert_half")),
              *(next(r for r in work if r["product"]=="all" and r["pool"]==g and r["mode"]==k)["fraction"] for g in ("all","alert")))
    save("summary.json",dict(source=source,control=control,n=len(data),pos=len(positive),bootstrap=4096))

if __name__=="__main__":
    main()
