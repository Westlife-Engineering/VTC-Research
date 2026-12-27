"""C16c. Verify each hybrid pixel support, then decompose changes in coverage."""
import numpy as np
from common import OUT,parent_file,read_jsonl,save,expired
from scorecard import read,parents,table
from semanticpair.review_mix import make,SPLITS
from semanticpair.score_box import P
from evidence.verify import groups,mask_pixels


def main():
    job,prior=parents()[:2]
    cfg=read(job)
    states=cfg["states"]
    source=cfg["source"]
    assert source==read(prior)["source"] and list(SPLITS)==cfg["splits"]
    masks={r["id"]:r for p in P for r in groups(p)[0][16:]}
    records=read_jsonl(parent_file(source,"predictions.jsonl"))
    supports={v["id"]:v for v in read_jsonl(parent_file(job,"supports.jsonl"))}
    ctrl=np.load(parent_file(prior,"counts.npz"),allow_pickle=False)
    assert ctrl["ids"].tolist()==[r["id"] for r in records]
    old=ctrl["hits"]
    vals=[];facts=[]
    for i,r in enumerate(records):
        if not r["alert"]:
            continue
        expired()
        v=supports.pop(r["id"])
        rev,raw=make(r)
        assert rev==v["swapped"] and v["states"]=={s:dict(sha=f,**g) for s,(f,g,pix) in raw.items()}
        info=masks[r["id"]]
        if not (info["tiny"] and info["label"]):
            continue
        y,x=mask_pixels(info["mask_path"],info["mask_sha256"])
        a=np.stack([[raw[s][2][u] for u in SPLITS] for s in states])
        z=np.isin(a.ravel(),y*1024+x).reshape(a.shape).sum(2)
        for view,s in enumerate(("LL","HH")):
            for k,arm in (("nearest","twin"),("q4","one")):
                assert z[states.index(s),SPLITS.index(k)]==old[i,view,0,list(ctrl["arms"]).index(arm)]
        assert len(y)==ctrl["size"][i]
        vals.append(z)
        facts.append(dict(id=r["id"],product=r["product"],far=r["far"],early=r["early"],swapped=rev,
            size=len(y),**{s+"_"+j:raw[s][1][j] for s in ("LL","HH") for j in ("distance","shared","first")}))
    assert not supports and len(vals)==160
    def col(k):
        return np.array([r[k] for r in facts])
    ids=col("id");far=col("far");early=col("early")
    hits=np.stack(vals)
    np.savez_compressed(OUT/"hits.npz",ids=ids,early=early,far=far,hits=hits,states=states,splits=SPLITS,size=col("size"))
    table("geometry.csv",facts)
    half=2*hits>=col("size")[:,None,None]
    cover=hits/col("size")[:,None,None]
    low,high=half[:,0,0],half[:,1,0]
    saved=far&~low&high
    assert saved.sum()==14 and np.sum(far&low&~high)==0
    pool=dict(required=~early,near=early&~far,far=far,saved=saved)
    results=[];split=[];attrib=[];geo=[]
    for key,ix in pool.items():
        geo.append(dict(pool=key,n=ix.sum(),swapped=col("swapped")[ix].sum(),
            **{s+"_"+metric:fn(s) for s in ("LL","HH") for metric,fn in (
                ("closer36",lambda s:(col(s+"_distance")[ix]<36).sum()),
                ("median_distance",lambda s:np.median(col(s+"_distance")[ix])),
                ("overlap",lambda s:(col(s+"_shared")[ix]>0).sum()),
                ("first",lambda s:col(s+"_first")[ix].mean()))}))
        for i,state in enumerate(states):
            for j,k in enumerate(SPLITS):
                a=half[:,i,j]
                results.append(dict(pool=key,n=ix.sum(),state=state,allocation=k,half=a[ix].sum(),
                    cover=cover[ix,i,j].mean(),hit=(hits[ix,i,j]>0).sum(),
                    up=(a&~low&ix).sum(),down=(~a&low&ix).sum()))
        for mode,b,c in (("rank",2,3),("move",4,5)):
            v,u=half[:,b,0],half[:,c,0]
            first=.5*(v.astype(float)-low+high-u)
            second=.5*(u.astype(float)-low+high-v)
            assert np.all(first+second==high.astype(float)-low)
            attrib.append(dict(pool=key,match=mode,n=ix.sum(),LL=low[ix].sum(),HH=high[ix].sum(),
                        first=v[ix].sum(),second=u[ix].sum(),only_first=(v&~u&ix).sum(),
                        only_second=(~v&u&ix).sum(),both=(v&u&ix).sum(),neither=(~v&~u&ix).sum(),
                        first_avg=first[ix].sum(),second_avg=second[ix].sum()))
    baseline=np.where(early,low,high)
    for k,allocation in enumerate(SPLITS):
        for target in ("early","far","near","after","all"):
            use=dict(early=early,far=far,near=early&~far,after=np.zeros(len(far),bool),all=early)[target]
            late=target in ("after","all")
            for plan,extra in (("none",early&False),("wide",far),("all",early)):
                report=~early|extra
                q=np.where(report,int(late)*k,use*k)
                sel=np.arange(len(q)),report.astype(int),q
                a=half[sel]
                split.append(dict(allocation=allocation,target=target,plan=plan,n=213,alarms=len(a),
                                 half=a.sum(),cover=cover[sel].sum()/213,hit=(hits[sel]>0).sum(),
                                 up=(a&~baseline).sum(),down=(~a&baseline).sum()))
    for name,rows in (("hybrid",results),("shares",split),("attribution",attrib),("centers",geo)):
        table(name+".csv",rows)
    save("summary.json",dict(job=job,prior=prior,n=len(vals),states=states,checks=cfg["checks"],saved=int(saved.sum())))

if __name__=="__main__":
    main()
