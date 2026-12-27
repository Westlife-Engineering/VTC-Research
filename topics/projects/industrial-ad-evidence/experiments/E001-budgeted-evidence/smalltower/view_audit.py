"""DINO12b. Replay dense lookups and check decisions, calls, and coordinates."""
from collections import defaultdict
from dataclasses import asdict
import json
import numpy as np
from accelerated.verify import exclusive
from common import expired,parent_file,read_jsonl,save
from contrast.score import P
from evidence.verify import groups,mask_cells
from scorecard import read,parents,table,metric,dump_metrics
from smalltower.paired_time import evaluate
from smalltower.views import design,views,reference,prior,shuffle,TILES
from smalltower.view_quality import BASE


def compare(rows):
    plan=design()
    tested=[k for k in plan if plan[k].mode=="need"]
    return [(a,b) for a in tested for b in plan if a!=b and
             (a==BASE or b in ("504b12","588b12","784b12f","280b12.336b12.mean.all",BASE))]


def budget(event,active):
    patches=views_count=dots=rounds=reads=0
    assert len(event["obs"])==len(active)
    for view,obs in zip(active,event["obs"],strict=True):
        patch=(view.side//14)**2
        tile=TILES[view.side]
        z,raw,where,q,r=obs
        assert len(view.taps)==len(q)==len(raw)==len(r)==len(where)
        for work,steps in zip(q,r,strict=True):
            if tile:
                assert (work,steps) in ((64,1),(320,2),(320+patch,3))
            else:
                assert (work,steps)==(patch,1)
            dots+=8*patch*(4*tile**2+work)
        patches+=patch
        reads+=len(q)
        rounds+=sum(r)
        views_count+=1
    event.update(patches=patches,pixels=patches*196,views=views_count,dots=dots,rounds=rounds,
                 reads=reads,calls=int(event["called"]))


def audit(run,quality):
    plan=design()
    info=read(run)
    q=read(quality)
    uuid,nobs=exclusive(run)
    assert info["index"]==q["index"] and info["d9"]==q["d9"] and info["d11"]==q["d11"]
    assert not info["probe"] and info["batch"]==1 and info["warm"]==10
    assert info["arms"]==json.loads(json.dumps({k:asdict(a) for k,a in plan.items()}))
    events=read_jsonl(parent_file(run,"latency.jsonl"))
    assert len(events)==info["total"]==(2*506+6*10)*len(plan)
    ref=reference({int(k):v for k,v in info["index"].items()})
    aligned=defaultdict(list)
    items=[];piece=[];usage=[];offset=0
    for p in P:
        expired()
        rows,h,g,refs=groups(p)
        gold=read(quality,p+".json")
        meta=read(run,p+".json")
        ids=[r["id"] for r in rows+h]
        assert ids==gold["ids"]
        dev=rows[16:];n=len(dev)
        assert meta["ids"]==[r["id"] for r in dev]
        assert meta["train"]==ids[:16] and meta["references"]==[r["id"] for r in refs]
        items+=dev
        refdata={v:prior(v,ref,ids) for v in views(plan)}
        for v,(raw,where) in refdata.items():
            cfg=meta["fit"][v.name]
            fit=np.asarray(cfg["raw"])
            err=float(np.max(abs(fit-raw[:16])))
            assert err<2.e-6
            z=(fit-fit.mean(0))/fit.std(0)
            assert np.array_equal(np.mean(z,axis=1),cfg["z"])
            usage.append(dict(product=p,view=v.name,fit_error=err,fit_s=cfg["setup"]["seconds"],
                       build_s=cfg["build"]["seconds"] if cfg["build"] else None,
                       full_bytes=cfg["full_bytes"],tile_bytes=cfg["tile_bytes"],resident_mib=meta["resident_mib"]))
        calls=sum(16<=k<16+n for k in gold["records"][BASE]["call"])
        forced=shuffle(p,n,calls)
        assert meta["mask"]==forced
        j=3*P.index(p)%len(plan)
        order=list(plan)[j:]+list(plan)[:j]
        seen={};times={}
        for phase in ("warm","forward","reverse"):
            ix=list(range(n)) if phase!="warm" else list(range(10))
            if phase=="reverse":
                ix.reverse()
                order.reverse()
            for name in order:
                a=plan[name]
                original=name if a.mode!="perm" else BASE
                expected=gold["records"][original]
                cut=expected["cut"]
                assert abs(meta["cut"][name]-cut)<1.e-4
                for i in ix:
                    v=events[offset]
                    offset+=1
                    assert (v["arm"],v["phase"],v["product"],v["index"],v["id"])==(name,phase,p,i,ids[i+16])
                    assert v["threshold"]==meta["cut"][name] and v["ms"]>0 and v["cpu_ms"]>=0
                    flag=expected["scores"][i+16]>cut
                    requested=i+16 in expected["call"]
                    if a.mode=="perm":
                        requested=forced[i]
                        if not requested:
                            flag=gold["records"][a.x.name]["scores"][i+16]>cut
                    assert (v["alert"],v["called"])==(flag,requested)
                    active=(a.x,a.y) if requested else (a.x,)
                    budget(v,active)
                    for obs,view in zip(v["obs"],active,strict=True):
                        z,scores,positions,q,r=obs
                        cfg=meta["fit"][view.name]
                        raw,coord=refdata[view]
                        assert np.max(abs(raw[i+16]-scores))<2.e-6 and coord[i+16].tolist()==positions
                        assert abs(z-np.mean((np.array(scores)-cfg["mu"])/cfg["sd"]))<1.e-10
                    assert seen.setdefault((name,i),v["obs"])==v["obs"]
                    if phase!="warm":
                        times[name,i,phase]=v
        tiny=g["pos"][g["tiny"][g["pos"]]]
        masks={s:mask_cells([rows[j] for j in tiny],s//14) for s in TILES}
        for name,a in plan.items():
            v=[(times[name,i,"forward"],times[name,i,"reverse"]) for i in range(n)]
            aligned[name]+=v
            hits=[]
            for t,j in enumerate(tiny):
                e=v[j-16][0]
                end=a.y if e["called"] else a.x
                hits.append(bool(masks[end.side][t,e["obs"][-1][2][-1]].sum()))
            if a.mode!="perm":
                assert hits==gold["records"][name]["pos_hits"]
            b=np.array([x[0]["alert"] for x in v])
            piece.append(dict(product=p,arm=name,checks=2*n+10,mean_ms=np.mean([e["ms"] for z in v for e in z]),
                  max_err=max(e[0]["error"] for e in v),hit=sum(hits),alert_hit=(b[tiny-16]&hits).sum(),
                  fp=b[g["neg"]-16].sum(),micro=b[tiny-16].sum(),tp=b[g["pos"]-16].sum(),
                  calls=sum(item[0]["calls"] for item in v)))
    assert offset==len(events)
    return items,aligned,piece,usage,uuid,nobs,offset


def main():
    run,quality=parents()[:2]
    rows,v,parts,setup,uuid,nobs,offset=audit(run,quality)
    agg,pairs=evaluate(rows,v,compare)
    for d in agg:
        subset=[r for r in parts if r["arm"]==d["arm"]]
        for k in ("micro","fp","tp","calls"):
            assert sum(r[k] for r in subset)==d[k]
        for k in ("hit","alert_hit"):
            d[k]=sum(r[k] for r in subset)
    for k,records in (("macro",agg),("paired",pairs),("product",parts),("setup",setup)):
        table(k+".csv",records)
    dump_metrics([metric("DINO12b","six-dev",r["arm"],"mean_ms",r["mean_ms"],"ms","macro.csv") for r in agg])
    save("summary.json",dict(source=run,quality=quality,n=506,checks=offset,uuid=uuid,samples=nobs,
        policy="Paired arm minus base. Resample 4096 per product and class strata, two passes together.",
        position="Last requested tap and view; two distinct 14-pixel patches. Actual stop at fitted threshold.",
        cost="All banks, graphs and weights resident. Repeated passes only count toward time.",
        setup="Shared programs and supports are counted once in build_s. Bytes repeated for shared views."))


if __name__=="__main__":
    main()
