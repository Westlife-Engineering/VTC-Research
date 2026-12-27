"""DINO20c. Independent CPU replay of dense maps and paired RGB call logs."""
from collections import defaultdict
import numpy as np
from common import expired,parent_file,read_jsonl,save
from contrast.score import P
from evidence.verify import groups,mask_pixels,mask_cells,localization
from scorecard import read,parents,table,roc_weights,metric,dump_metrics
from accelerated.verify import exclusive
from accelerated.tail import bootstrap
from scale.score import alerts
from smalltower.score import load
from timing import stat
from thincontext.phase import design


def physical(positions,pixels,g):
    # Fixed 32 x 32 square around each returned cell center in 1024 x 1024 RGB.
    # All sides here have grid spacing >=32, hence no overlap after rounding.
    top=np.floor((positions//g+.5)*1024/g+.5).astype(int)-16
    left=np.floor((positions%g+.5)*1024/g+.5).astype(int)-16
    assert top.min()>=0 and top.max()<=992 and left.min()>=0 and left.max()<=992
    ok=[]
    for y0,x0,(ys,xs) in zip(top,left,pixels,strict=True):
        ok.append(any((((ys>=y)&(ys<y+32))&((xs>=x)&(xs<x+32))).any() for y,x in zip(y0,x0,strict=True)))
    return np.asarray(ok)


def verify(p,run,cfg,arms):
    rows,h,g,refs=groups(p)
    meta=read(run,p+".json")
    assert meta["ids"]==[r["id"] for r in rows] and meta["refs"]==[r["id"] for r in refs]
    saved=read(cfg["curve"],p+".json")
    assert saved["ids"]==meta["ids"]+[r["id"] for r in h]
    pos,neg=g["pos"],g["neg"]
    take=g["tiny"][pos]
    tiny=pos[take]
    originals=[rows[j] for j in pos]
    pixels=[mask_pixels(r["mask_path"],r["mask_sha256"]) for r in originals]
    by_grid={}
    target={};parts=[];measure={}
    with np.load(parent_file(run,p+".npz"),allow_pickle=False) as cached:
        assert set(cached.files)==set(arms)
        for k in arms:
            side,mode=cfg["plans"][k]
            d=side//28
            y=cached[k]
            assert np.isfinite(y).all() and y.shape==(len(rows),d*d)
            ix=np.argsort(-y,axis=1,kind="stable")[:,:2]
            s=np.take_along_axis(y,ix,axis=1).astype(float).mean(1)
            drift=0.
            if mode=="native":
                src=read(cfg["curve"])["index"][p][str(side)]
                z=load(src,"half",side)[:len(rows),-1,2].max(-1)
                drift=float(abs(y-z).max())
                assert drift<2e-6
                assert np.array_equal(ix,np.argsort(-z,axis=1,kind="stable")[:,:2])
                assert abs(s-np.asarray(saved["scores"][f"{side}.half.b12.global.cell2"][:len(rows)])).max()<2e-6
            b=meta["meta"][k]
            fit=b["fit"]
            assert len(fit)==16 and b["cut"]==max(e["score"] for e in fit)
            assert max(abs(e["score"]-s[j]) for j,e in enumerate(fit))<2e-6
            assert all(ix[j].tolist()==e["ix"] for j,e in enumerate(fit))
            alert=s>max(s[:16])
            target[k]=s,ix,alert,b["cut"]
            if d not in by_grid:
                by_grid[d]=mask_cells(originals,d)
            hit=localization(y[pos],by_grid[d])
            match=physical(ix[pos],pixels,d)
            if d==32:
                assert np.array_equal(hit["hit"],match)
            m14=alerts(s[tiny,None]>s[neg],14)
            roc=roc_weights(s,neg)[tiny]
            measure[k]=dict(alert=alert[16:],micro=alert[tiny],fp=alert[neg],hit=match[take],
                            both=(alert[tiny]&match[take]),m14=m14,roc05=roc)
            parts.append(dict(product=p,arm=k,side=side,n=len(rows)-16,n_pos=len(pos),n_neg=len(neg),n_tiny=len(tiny),
                fit_cut=b["cut"],score_cut=max(s[:16]),native_map_error=drift,m14=m14.mean(),roc05=roc.mean(),
                micro=alert[tiny].sum(),tp=alert[pos].sum(),fp=alert[neg].sum(),
                hit=hit["hit"][take].sum(),hit32=match[take].sum(),matched32=(match[take]&alert[tiny]).sum(),
                null_hit=hit["other"][take].sum(),build_ms=b["build"]["seconds"]*1000,
                fit_ms=b["fit_stats"]["seconds"]*1000,bank_bytes=b["bank_bytes"]))
    return rows[16:],target,measure,parts


def timing(events,offset,dev,expected,p,arms):
    n=len(dev)
    j=3*P.index(p)%len(arms)
    order=arms[j:]+arms[:j]
    rows={k:[[] for r in dev] for k in arms}
    for phase in ("warm","forward","reverse"):
        pos=list(range(n))
        if phase=="warm":
            pos=pos[:10]
        if phase=="reverse":
            pos.reverse()
            order.reverse()
        for k in order:
            s,ix,flags,cut=expected[k]
            for i in pos:
                j=i+16
                e=events[offset];offset+=1
                assert (phase,k,p,dev[i]["id"],j)==(e["phase"],e["arm"],e["product"],e["id"],e["index"])
                assert abs(e["score"]-s[j])==e["error"]<2e-6 and e["ix"]==ix[j].tolist()
                assert e["alert"]==flags[j]==(e["score"]>cut)
                assert e["ms"]>0 and e["cpu_ms"]>=0 and e["extra_mib"]>=0
                side=int(k[1:]) if k.startswith("D") else 896
                seq=[64,256,(side//14)**2][:e["rounds"]]
                assert 1<=e["rounds"]<=3 and e["last"]==seq[-1] and e["work"]==sum(seq)
                if phase!="warm":
                    rows[k][i].append(e)
    for k,values in rows.items():
        for a,b in values:
            assert all(a[z]==b[z] for z in ("ix","score","work","alert"))
    return rows,offset


def main():
    run=parents()[0]
    cfg=read(run)
    uuid,nobs=exclusive(run)
    assert cfg["margin"]==.0002 and cfg["limits"]==[64,256] and cfg["warm"]==10 and cfg["batch"]==1
    arms=cfg["schedule"]
    assert sorted(arms)==sorted(cfg["plans"])
    events=read_jsonl(parent_file(run,"timing.jsonl"))
    assert len(events)==cfg["requests"]==1072*len(arms)
    offset=0
    data=defaultdict(list)
    values=defaultdict(list)
    parts=[];allrows=[]
    for p in P:
        expired()
        dev,target,measure,local=verify(p,run,cfg,arms)
        times,offset=timing(events,offset,dev,target,p,arms)
        allrows+=dev
        for row in local:
            k=row["arm"]
            batch=[e for pair in times[k] for e in pair]
            row.update(mean_ms=np.mean([e["ms"] for e in batch]),work=np.mean([e["work"] for e in batch]))
            parts.append(row)
            data[k]+=times[k]
            values[k].append(measure[k])
    assert offset==len(events) and len(allrows)==506
    ms={};summary=[]
    for k in arms:
        arr=[e for pair in data[k] for e in pair]
        m=[v for v in parts if v["arm"]==k]
        assert len(arr)==1012 and len(m)==6
        t=np.array([e["ms"] for e in arr]).reshape(-1,2)
        ms[k]=t
        entry=dict(arm=k,side=cfg["plans"][k][0],**stat(t.ravel()),
           forward=t[:,0].mean(),reverse=t[:,1].mean(),cpu_ms=np.mean([e["cpu_ms"] for e in arr]),
           peak_mib=max(e["peak_mib"] for e in arr),extra_mib=max(e["extra_mib"] for e in arr),
           work=np.mean([e["work"] for e in arr]),fallback=sum(a["rounds"]==3 for a,b in data[k]),
           score_error=max(e["error"] for e in arr),
           **{z:np.mean([v[z] for v in m]) for z in ("m14","roc05","build_ms","fit_ms","bank_bytes")},
           **{z:sum(v[z] for v in m) for z in ("micro","tp","fp","hit","hit32","matched32","null_hit")})
        print(k,*(round(entry[z],5) for z in "mean_ms p95_ms work m14 roc05 micro fp hit32 matched32".split()))
        summary.append(entry)
    w=bootstrap(allrows)/len(allrows)
    contrasts=[]
    for k in arms:
        for base in ("D672","D784","D896","fixed","cycle","half","I0","S0","I1","SB"):
            if k==base or base not in arms:
                continue
            diff=ms[k]-ms[base]
            lo,hi=np.percentile(w@diff.mean(1),[2.5,97.5])
            d=dict(arm=k,base=base,delta=diff.mean(),lo=lo,hi=hi,
                   forward=diff[:,0].mean(),reverse=diff[:,1].mean())
            for z in ("alert","micro","fp","hit","both","m14","roc05"):
                a=[v[z] for v in values[k]];b=[v[z] for v in values[base]]
                if z in ("m14","roc05"):
                    d[z+"_diff"]=np.mean([np.mean(x-y) for x,y in zip(a,b,strict=True)])
                else:
                    u,v=np.concatenate(a),np.concatenate(b)
                    d[z+"_up"]=(u&~v).sum()
                    d[z+"_down"]=(~u&v).sum()
            contrasts.append(d)
    if "I0" in arms:
        prev=read(parents()[1])["source"]
        previous=read(prev)
        assert exclusive(prev)[0]==uuid
        common=[k for k in arms if k in previous["schedule"]]
        assert set(common)=={"D672","D784","D896","cycle","half"}
        old_logs=read_jsonl(parent_file(prev,"timing.jsonl"))
        bridge=[]
        for p in P:
            assert read(prev,p+".json")["ids"]==read(run,p+".json")["ids"]
            with np.load(parent_file(prev,p+".npz"),allow_pickle=False) as a, np.load(parent_file(run,p+".npz"),allow_pickle=False) as b:
                for k in common:
                    assert np.array_equal(a[k],b[k])
                    def cohort(logs):
                        return {(e["id"],e["phase"]):e for e in logs
                                if e["product"]==p and e["arm"]==k and e["phase"]!="warm"}
                    x,y=cohort(old_logs),cohort(events)
                    assert set(x)==set(y)
                    assert all(all(x[i][z]==y[i][z] for z in ("alert","score","ix","work")) for i in x)
                    u,v=([h[i]["ms"] for i in x] for h in (x,y))
                    bridge.append(dict(product=p,arm=k,n=len(x),old=np.mean(u),new=np.mean(v),diff=np.mean(v)-np.mean(u)))
        if len(parents())>=3:
            alt=parents()[2]
            assert read(alt)["side"]==896
            for p in P:
                assert read(alt,p+".json")["ids"]==read(run,p+".json")["ids"]
                with np.load(parent_file(alt,p+".npz"),allow_pickle=False) as a, np.load(parent_file(run,p+".npz"),allow_pickle=False) as b:
                    for k in ("S0","X0"):
                        assert np.array_equal(a[k],b[k])
        table("bridge.csv",bridge)
    if "fixed" in arms and "shift" in arms:
        design(values,P)
    table("all.csv",summary);table("paired.csv",contrasts);table("products.csv",parts)
    dump_metrics([metric("DINO20","dev",r["arm"],"mean_rgb",r["mean_ms"],"ms","all.csv") for r in summary])
    save("summary.json",dict(source=run,uuid=uuid,nobs=nobs,n=506,fit=96,arms=arms,events=len(events),
        max_score_error=max(r["score_error"] for r in summary),max_native_map=max(r["native_map_error"] for r in parts)))


if __name__=="__main__":
    main()
