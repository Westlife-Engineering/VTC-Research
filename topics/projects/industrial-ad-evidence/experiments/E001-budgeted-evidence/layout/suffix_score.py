"""C09. Resolve the four-way factorial of post-image query interventions.

The response is (intact minus replacement) at the four suspect keys less
the same contrast at the placebo *weights*. The actual replacement is the
same set of four suspect keys for either assignment.
"""
import csv
from itertools import permutations
import numpy as np
from common import expired,save,read_jsonl,paired,parent_file
from contrast.lm_score import analyze
from contrast.score import P
from evidence.verify import groups,mask_cells
from scorecard import dump_metrics,metric,parents,read,table

NAMES=("vision_end","instruction","template","last_input")


def terms(signal):
    assert signal.shape[1]==16 and np.all(signal[:,0]==0)
    result={"full":signal[:,15]}
    increments=[]
    for i,name in enumerate(NAMES):
        key=1<<i
        result["alone_"+name]=signal[:,key]
        result["omit_"+name]=signal[:,15]-signal[:,15-key]
        before=[]
        for perm in permutations(range(4)):
            mask=sum(1<<j for j in perm[:perm.index(i)])
            before.append(signal[:,mask+key]-signal[:,mask])
        inc=np.mean(before,0)
        result["average_"+name]=inc
        increments.append(inc)
    assert np.allclose(np.sum(increments,0),signal[:,15],atol=1e-11,rtol=0)
    # Invert the subset sums. Interactions count once for the total and share
    # their weight equally among members in the mean marginal decomposition.
    mobius=signal.copy()
    for i in range(4):
        for s in range(16):
            if s&(1<<i):
                mobius[:,s]-=mobius[:,s^(1<<i)]
    assert np.allclose(mobius.sum(1),signal[:,15])
    for i,inc in enumerate(increments):
        assert np.allclose(inc,sum(mobius[:,s]/s.bit_count() for s in range(1,16) if s&(1<<i)))
    for count in (2,3,4):
        result[f"order_{count}"]=mobius[:,[k for k in range(16) if k.bit_count()==count]].sum(1)
    result["nonadditive"]=signal[:,15]-sum(signal[:,1<<i] for i in range(4))
    result["instruction_minus_last"]=increments[1]-increments[3]
    result["prefix_minus_last"]=signal[:,7]-signal[:,8]
    return result


def group(z,g,mask,n):
    pos=g["pos"];neg=g["neg"]
    matched=z[g["ix"]]-z[n:]
    return dict(vh=matched,normal=z[neg],positive=z[pos],hit=z[pos][mask],
                miss=z[pos][~mask],near=matched[g["close"]],visible=z[g["ix"]],hidden=z[n:])


def pooled(head,arm,items):
    d=dict(head=head,arm=arm)
    rng=np.random.default_rng(913)
    for kind in items[0]:
        blocks=[r[kind] for r in items]
        assert all(x.ndim==1 and len(x) for x in blocks)
        size=sum(map(len,blocks))
        boot=sum(rng.choice(x,(4096,len(x))).sum(1) for x in blocks)/size
        lo,hi=np.quantile(boot,[.025,.975])
        d.update({kind:np.concatenate(blocks).mean(),kind+"_n":size,kind+"_lo":lo,kind+"_hi":hi})
        if kind=="vh":
            remove=[np.concatenate([x for j,x in enumerate(blocks) if j!=i]).mean() for i in range(6)]
            d.update(leave_min=min(remove),leave_max=max(remove),positive_products=sum(int(x.mean()>0) for x in blocks))
    return d


def main():
    source=parents()[:6]
    lock=parents()[6]
    prev=read(lock)["source"]
    ref={r["head"]:r for r in csv.DictReader(parent_file(lock,"responses.csv").open())
         if r["left"]=="delta.placebo.keepSuffix" and r["right"]=="delta.roi.keepSuffix"}
    raw={};detail=[];quality=[];base={};peak=0.
    for run in source:
        expired()
        cfg=read(run,"design.json")
        p=cfg["product"]
        assert cfg["labels"]==list(NAMES) and cfg["source"] in prev
        rows,h,g,refs=groups(p)
        assert refs[0]["id"]==cfg["template"] and p not in raw
        raw[p]={}
        a,b,c=[read_jsonl(parent_file(k,"predictions.jsonl")) for k in (cfg["c07"],cfg["source"],run)]
        for vals in (a,b,c):
            paired(vals,rows+h)
        for i,r in enumerate(c):
            for k,t in r["score"].items():
                assert len(t)==16 and t[-1]==b[i]["score"][k+".keepSuffix"]
                assert t[0]==(a[i]["score"]["zero.all"] if k.startswith("intact") else b[i]["score"]["replace.zero"])
            peak=max(peak,max(r["error"].values()))
        pos=g["pos"];n=len(rows)
        cells=mask_cells([rows[i] for i in pos],14)
        hit=np.take_along_axis(cells,np.array([a[i]["hot"] for i in pos]),axis=1).sum(1)>0
        for head in ("native","head32"):
            z={k:np.array([[t[head] for t in r["score"][k]] for r in c]) for k in c[0]["score"]}
            for key in ("roi","placebo"):
                z["delta."+key]=z["intact."+key]-z["replace."+key]
            for v in ("delta","intact","replace"):
                sig=z[v+".roi"]-z[v+".placebo"]
                for arm,x in terms(sig).items():
                    name=v+"."+arm
                    parts=group(x,g,hit,n)
                    raw[p][head,name]=parts
                    detail.append(dict(product=p,head=head,arm=name,**{k:q.mean() for k,q in parts.items()}))
            for k in ("intact.roi","intact.placebo","delta.roi","delta.placebo"):
                for subset in range(16):
                    q=analyze(z[k][:,subset],g,n)
                    quality.append(dict(product=p,head=head,value=k,subset=subset,**q))
        base[p]=dict(prompt=cfg["prompt"],parts=cfg["ids"],decoded=cfg["decoded"])
    assert set(raw)==set(P) and all(v==base[P[0]] for v in base.values())
    metrics=[];report=[]
    for head,arm in raw[P[0]]:
        result=pooled(head,arm,[raw[p][head,arm] for p in P])
        report.append(result)
        if arm=="delta.full":
            for k,k0 in [("vh","pair"),("normal","normal"),("hit","hit"),("miss","miss")]:
                for ending in ("","_lo","_hi","_n"):
                    assert abs(result[k+ending]-float(ref[head][k0+ending]))<1e-10
        if head=="native" and arm.startswith("delta."):
            print(arm,*(round(result[k],4) for k in "vh vh_lo vh_hi hit miss normal".split()))
            metrics.append(metric("C09","six-visibility",arm,"vh_logit",result["vh"],"logit","effects.csv"))
    macro=[]
    for head,k,s in dict.fromkeys((r["head"],r["value"],r["subset"]) for r in quality):
        q=[r for r in quality if (r["head"],r["value"],r["subset"])==(head,k,s)]
        assert len(q)==6
        d=dict(head=head,value=k,subset=s,enabled="+".join(t for j,t in enumerate(NAMES) if s&(1<<j)) or "none")
        for name in ("win","tie","near_win","near_tie","micro","tp","fp"):
            d[name]=sum(r[name] for r in q)
        for name in ("tiny_roc05","all_roc05","auc_all","visible_minus_hidden"):
            d[name]=np.mean([r[name] for r in q])
        macro.append(d)
    table("effects.csv",report)
    table("product.csv",detail)
    table("quality.csv",quality)
    table("macro.csv",macro)
    dump_metrics(metrics)
    save("summary.json",dict(source=source,c08=lock,peak_log_error=peak,n=506,auxiliary=172,
        groups=NAMES,layout=base[P[0]],c08_regression=True,
        interpretation="alone = one group. omit = full minus leave-one-group-out. average = mean marginal over 24 orders.",
        uncertainty="4096 within-product bootstrap. Illustrative on reused development data. No adjustment.",
        scope="Current Q/K preserving share. All decoder layers. The query token immediately before the answer is newline."))


if __name__=="__main__":
    main()
