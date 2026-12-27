"""DINO29e1. Fix eight witnesses. Separate estimator and threshold donors."""
import csv
import numpy as np
from common import OUT, expired, parent_file, save
from contrast.score import P
from evidence.verify import groups
from peakspace.peaks import select
from reservoir.distances import extension
from scorecard import parents,read,table,dump_metrics,metric

VIEWS={280:"280b12",392:"392b12",588:"588b12f",784:"784b12f"}
POOL=dict(T=np.arange(16),R=np.arange(16,72),U=np.arange(72))
RANK=dict(T=1,R=3,U=4)
NUM=("tp","micro","fp","neg","pos","tiny","calls","calls_neg","ties",
     "lost_micro","gain_micro","added_fp","avoided_fp","probe_above","probe_n","probe_ties")


def fixed(z):
    first,last=z[...,0],z[...,-1]
    avg=.5*(first+last)
    return {**{name:z[...,k] for k,name in enumerate(VIEWS.values())},
            "mean":avg,"bound":np.clip(avg,first-1.5,first+1.5)}


def extract(p,jobs,manifest,prior):
    rows,h,_,ref=groups(p)
    more=extension(manifest,p)
    metadata=read(prior,p+".json")
    ids=[r["id"] for r in rows+h]
    refs=[r["id"] for r in ref+more]
    universe=ref+more+rows+h
    assert all(len({r[key] for r in universe})==len(universe)
               for key in ("id","group","file_sha256","rgb_sha256"))
    assert all(r["role"]=="dev" for r in rows[16:]) and all(r["role"]=="trainfit" for r in rows[:16])
    assert ids==metadata["ids"] and refs[:8]==metadata["refs"]
    scores=[]
    with np.load(parent_file(prior,p+".npz")) as old:
        for side,name in VIEWS.items():
            expired()
            job=jobs[side]
            info=read(job,p+".json")
            assert info["refs"]==refs and info["ids"]==ids and info["pool"]==manifest
            cube=np.load(parent_file(job,p+".npy"),mmap_mode="r",allow_pickle=False)
            assert list(cube.shape)==info["shape"]==[64+len(ids),64,(side//14)**2]
            # Other keys (columns 8:64) and matched visibility queries are not scored.
            pages=np.concatenate([cube[64:80,:8],cube[8:64,:8],cube[80:64+len(rows),:8]])
            d=np.min(pages,axis=1)
            peak=select(d,side//14,"far32" if name.endswith("f") else "g2")
            ix=np.r_[0:16,72:len(d)]
            np.testing.assert_array_equal(peak.score[ix],old[name+".raw"][:len(rows)])
            np.testing.assert_array_equal(peak.positions[ix],old[name+".pos"][:len(rows)])
            scores.append(peak.score)
    raw=np.column_stack(scores)
    dev=rows[16:]
    y=np.array([r["label"] for r in dev],bool)
    tiny=np.array([r["tiny"] for r in dev],bool)
    assert raw.shape==(72+len(dev),4) and (y|~tiny).all()
    np.savez_compressed(OUT/(p+".npz"),raw=raw,positive=y,tiny=tiny,
                        ids=[r["id"] for r in rows[:16]+more+dev])
    return raw,dev,y,tiny


def tails(p,raw,y):
    out=[]
    labels={**POOL,"D":np.where(~y)[0]+72}
    for arm,s in fixed((raw-raw[:16].mean(0))/raw[:16].std(0)).items():
        for origin,idx in labels.items():
            a=s[idx]
            mu=a.mean(); sd=a.std()
            row=dict(product=p,arm=arm,origin=origin,n=len(a),mean=mu,sd=sd,minimum=a.min(),
                     q50=np.median(a),max=a.max(),second=np.sort(a)[-2],
                     above_T=(a>s[:16].max()).sum(),above_R=(a>s[16:72].max()).sum(),
                     above_U=(a>s[:72].max()).sum(),ties_T=(a==s[:16].max()).sum(),
                     ties_R=(a==s[16:72].max()).sum())
            if arm in VIEWS.values():
                v=raw[idx,list(VIEWS.values()).index(arm)]
                row.update(raw_mean=v.mean(),raw_sd=v.std(),raw_max=v.max())
            out.append(row)
    return out


def cross(p,raw,dev,y,tiny,prior):
    stats=[]
    target=[r for r in prior if r["product"]==p]
    assert [r["id"] for r in target]==[r["id"] for r in dev]
    base={}
    for norm,i in POOL.items():
        z=(raw-raw[i].mean(0))/raw[i].std(0)
        for arm,s in fixed(z).items():
            for thresh,j in POOL.items():
                for rank in range(1,RANK[thresh]+1):
                    t=np.sort(s[j])[-rank]
                    score=s[72:]
                    a=score>t
                    first=z[72:,0]
                    called=((first-1.5<=t)&(t<first+1.5)) if arm=="bound" else np.full(len(a),arm=="mean")
                    if arm=="bound":
                        np.testing.assert_array_equal(a,np.where(called,a,first>t))
                    key=thresh,rank,arm
                    if norm=="T":
                        base[key]=a
                    if arm in VIEWS.values():
                        np.testing.assert_array_equal(a,base[key])
                    baseline=base["T",1,arm]
                    if norm==thresh=="T" and arm=="bound":
                        np.testing.assert_array_equal(a,[int(r["alert"]) for r in target])
                        np.testing.assert_array_equal(called,[int(r["called"]) for r in target])
                    probe=POOL["R"] if norm==thresh=="T" else POOL["T"] if norm==thresh=="R" else np.array([],int)
                    stats.append(dict(product=p,arm=arm,norm=norm,thresh=thresh,rank=rank,cut=t,
                        tp=(a&y).sum(),fp=(a&~y).sum(),micro=(a&tiny).sum(),neg=(~y).sum(),
                        pos=y.sum(),tiny=tiny.sum(),calls=called.sum(),calls_neg=(called&~y).sum(),
                        ties=(score==t).sum(),threshold_ties=(s[j]==t).sum(),
                        gain_micro=(a&~baseline&tiny).sum(),lost_micro=(~a&baseline&tiny).sum(),
                        added_fp=(a&~baseline&~y).sum(),avoided_fp=(~a&baseline&~y).sum(),
                        probe_n=len(probe),probe_above=(s[probe]>t).sum(),probe_ties=(s[probe]==t).sum()))
    return stats


def aggregate(rows):
    keys=("arm","norm","thresh","rank")
    groups={}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    for token,part in groups.items():
        assert [r["product"] for r in part]==list(P)
        o=dict(zip(keys,token,strict=True))
        o.update({k:sum(int(r[k]) for r in part) for k in NUM})
        assert (o["pos"],o["tiny"],o["neg"])==(275,213,231)
        o.update(max_fpr=max(r["fp"]/r["neg"] for r in part),worst=min(r["micro"]/r["tiny"] for r in part))
        for m,n in (("fp","neg"),("micro","tiny")):
            loo=[(o[m]-r[m])/(o[n]-r[n]) for r in part]
            o[m+"_loo_min"]=min(loo)
            o[m+"_loo_max"]=max(loo)
        yield o


def main():
    manifest,prior,audit,*jobs=parents()[:7]
    cubes={read(j)["side"]:j for j in jobs}
    assert set(cubes)==set(VIEWS) and read(audit)["source"]==prior
    with parent_file(audit,"all.csv").open() as f:
        control=[r for r in csv.DictReader(f) if r["arm"]=="shape50.need"]
    stats=[]; tail=[]
    for p in P:
        raw,dev,y,tiny=extract(p,cubes,manifest,prior)
        tail+=tails(p,raw,y)
        stats+=cross(p,raw,dev,y,tiny,control)
    macro=list(aggregate(stats))
    table("tail.csv",tail)
    table("cross.csv",stats)
    table("pooled.csv",macro)
    table("bound.csv",[r for r in stats if r["arm"]=="bound"])
    dump_metrics([metric("DINO29e1","six-dev",r["norm"]+r["thresh"]+str(r["rank"]),
        "bound_fp",r["fp"],"count","pooled.csv") for r in macro if r["arm"]=="bound"])
    save("summary.json",dict(pool=manifest,cubes=cubes,prior=prior,audit=audit,views=VIEWS,n=506,rows=len(macro),
        order="Raw arrays include trainfit 0:16, R 16:72, then dev. Only bank columns 0:8.",
        ties="Strict score > cutoff. kth largest counts repetitions. Bound calls x-1.5 <= cutoff < x+1.5.",
        exact="All T and dev fixed raw scores and peaks exact; bound decisions and calls exact.",
        interpretation="Dev only. R for estimating and/or thresholding, never in witness bank."))


if __name__=="__main__":
    main()
