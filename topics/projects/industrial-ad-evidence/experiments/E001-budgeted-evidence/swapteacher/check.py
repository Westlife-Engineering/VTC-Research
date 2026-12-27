"""D51a. Replay every intervention, tally paired effects without fitting a model."""
import csv
from collections import defaultdict
import numpy as np
from common import expired, save, parent_file
from contrast.score import P
from mapfusion.subpixel import SUB
from reviewpath.cpu import Review
from reviewpath.live import style
from roles.data import load_rgb
from scorecard import parents, read, table, metric, dump_metrics
from susceptibility.design import population
from swapteacher.run import design, edits as generated, NAMES, DRAW


def rows(run,file):
    with parent_file(run,file+".csv").open() as f:
        return list(csv.DictReader(f))


def restore(job,p,engine):
    cfg=read(job)
    ref,tr,bases=population(p)
    assert cfg["product"]==p and cfg["checks"]==32 and not cfg["probe"]
    for key,items in (("refs",ref),("stats",tr),("bases",bases)):
        assert cfg[key]==[r["id"] for r in items]
    edits=rows(job,"edits")
    prior=np.load(parent_file(job,"priority.npy"))
    assert prior.shape==(240,784) and len(edits)==240
    samples=defaultdict(dict)
    for r in rows(job,"scores"):
        index=int(r["index"])
        assert r["arm"] not in samples[index]
        samples[index][r["arm"]]=r
    assert sorted(samples)==list(range(240))
    mu,sd,cut=cfg["norm"]
    out=[]
    n=56*SUB
    for i,base in enumerate(bases):
        expired()
        rgb=load_rgb(base)
        for j in range(5):
            site=(5*i+4*j)%20
            for s,(_,entry,pixels) in enumerate(generated(rgb,i,site,cfg.get("weak",False))):
                index=i*15+3*j+s
                d=edits[index]
                seed=[5101,P.index(p),i,site,s]
                plans,meta,mass=design(prior[index],pixels,np.random.default_rng(seed),fixed=cfg.get("fixed_placebo",False))
                for k,v in (entry|meta|dict(index=index,id=base["id"],product=p)).items():
                    assert d[k]==str(v),(p,index,k,d[k],v)
                assert plans.keys()==samples[index].keys()
                values={}
                b=plans["aligned"]
                natural=float(d["clean"])
                changed=len(pixels)
                for name,m in plans.items():
                    r=samples[index][name]
                    assert list(map(int,r["incoming"].split()))==list(np.flatnonzero(m&~b))
                    assert list(map(int,r["outgoing"].split()))==list(np.flatnonzero(b&~m))
                    assert int(r["protected"])==mass[m].sum()
                    center=[int(r["point1"]),int(r["point2"])]
                    lookup=engine(center,n,style(center,n,"inverse"))
                    hits=int(np.isin(lookup,pixels,assume_unique=True).sum())
                    assert hits==int(r["hits"])
                    score=float(r["score"])
                    clean=float(r["clean"])
                    coverage=hits/max(changed,1)
                    half=coverage>=.5
                    values[name]=dict(margin=(score-cut)/sd,clean_margin=(clean-cut)/sd,
                             contrast=(score-clean)/sd,hit=int(hits>0),cover=coverage,
                             clean=int(clean>cut),alert=int(score>cut),half=int(half),joint=int(half and score>cut),
                             protect=int(mass[m].sum())/max(changed,1),moves=int((m&~b).sum()))
                out.append(dict(product=p,base=i,shape=entry["shape"],area=entry["area"],strength=entry["strength"],
                         site=site,changed=changed,natural=natural,natural_alarm=int(natural>cut),
                         index=index,**meta,values=values))
    print(p,len(out),cfg["entered"],flush=True)
    return out


def pool(x):
    yield "all",x
    for key in ("product","shape","area","strength"):
        for label in sorted(set(d[key] for d in x)):
            yield str(label),[d for d in x if d[key]==label]
    yield "eligible",[d for d in x if d["rank"]]
    yield "inside",[d for d in x if 0<d["rank"]<=98]
    yield "outside",[d for d in x if d["rank"]>98]


def bases(x):
    return len(set((d["product"],d["base"]) for d in x))


def scalars(x,name):
    return {k:np.asarray([d["values"][name][k] for d in x]) for k in x[0]["values"][name]}


def summarize(x,group):
    a=scalars(x,"aligned")
    common=dict(group=group,n=len(x),bases=bases(x),eligible=sum(d["rank"]>0 for d in x))
    by=[]
    for name in NAMES:
        b=scalars(x,name)
        row=dict(arm=name,**common,live=sum(d["changed"]>0 for d in x),
                 clean_natural=sum(d["natural_alarm"] for d in x))
        for k,v in b.items():
            if k in ("margin","contrast","clean_margin","cover","protect","moves"):
                row[k]=v.mean()
            else:
                row[k]=v.sum()
                row[k+"_up"]=(v>a[k]).sum()
                row[k+"_down"]=(v<a[k]).sum()
        by.append(row)
    # Hindsight union of the actions actually run. Not an upper bound outside these menus.
    reach=[]
    for arm in ("target","placebo","include","mask","uniform","boundary","all"):
        def allowed(key):
            if arm=="all":
                return True
            if arm=="boundary":
                return not key.startswith("any")
            if arm=="uniform":
                return key in ("reverse","random")
            if arm=="mask":
                return key in ("include","remove")
            return key.startswith(arm)
        row=dict(arm=arm,**common)
        for k in ("joint","alert","hit","half"):
            groups=[[d["values"]["aligned"][k]]+[v[k] for name,v in d["values"].items() if allowed(name)] for d in x]
            up=np.asarray([max(v)>v[0] for v in groups])
            row[k+"_room"]=up.sum()
            row[k+"_bases"]=bases([d for d,f in zip(x,up,strict=True) if f])
            row[k+"_risk"]=sum(min(v)<v[0] for v in groups)
        reach.append(row)
    return by,reach


def effects(x,group):
    z=[d for d in x if d["rank"]]
    if not z:
        return []
    a=scalars(z,"aligned")
    sign=np.array([-1. if d["rank"]<=98 else 1. for d in z])
    out=[]
    for key in ("target","placebo","net"):
        for metric_name in ("margin","clean_margin","contrast","alert","clean","hit","joint","half","cover"):
            def delta(mode):
                y=np.array([[d["values"][mode+str(j)][metric_name] for j in range(DRAW)] for d in z])
                return (y-a[metric_name][:,None])*sign[:,None]
            u=delta("target")
            v=delta("placebo")
            diff={"target":u,"placebo":v,"net":u-v}[key]
            # sign positive means retention increased the named quantity.
            # placebos share the same opposing cell as treatments.
            pos=(diff>1.e-10).sum(1)
            neg=(diff< -1.e-10).sum(1)
            out.append(dict(group=group,arm=key,metric=metric_name,n=len(z),bases=bases(z),
                mean=diff.mean(),median=np.median(diff.mean(1)),mean_absolute=np.abs(diff).mean(),
                all_positive=(pos==DRAW).sum(),all_negative=(neg==DRAW).sum(),
                mixed=((pos>0)&(neg>0)).sum(),zero=((pos+neg)==0).sum(),
                ever_pos=(pos>0).sum(),ever_neg=(neg>0).sum(),positive=(pos>=3).sum(),negative=(neg>=3).sum(),
                pos_trials=pos.sum(),neg_trials=neg.sum()))
    return out


def main():
    jobs=parents()[:6]
    weak=read(jobs[0]).get("weak",False)
    assert all(read(j).get("weak",False)==weak for j in jobs)
    engine=Review()
    data=[r for p,j in zip(P,jobs,strict=True) for r in restore(j,p,engine)]
    assert len(data)==1440 and bases(data)==96
    if weak:
        from swapteacher.paired import matched
        matched(jobs,parents()[6:12],data,rows)
    by=[];room=[];paired=[]
    for label,x in pool(data):
        if not x:
            continue
        rows_,headroom=summarize(x,label)
        by+=rows_
        room+=headroom
        paired+=effects(x,label)
    table("by.csv",by)
    table("room.csv",room)
    table("effect.csv",paired)
    table("overall.csv",[r for r in by if r["group"]=="all"])
    dump_metrics([metric("DINO51b" if weak else "DINO51a","historical-fit-synthetic",r["arm"],"joint",r["joint"],"edits","overall.csv")
                  for r in by if r["group"]=="all"])
    save("summary.json",dict(jobs=jobs,weak=weak,bases=bases(data),edits=len(data),engine=engine.meta,
            rank="67..130 by descending B3 aligned, tie raster, 98 kept",draws=DRAW,
            n_eligible=sum(d["rank"]>0 for d in data),n_entered=sum(d["rank"]>98 for d in data),
            interpretation="No new fit. Repeated edit counts and same-layout clean controls are dependent."))


if __name__=="__main__":
    main()
