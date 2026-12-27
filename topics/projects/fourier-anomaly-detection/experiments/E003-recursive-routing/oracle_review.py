"""D95. Retrospective opportunity bounds and branch-scale controls, A only."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from itertools import combinations
import sys

import numpy as np

import paired as p
from tables import output
import study as st
import action_matrix as am
from action_matrix import (ARMS,INDEX,DS,POOLS,REAL,P,COUNTS,cut,count)
from oracle_core import curves,combine


FILES = ["summary.json","matrix.npz","fronts.csv","limits.csv","witnesses.json","product_bounds.csv",
         "transitions.csv","real.csv","margin.csv","opportunity.csv","audit.json","omission.csv","use.csv"]


def config():
    return dict(name="D95",program="oracle_review.py",kind="analysis",decision="records/R95.md",
                samples=["A","calibration"],parents=[*am.ORIGIN,*am.SCORED.values()],pred=list(am.ORIGIN),
                code=["paired.py","tables.py","oracle_core.py","test_oracle_core.py","ORACLE_CORE.md",
                      "action_matrix.py","test_oracle_review.py"],arms=ARMS,pools=POOLS,real=REAL,
                seed=42,resamples=2000,reserve_bytes=500_000_000,outputs=FILES)


def annotate(point,den):
    f,t,z=map(int,point[:3])
    assert 0<=f<=den[0] and 0<=z<=min(den[2],t) and t-z<=den[1]-den[2]
    out=dict(fp=f,tp=t,tiny_tp=z,normal=int(den[0]),anomaly=int(den[1]),tiny=int(den[2]))
    out.update({key:(100*x/n if n else None) for key,x,n in
                zip(("fpr","recall","tiny_recall"),(f,t,z),den,strict=True)})
    return out


def aggregate(points):
    return tuple(map(sum,zip(*(point[:3] for point in points),strict=True)))


def choose(rows,cap,lower):
    good=[x for x in rows if x[0]<=cap and x[1]>=lower]
    return max(good,key=lambda v:(v[2],v[1],-v[0]),default=None)


def fence(p61,den,strict):
    if strict:
        return p61[:3]
    return p61[0]+den[0]//100,max(p61[1]-den[1]//50,0),max(p61[2]-den[2]//50,0)


def joint(limits):
    return dict(zip(("max_fp","min_tp","min_tiny"),limits,strict=True))


def keep_fixed(options,thresholds,counts,parent):
    # Preserve the same algorithm index for both datasets.
    winners=[]
    for i,(a,b) in enumerate(zip(*(options[d] for d in DS),strict=True)):
        assert a[3]==b[3]
        if all(v[0]<=thresholds[d][0] and v[1]>=thresholds[d][1] for d,v in zip(DS,(a,b),strict=True)):
            diffs=[Fraction(v[2]-parent[d][2],counts[d][2]) for d,v in zip(DS,(a,b),strict=True)]
            wins=[sum(s*Fraction(v[j],counts[d][j]) for d,v in zip(DS,(a,b),strict=True))
                  for j,s in ((1,1),(0,-1))]
            winners.append((min(diffs),sum(diffs),*wins,-i))
    return -max(winners)[-1] if winners else None


def scalar(value):
    return tuple(map(int,value[:3]))


def centered(cal,x):
    # A negative control, not an admissible fitted selector. Every score in each
    # synthetic branch is a translation of arm zero on exactly the same image.
    offsets=(cal-cal[:,0,None]).mean(axis=0)
    z=cal[:,0,None]+offsets
    a=x[:,0,None]+offsets
    assert np.array_equal(
        a>cut(z),np.repeat((x[:,0]>cut(cal[:,0]))[:,None],x.shape[1],axis=1))
    return z,a


def selected(x,which):
    return x[np.arange(len(which)),which]


def group_data(data,rows,ai,ci,name,pool):
    idx=np.asarray([INDEX[a] for a in pool])
    x=data["scores"][np.ix_(ai,idx)]
    z=data["scores"][np.ix_(ci,idx)]
    y=np.array([rows[i]["label"] for i in ai],bool)
    t=np.array([rows[i]["tiny"] for i in ai],bool)
    fixed=x>cut(z)
    den=count(np.ones(len(ai),bool),y,t)
    points=curves(z,x,y,t)
    points["fixed"]=[(*v[:3],pool[i]) for i,v in enumerate(points["fixed"])]
    assert all(v[:3]==count(fixed[:,j],y,t) for j,v in enumerate(points["fixed"]))
    calib,projected=centered(z,x)
    points["placebo"]=curves(calib,projected,y,t)["mixed"]
    # The yes/no complementarity envelope cannot worsen any fixed action.
    decisions=points["decision"][0]
    for f,a,h,_ in points["fixed"]:
        assert decisions[0]<=f and decisions[1]>=a and decisions[2]>=h
        assert any(m[0]<=f and m[1]>=a and m[2]>=h for m in points["mixed"])
    for kind,ma,me in (("mixed",z,x),("placebo",calib,projected)):
        for v in points[kind]:
            tau=float.fromhex(v[3].split(":",1)[1])
            assert cut(ma.min(1))<=tau<=cut(ma.max(1)) and (tau==ma).any()
            assert count(np.where(y,me.max(1),me.min(1))>tau,y,t)==v[:3]
    correct=fixed==y[:,None]
    details={}
    real={}
    for route in REAL.get(name,[]):
        cl=INDEX[route]
        to_axis={k:j for j,k in enumerate(idx)}
        act=np.array([to_axis[k] for k in data["actions"][ai,cl]])
        fit=np.array([to_axis[k] for k in data["actions"][ci,cl]])
        assert np.array_equal(selected(x,act),data["scores"][ai,cl])
        assert np.array_equal(selected(z,fit),data["scores"][ci,cl])
        real[route]={
            "decision":selected(fixed,act),
            "mixed":selected(x,act)>cut(selected(z,fit)),
            "placebo":selected(projected,act)>cut(selected(calib,fit))}
        details[route]=(act,fit)
        assert count(real[route]["mixed"],y,t)==count(data["scores"][ai,cl]>cut(data["scores"][ci,cl]),y,t)
    return dict(den=den,points=points,real=real,correct=correct,fixed=fixed,y=y,t=t,actions=details)


def byproduct(rows,data,tables):
    by=defaultdict(dict)
    for d,b,ai,ci in am.grouped(rows):
        st.check_stop()
        masks={"normal":np.array([rows[i]["label"]==0 for i in ai]),
               "tiny":np.array([rows[i]["tiny"] for i in ai]),
               "other":np.array([rows[i]["label"]==1 and not rows[i]["tiny"] for i in ai])}
        for name,pool in POOLS.items():
            meta=dict(dataset=d,product=b,pool=name)
            g=group_data(data,rows,ai,ci,name,pool)
            den=g["den"]
            for kind,points in g["points"].items():
                for point in points:
                    tables["product_bounds"].append(dict(**meta,kind=kind,witness=point[3],**annotate(point,den)))
            for route,methods in g["real"].items():
                for form,alarm in methods.items():
                    v=count(alarm,g["y"],g["t"])
                    tables["real"].append(dict(**meta,route=route,kind=form,**annotate(v,den)))
            for size,ss in masks.items():
                if not ss.any():
                    continue
                correct=g["correct"][ss]
                can=correct.any(1)
                allok=correct.all(1)
                assert np.array_equal(correct.sum(1)==0,~can)
                numbers=dict(n=int(ss.sum()),all_correct=int(allok.sum()),all_wrong=int((~can).sum()),
                             opportunity=int((can&~allok).sum()))
                hit=data["hit"][np.ix_(ai[ss],[INDEX[a] for a in pool])]
                target=data["target"][ai[ss]]
                if (target>0).all() and hit.min()>=0:
                    # These are diagnostics of alignment, never labels for online routing.
                    numbers.update(all_wrong_some_full_cover=int((~can&(hit==target[:,None]).any(1)).sum()),
                                   all_wrong_every_full_cover=int((~can&(hit==target[:,None]).all(1)).sum()),
                                   all_wrong_zero_contact=int((~can&(hit==0).all(1)).sum()))
                tables["opportunity"].append(dict(**meta,size=size,**numbers))
                for route,(act,fit) in g["actions"].items():
                    chosen=selected(correct,act[ss])
                    for j,action in enumerate(pool):
                        which=act[ss]==j
                        tables["use"].append(dict(**meta,route=route,size=size,action=action,
                            n=int(which.sum()),good=int((chosen&which).sum()),
                            right_choice=int((can&~allok&chosen&which).sum()),
                            wrong_choice=int((can&~chosen&which).sum()),unavoidable=int((~can&which).sum())))
            by[d,b][name]=g
        assert by[d,b]["policy"]["points"]["fixed"][0][3]==P
        # All pairs once with fixed original cuts. No sample is counted as two products.
        vals=data["scores"]
        fixed=(vals[ai]>cut(vals[ci]))
        labels=np.array([rows[i]["label"] for i in ai],bool)
        for i,j in combinations(range(len(ARMS)),2):
            same=data["sets"][ai,i]==data["sets"][ai,j]
            eq=vals[ai,i]==vals[ai,j]
            for size,ss in masks.items():
                if not ss.any():
                    continue
                first=fixed[:,i]==labels
                second=fixed[:,j]==labels
                win=ss&second&~first
                loss=ss&first&~second
                tables["transitions"].append(dict(dataset=d,product=b,size=size,reference=ARMS[i],candidate=ARMS[j],
                      n=int(ss.sum()),rescued=int(win.sum()),lost=int(loss.sum()),
                      both_right=int((ss&first&second).sum()),both_wrong=int((ss&~first&~second).sum()),
                      same_input=int((ss&same).sum()),same_input_rescue=int((win&same).sum()),
                      same_input_loss=int((loss&same).sum()),same_score=int((ss&eq).sum()),same_score_rescue=int((win&eq).sum()),
                      same_score_loss=int((loss&eq).sum())))
    return by


def merged(scope,name,skip=None):
    items={b:v[name] for b,v in scope.items() if b!=skip}
    den=aggregate([x["den"] for x in items.values()])
    arms=POOLS[name]
    points={}
    points["fixed"]=[(*aggregate([v["points"]["fixed"][i] for v in items.values()]),a)
                     for i,a in enumerate(arms)]
    for k,mode in (("product","fixed"),("decision","decision"),("mixed","mixed"),("placebo","placebo")):
        legal={b:v["points"][mode] for b,v in items.items()}
        points[k]=combine(legal,None)
        for point in points[k]:
            assert set(point[3])==set(items)
            actual=[next(v for v in legal[b] if v[3]==w) for b,w in point[3].items()]
            assert aggregate(actual)==point[:3]
    parent=aggregate([v["policy"]["points"]["fixed"][0] for b,v in scope.items() if b!=skip])
    for k in ("product","decision","mixed"):
        for l in points["fixed" if k=="product" else "product"]:
            assert any(v[0]<=l[0] and v[1]>=l[1] and v[2]>=l[2] for v in points[k])
    return den,parent,points


def report_bounds(by,tables):
    witnesses={}
    store={}
    leave={}
    for d in DS:
        groups={b:v for (ds,b),v in by.items() if ds==d}
        for skip in [None,*groups]:
            st.check_stop()
            for name in POOLS:
                den,parent,points=merged(groups,name,skip)
                if skip:
                    leave[d,skip,name]=(den,parent,points["fixed"])
                if not skip:
                    assert den==COUNTS[d]
                    store[d,name]=(den,parent,points)
                    for k,front in points.items():
                        for j,v in enumerate(front):
                            wid=f"{d}/{name}/{k}/{j}"
                            witnesses[wid]=v[3]
                            tables["fronts"].append(dict(dataset=d,pool=name,kind=k,witness=wid,
                                fixed_id=v[3] if k=="fixed" else None,**annotate(v,den)))
                for strict in (False,True):
                    limits=fence(parent,den,strict)
                    for kind,front in points.items():
                        best=choose(front,*limits[:2])
                        info=dict(dataset=d,pool=name,kind=kind,strict=int(strict),
                                  **joint(limits),feasible=int(best is not None),omitted=skip)
                        if best is not None:
                            j=front.index(best)
                            info.update(**annotate(best,den),tiny_pass=int(best[2]>=limits[2]),
                                        tiny_vs_p61=100*(best[2]-parent[2])/den[2] if den[2] else None,
                                        fixed_id=best[3] if kind=="fixed" else None)
                            if skip is None:
                                info["witness"]=f"{d}/{name}/{kind}/{j}"
                        tables["limits" if skip is None else "omission"].append(info)
    for name in POOLS:
        opts={d:store[d,name][2]["fixed"] for d in DS}
        parent={d:store[d,name][1] for d in DS}
        for strict in (False,True):
            lim={d:fence(parent[d],COUNTS[d],strict) for d in DS}
            idx=keep_fixed(opts,lim,COUNTS,parent)
            for d in DS:
                row=dict(dataset=d,pool=name,kind="fixed_joint",strict=int(strict),
                         **joint(lim[d]),feasible=int(idx is not None))
                if idx is not None:
                    best=opts[d][idx]
                    row.update(**annotate(best,COUNTS[d]),fixed_id=best[3],
                        tiny_pass=int(best[2]>=lim[d][2]),tiny_vs_p61=100*(best[2]-parent[d][2])/COUNTS[d][2],
                        witness=f"{d}/{name}/fixed/{idx}")
                tables["limits"].append(row)
    for (held,skip,name),(den,base,opts) in leave.items():
        counts={d:(den if d==held else COUNTS[d]) for d in DS}
        parent={d:(base if d==held else store[d,name][1]) for d in DS}
        fixed={d:(opts if d==held else store[d,name][2]["fixed"]) for d in DS}
        for strict in (False,True):
            lim={d:fence(parent[d],counts[d],strict) for d in DS}
            idx=keep_fixed(fixed,lim,counts,parent)
            for d in DS:
                row=dict(dataset=d,pool=name,kind="fixed_joint",strict=int(strict),
                         **joint(lim[d]),feasible=int(idx is not None),omitted=skip,omitted_dataset=held)
                if idx is not None:
                    best=fixed[d][idx]
                    assert best[3]==fixed[held][idx][3]
                    row.update(**annotate(best,counts[d]),fixed_id=best[3],
                               tiny_pass=int(best[2]>=lim[d][2]),
                               tiny_vs_p61=100*(best[2]-parent[d][2])/counts[d][2])
                tables["omission"].append(row)
    return witnesses


def bootstrap(rows,data):
    # Fixed action decisions and real routes only. Products and arm pools are fixed.
    # No ex-post maximizing policy gets an uncorrected confirmatory interval.
    ra,rc=[np.random.default_rng(r) for r in np.random.SeedSequence(p.SEED).spawn(2)]
    by=defaultdict(list)
    cols={name:np.array([INDEX[a] for a in arms]) for name,arms in POOLS.items()}
    for d,b,ai,ci in am.grouped(rows):
        st.check_stop()
        w=p.weights([rows[i] for i in ai],ra)[0][:p.BASE]
        wc=p.weights([rows[i] for i in ci],rc)[0][:p.BASE]
        x,z=data["scores"][ai],data["scores"][ci]
        cuts=np.stack([p.thresholds(v,wc) for v in z.T],axis=1)
        assert np.array_equal(cuts[0],cut(z))
        alarms=x[None,:,:]>cuts[:,None,:]
        y=np.array([rows[i]["label"] for i in ai],bool)
        t=np.array([rows[i]["tiny"] for i in ai],bool)
        masks=[~y,y,t]
        den=np.column_stack([w[:,m].sum(axis=1) for m in masks])
        by[d,"","pop"].append(den)
        def collect(key,alarm):
            by[key].append(np.column_stack([(w[:,m]*alarm[:,m]).sum(1) for m in masks]))
        collect((d,"",P),alarms[:,:,INDEX[P]])
        for name,idx in cols.items():
            ok=alarms[:,:,idx]
            collect((d,name,"decision"),np.where(y,ok.any(2),ok.all(2)))
            for route in REAL.get(name,[]):
                choices=data["actions"][ai,INDEX[route]]
                collect((d,name,"decision/"+route),alarms[:,np.arange(len(ai)),choices])
                collect((d,name,"mixed/"+route),alarms[:,:,INDEX[route]])
    counts={k:sum(v) for k,v in by.items()}
    out=[]
    for d in DS:
        den=counts[d,"","pop"]
        assert tuple(den[0])==COUNTS[d]
        for (database,name,kind),n in counts.items():
            if d!=database or not name:
                continue
            for ref in ([P,"decision"] if kind!="decision" else [P]):
                base=counts[d,"",P] if ref==P else counts[d,name,ref]
                for j,m in enumerate(["fpr","recall","tiny_recall"]):
                    cell=p.interval(100*p.divide(n[:,j]-base[:,j],den[:,j]))
                    if kind.startswith("decision/") and ref=="decision":
                        assert ((n[:,j]-base[:,j])*(1 if m=="fpr" else -1)>=0).all()
                    out.append(dict(dataset=d,pool=name,kind=kind,reference=ref,metric=m,
                        denominator=int(den[0,j]),hits=int(n[0,j]),baseline=int(base[0,j]),**cell))
    return out


def sumrows(rows,keys,metrics,*,stat=False):
    grouped=p.bucket(rows,lambda r:tuple(r[k] for k in keys))
    for key,rr in grouped.items():
        result=dict(zip(keys,key,strict=True))
        result["product"]="*"
        for m in metrics:
            if all(m in r for r in rr):
                result[m]=sum(r[m] for r in rr)
        if stat:
            result.update(annotate((result["fp"],result["tp"],result["tiny_tp"]),
                                   (result["normal"],result["anomaly"],result["tiny"])))
        yield result


def rollups(tables):
    for name,keys in (("opportunity",["dataset","pool","size"]),("use",["dataset","pool","route","size","action"]),
                      ("transitions",["dataset","size","reference","candidate"])):
        fields=sorted(set().union(*(r.keys() for r in tables[name]))-set(keys)-{"product"})
        totals=list(sumrows(tables[name],keys,fields))
        tables[name].extend(totals)
    tables["real"].extend(list(sumrows(tables["real"],["dataset","pool","route","kind"],
                    ["fp","tp","tiny_tp","normal","anomaly","tiny"],stat=True)))
    for r in tables["transitions"]:
        assert r["rescued"]+r["lost"]+r["both_right"]+r["both_wrong"]==r["n"]
    for r in tables["opportunity"]:
        assert r["all_correct"]+r["all_wrong"]+r["opportunity"]==r["n"]
    for r in tables["use"]:
        assert r["wrong_choice"]+r["unavoidable"]+r["good"]==r["n"]
    limit={(r["dataset"],r["pool"]):r for r in tables["fronts"] if r["kind"]=="decision"}
    real={(r["dataset"],r["pool"],r["kind"]+"/"+r["route"]):r for r in tables["real"] if r["product"]=="*"}
    for r in tables["margin"]:
        key=r["dataset"],r["pool"]
        target=limit[key] if r["kind"]=="decision" else real[(*key,r["kind"])]
        assert r["hits"]==target[{"fpr":"fp","recall":"tp","tiny_recall":"tiny_tp"}[r["metric"]]]


def main(file):
    state=st.get(file)
    assert state["config"]==config()
    rows,data,notes=am.assemble(state)
    notes["original_endpoints"]=am.verify_scores(rows,data,state)
    tables=defaultdict(list)
    by=byproduct(rows,data,tables)
    witness=report_bounds(by,tables)
    tables["margin"]=bootstrap(rows,data)
    rollups(tables)
    folder=file.parent/"out"
    folder.mkdir()
    np.savez(folder/"matrix.npz",**data)
    p.write(folder/"witnesses.json",witness)
    for name,items in tables.items():
        output(folder,name,items)
    summary=dict(arms=ARMS,pools=POOLS,actual=REAL,products=len(by),rows=len(rows),
                 source=notes,tables={k:len(v) for k,v in tables.items()},witnesses=len(witness))
    p.write(folder/"summary.json",summary)
    p.write(folder/"audit.json",dict(receipts=state["receipts"],samples=state["samples"],
             results={f.name:st.sha(f) for f in folder.iterdir()}))
    assert {f.name for f in folder.iterdir()}==set(FILES)
    print(summary["tables"],notes["original_endpoints"],"reproduced endpoints")


if __name__=="__main__":
    main(Path(sys.argv[1]))
