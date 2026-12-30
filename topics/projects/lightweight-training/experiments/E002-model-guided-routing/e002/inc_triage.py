"""T1. Offline replay of frozen one-support routes on the same images.

Each item is evaluated by itself. All gates use *only* earlier, other-product
normal scores. The cost-matched null is a convex mixture in expectation, no
additional model prediction. The oracle uses the label and is not a method.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from .config import digest
from .inc_parent import emit
from .inc_score import cutoff
from .inc_stats import read,bootstrap
from .runlog import write_json

SHORT="late24.pool"
LONG="q16.full"
FIXED={SHORT:40,LONG:648,"late24.avg64":88,"k24.avg64":88,"q16.pool":88,"q24.pool":88}
H="qwen.h24.4"
POLICIES=("border","confirm","visual")
TARGETS=(10,5,0)


def calibrate(parent,features,category,target):
    ids={pid for pid,y in parent[SHORT].items() if y["product"]!=category}
    assert len(ids)>0 and target in TARGETS
    def normal(by):
        assert all(by[pid]["product"]!=category for pid in ids)
        return np.array([float(by[pid]["n"]) for pid in sorted(ids)])
    t={a:cutoff(normal(parent[a]),target/100) if target else 0. for a in FIXED}
    for a in t:
        if target:
            expected={float(y["t"+str(target)]) for y in parent[a].values() if y["product"]==category}
            assert expected=={t[a]}
    v=normal(parent[SHORT])
    return dict(t=t,frac=.25,normal=len(v),width=float(np.quantile(np.abs(v-t[SHORT]),.25,method="lower")),
                confirm=cutoff(v,.25),visual=cutoff(normal(features),.25))


def route(y,x,rules):
    short=y[SHORT]
    return dict(border=abs(short-rules["t"][SHORT])<=rules["width"],
                confirm=short>rules["confirm"],visual=x>rules["visual"])


def decision(y,s,t,target):
    if target:
        return "Yes" if float(y["v" if s=="V" else "n"])>t else "No"
    z=y[s+"_binary_pred"]
    return z if z in ("Yes","No") else "invalid"


def items(arms,direct,parent,pdirect,target,support):
    expected=set(arms[SHORT])
    assert set(direct)==expected and all(set(arms[a])==expected for a in FIXED)
    assert not expected.intersection(parent[SHORT]) and set(pdirect)==set(parent[SHORT])
    rules={c:calibrate(parent,pdirect,c,target) for c in sorted({r["product"] for r in arms[SHORT].values()})}
    for pid in sorted(expected):
        g=arms[SHORT][pid]["product"]
        assert all(arms[a][pid]["product"]==g for a in FIXED) and direct[pid]["product"]==g
        cal=rules[g]
        for side,s in [("V","v"),("N","n")]:
            m={a:float(arms[a][pid][s]) for a in FIXED}
            y={a:decision(arms[a][pid],side,cal["t"][a],target) for a in FIXED}
            picks=route(m,float(direct[pid][s]),cal)
            actions=[(a,a,FIXED[a],1) for a in FIXED]
            for name,high in picks.items():
                chosen=LONG if high else SHORT
                twice=int(name!="visual" and high)
                actions.append((name,chosen,FIXED[chosen]+twice*FIXED[SHORT],1+twice))
            truth="Yes" if side=="V" else "No"
            oracle=LONG if y[SHORT]!=truth and y[LONG]==truth else SHORT
            actions.append(("oracle",oracle,FIXED[oracle],1))
            for name,a,cost,passes in actions:
                correct=y[a]==truth
                yield dict(support=support,target=target,product=g,camera=arms[a][pid]["camera"],pair_id=pid,
                           role=side,arm=name,chosen=a,rows=cost,passes=passes,answer=y[a],
                           correct=int(correct),yes=int(y[a]=="Yes"),invalid=int(y[a]=="invalid"),
                           rescued=int(correct and y[SHORT]!=truth),lost=int(not correct and y[SHORT]==truth),
                           border=cal["width"],short_threshold=cal["t"][SHORT],
                           confirm_threshold=cal["confirm"],visual_threshold=cal["visual"],
                           long_threshold=cal["t"][LONG])


def calculate(rows):
    products,g=np.unique([z["product"] for z in rows],return_inverse=True)
    weights=bootstrap(len(products),4000,42)
    groups=defaultdict(dict)
    for z in rows:
        key=z["pair_id"],z["role"]
        assert key not in groups[z["arm"]]
        groups[z["arm"]][key]=z
    ids=sorted(groups[SHORT])
    d={}
    for arm,t in groups.items():
        assert set(t)==set(ids)
        arr=[t[k] for k in ids]
        d[arm]=rec=dict(arm=arm,support=arr[0]["support"],target=arr[0]["target"],n=len(ids))
        for name in ("rows","passes"):
            rec[name]=float(np.mean([y[name] for y in arr]))
        rec["long"]=sum(y["chosen"]==LONG for y in arr)
        for role,k in (("V","hit"),("N","fp")):
            group=[v for v in arr if v["role"]==role]
            rec[k]=sum(y["yes"] for y in group)
            rec[k+"_n"]=len(group)
            for field in ("invalid","rescued","lost"):
                rec[role+"_"+field]=sum(y[field] for y in group)
    for a in POLICIES:
        rec=d[a]
        # Match expected *single-pass* visual rows. A two-pass rule pays for both passes.
        p=(rec["rows"]-FIXED[SHORT])/(FIXED[LONG]-FIXED[SHORT])
        if not 0<=p<=1:
            raise ValueError("cost outside the single-pass endpoints")
        rec["mix_long"]=p
        for role,k in (("V","hit"),("N","fp")):
            rec["mix_"+k]=(1-p)*d[SHORT][k]+p*d[LONG][k]
            sub=[key for key in ids if key[1]==role]
            g=np.array([np.searchsorted(products,groups[a][i]["product"]) for i in sub])
            def mean_w(arm,field):
                values=[groups[arm][i][field] for i in sub]
                return (weights@np.bincount(g,values))/(weights@np.bincount(g))
            # Recompute the null mixture probability under each resampling of products.
            frac=(weights@np.bincount(g,[sum(groups[a][i[0],s]["rows"] for s in ("V","N"))/2
                                        for i in sub])/(weights@np.bincount(g))-40)/608
            assert abs(frac[0]-p)<1.e-8
            diff=mean_w(a,"yes")-(1-frac)*mean_w(SHORT,"yes")-frac*mean_w(LONG,"yes")
            assert abs(diff[0]-(rec[k]-rec["mix_"+k])/len(sub))<1.e-8
            lo,hi=np.quantile(diff[1:],[.025,.975])
            rec[k+"_diff"],rec[k+"_lo"],rec[k+"_hi"]=float(diff[0]),float(lo),float(hi)
    return list(d.values())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","first","second","parent","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    a=parser.parse_args()
    inputs=[a.parent,a.parent.parent.parent/"direct/cases.csv",a.first,a.second,
            a.root/"summary/direct/cases.csv",a.root/"summary/direct2/cases.csv"]
    parent=read(inputs[0],FIXED)
    pdirect=read(inputs[1],[H])[H]
    all_rows,summary=[],[]
    for index,suff in enumerate(("",".r2")):
        table=read(inputs[2+index],[a+suff for a in FIXED])
        direct=read(inputs[4+index],[H+suff])[H+suff]
        for target in TARGETS:
            records=list(items({a:table[a+suff] for a in FIXED},direct,parent,pdirect,target,"R"+str(index+1)))
            summary.extend(calculate(records))
            all_rows.extend(records)
    emit(a.out/"main.csv",summary)
    emit(a.out/"cases.csv",all_rows)
    write_json(a.out/"audit.json",dict(module=digest(__file__),inputs={str(f):digest(f) for f in inputs},
        outputs={f.name:digest(f) for f in a.out.glob("*.csv")},policies=POLICIES,targets=TARGETS,
        estimator="Fixed parent gates. Pair-preserving product draws 4000, seed 42. Mixture cost re-matched per draw."))
    print(len(all_rows),"individual decisions",len(summary),"aggregates")


if __name__=="__main__":
    main()
