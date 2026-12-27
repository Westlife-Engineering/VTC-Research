"""D130. Separate the flexibility of calibration choices from that of A routing."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

import numpy as np
from oracle_core import _frontier
import paired as p
from paired import check
import prefix_bound as bound
from prefix_difficulty import short_slots, counts, column

CORNERS=("fixed","query","calibration","both")
TABLES=("compact","products","support")


def config(name="D130"):
    import prefix_difficulty as d
    prev=d.config()
    return dict(prev,name=name,program="quota_oracle.py",decision="records/D130.md",parents=[*prev["parents"],"D129"],
                code=prev["code"]+["prefix_difficulty.py","records/D129.md","quota_cuts.py","test_quota_cuts.py",
                                   "QUOTA_CUTS.md","test_quota_oracle.py"],
                outputs=["summary.json","witnesses.jsonl",*(k+".csv" for k in TABLES)],reps=0,draws=0)


def index(mask):
    return tuple(map(int,np.flatnonzero(mask)))


def checks(length,selected,high):
    choice=np.zeros(length,bool)
    choice[list(selected)]=True
    check(len(selected)==choice.sum(),"nonunique certificate")
    for b in (high,~high):
        check(choice[b].sum()==b.sum()//2,"changed prefix quota")
    return choice


class Stage:
    def __init__(self,rows):
        self.rows=rows
        self.long=column(rows,"long")
        self.short=column(rows,"short")
        self.high=column(rows,"branch",str)=="H"
        self.base=index(short_slots(rows,"radius"))
        self.ids=[r["id"] for r in rows]
        self.y=column(rows,"label",bool)
        self.tiny=column(rows,"tiny",bool)
        self.n=len(rows)
        check(self.n and len(set(self.ids))==self.n and np.isfinite(self.long).all() and
              np.isfinite(self.short).all() and not (self.tiny&~self.y).any(),"invalid stage")

    def scores(self,selected):
        return np.where(checks(self.n,selected,self.high),self.short,self.long)

    def threshold(self,selected):
        v=self.scores(selected)
        k=self.n-self.n//20-1
        return float(np.partition(v,k)[k])

    def stats(self,cut,selected):
        return counts(self.scores(selected)>cut,self.y,self.tiny)

    def optimize(self,cut):
        if cut not in self._memo:
            parts=[np.flatnonzero(b) for b in (self.high,~self.high)]
            pieces=[bound.front(self.y[u],self.tiny[u],self.long[u]>cut,self.short[u]>cut,len(u)//2)
                    for u in parts]
            solution={}
            for point,keys in bound.join(pieces).items():
                chosen=tuple(sorted(int(u[j]) for u,f,v in zip(parts,pieces,keys,strict=True) for j in f[v]))
                check(self.stats(cut,chosen)==point,"local oracle mismatch")
                solution[point]=chosen
            self._memo[cut]=solution
        return self._memo[cut]


def solve(a,c):
    from quota_cuts import cuts
    check(not c.y.any() and not set(a.ids).intersection(c.ids),"role overlap")
    base=c.threshold(c.base)
    possible=cuts(c.long,c.short,c.high)
    check(base in possible and all(c.threshold(s)==t for t,s in possible.items()),"infeasible cut")
    a._memo={}
    out={}
    for corner in CORNERS:
        choices=possible if corner in ("calibration","both") else {base:c.base}
        family=[]
        for t,w in sorted(choices.items()):
            entries=a.optimize(t) if corner in ("query","both") else {a.stats(t,a.base):a.base}
            family.extend((*r,(float(t),w,ids)) for r,ids in entries.items())
        out[corner]={r[:3]:r[-1] for r in _frontier(family)}
    return out,dict(n=c.n,short=len(c.base),thresholds=len(possible),baseline=base.hex(),
                    minimum=float(min(possible)).hex(),maximum=float(max(possible)).hex())


def priority(v,fp,tp):
    f,u,t=v
    return (max(f-fp,0)+max(tp-u,0),-t,-u,f)


def verify(a,c,choice,point,corner):
    cut,w,ids=choice
    raw=c.scores(w)
    check(cut==c.threshold(w) and a.stats(cut,ids)==point,"witness disagreement")
    if corner in ("fixed","query"):
        check(set(w)==set(c.base),"fixed calibration changed")
    if corner in ("fixed","calibration"):
        check(set(ids)==set(a.base),"fixed query changed")
    s,e=int((raw>cut).sum()),int((raw==cut).sum())
    check(s<=c.n//20<s+e,"ties invalid")
    return dict(n=a.n,nshort=len(ids),cal_n=c.n,cal_short=len(w),cal_over=s,cal_equal=e,
                changed_A=len(set(ids)^set(a.base)),changed_cal=len(set(w)^set(c.base)),
                baseline=c.threshold(c.base).hex(),cut=cut.hex(),fp=point[0],tp=point[1],tiny_tp=point[2])


def evaluate(rows,limits,stop=lambda:None):
    out={k:[] for k in (*TABLES,"witnesses")}
    parts=p.bucket(sorted(rows,key=lambda r:r["id"]),lambda r:(*p.product(r),r["role"]))
    all_keys=sorted({key[:2] for key in parts})
    check(len(parts)==2*len(all_keys)>0,"missing groups")
    for ds,keys in p.bucket(all_keys,lambda k:k[0]).items():
        limit=limits[ds]
        cap,floor,minimum=[int(limit[k]) for k in ("max_fp","min_tp","min_tiny")]
        products=[]
        for _,name in keys:
            stop()
            a,c=(Stage(parts[ds,name,k]) for k in ("A","calibration"))
            table,info=solve(a,c)
            products.append((name,a,c,table))
            out["support"].append(dict(dataset=ds,product=name,**info,
                                       **{k+"_points":len(z) for k,z in table.items()}))
        objective={}
        for corner in CORNERS:
            stop()
            glob=bound.join([table[corner] for name,a,c,table in products])
            best=bound.target(glob,max_fp=cap,min_tp=floor)
            objective[corner]=priority(best,cap,floor)
            cost=objective[corner][0]
            reports=[]
            for (name,a,c,table),v in zip(products,glob[best],strict=True):
                selection=table[corner][v]
                info=verify(a,c,selection,v,corner)
                head=dict(dataset=ds,corner=corner,product=name)
                out["products"].append(dict(**head,**info))
                _,w,chosen=selection
                out["witnesses"].append(dict(**head,**info,short_A=[a.ids[i] for i in chosen],
                                             short_cal=[c.ids[i] for i in w]))
                reports.append(info)
            fields=("n","nshort","cal_n","cal_short","changed_A","changed_cal","fp","tp","tiny_tp")
            total={k:sum(g[k] for g in reports) for k in fields}
            check(tuple(total[k] for k in ("fp","tp","tiny_tp"))==best,"global witness")
            out["compact"].append(dict(dataset=ds,corner=corner,max_fp=cap,min_tp=floor,min_tiny=minimum,
                frontier=len(glob),cost=cost,meets=cost==0 and best[2]>=minimum,
                changed_cuts=sum(r["cut"]!=r["baseline"] for r in reports),**total))
        for k in ("query","calibration"):
            check(objective["both"]<=objective[k]<=objective["fixed"],"nested frontiers")
    return out


def load(st,state):
    from budget_effects import inputs
    from verify_run import readlines
    cfg=state["config"]
    src=st.get(st.path_for("D129","out/summary.json"))
    check(src["samples"]==state["samples"] and src["parents"]=={k:v for k,v in state["receipts"].items()
          if k!="D129"} and src["objective"]=="fixed_calibration_and_quota","parents")
    rows=inputs(cfg)
    link={r["id"]:r for r in rows}
    for v in readlines(st.path_for(cfg["signals"],"out/signals.jsonl")):
        r=link.pop(v["id"])
        check(all(v[k]==r[k] for k in ("role","sha256","branch")),"wrong input")
        r["radius"]=v["radius"]
    check(not link and len(rows)==12221,"incomplete role")
    return rows


def main(path):
    import study as st
    from tables import output
    state=st.get(path)
    check(config(state["name"])==state["config"],"unexpected corner study")
    def read(key):
        with st.path_for("D129","out/"+key+".csv").open() as f:
            return list(csv.DictReader(f))
    caps={r["dataset"]:r for r in read("oracle")}
    expected={r["dataset"]:r for r in read("quality") if (r["arm"],r["site"])==("radius","own")}
    controls={(r["dataset"],r["product"]):r for r in read("products") if r["arm"]=="radius"}
    result=evaluate(load(st,state),caps,stop=st.check_stop)
    check(len(result["compact"])==8 and len(result["products"])==108,"groups")
    for z in result["compact"]:
        ds=z["dataset"]
        check(z["nshort"]==int(caps[ds]["q"]),"short count")
        if z["corner"]=="fixed":
            check(all(z[k]==int(expected[ds][m+"_hit"]) for k,m in
                      zip(("fp","tp","tiny_tp"),("fpr","recall","tiny_recall"))),"D129 actual")
        if z["corner"]=="query":
            check(all(z[k]==int(caps[ds][k]) for k in ("fp","tp","tiny_tp","cost")),"D129 bound")
    for z in result["products"]:
        r=controls[p.product(z)]
        check(z["baseline"]==r["cut_hex"] and z["nshort"]==int(r["short"])
              and z["cal_short"]==int(r["short_cal"]),"D129 cut and quota")
    root=path.parent/"out"
    root.mkdir()
    for key in TABLES:
        output(root,key,result[key])
    with (root/"witnesses.jsonl").open("x") as f:
        for row in result["witnesses"]:
            f.write(json.dumps(row,allow_nan=False,separators=(",",":"))+"\n")
    p.write(root/"summary.json",dict(split="A",parents=state["receipts"],samples=state["samples"],
             checks=["D129i","D129"],objective="hindsight_four_corners",counts={k:len(r) for k,r in result.items()}))


def export(name="D130"):
    from reference_tables import Export
    ex=Export(name)
    meta=ex.source(name,"summary.json")
    check(meta["objective"]=="hindsight_four_corners" and meta["split"]=="A","unexpected report")
    for key in TABLES:
        rows=ex.source(name,key+".csv")
        check(len(rows)==meta["counts"][key],"missing rows")
        ex.add(key,rows)
    ex.end()


if __name__=="__main__":
    if sys.argv[1]=="export":
        from control import lock
        with lock("timing",shared=True):
            export(*sys.argv[2:])
    else:
        main(Path(sys.argv[1]))
