"""DINO27e1. Within-board expected upper bounds, using dev labels ex post."""
import csv
import warnings
from itertools import product

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from common import expired, parent_file, save
from contrast.score import P
from frontier.mixture import ADAPTIVE, FAMILIES, SCENARIOS, mass, quantile, report
from scorecard import parents, read, table, metric, dump_metrics

TARGET = "shape50.need"
QUAL = ("micro","tp","joint2048","half2048","capture2048")
GOLD = (160,221,149,87)
N = len(P)


def load_csv(job,name):
    with parent_file(job,name+".csv").open() as f:
        return list(csv.DictReader(f))


def lp(profit, inequalities, shared=False):
    """One simplex per product unless restricted to identical probabilities."""
    n,k = profit.shape
    x,y = zip(*inequalities,strict=True)
    A = np.stack(x).reshape(-1,n,k)
    b = np.array(y)
    obj,ub,eq = (profit.sum(0),A.sum(1),np.ones((1,k))) if shared else (
        profit.ravel(), A.reshape(len(A),n*k), np.repeat(np.eye(n),k,axis=1))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",category=OptimizeWarning,message="Unrecognized options detected.*")
        r=linprog(-obj,A_ub=ub,b_ub=b,A_eq=eq,b_eq=np.ones(len(eq)),bounds=(0,1),
                  method="highs",options=dict(threads=1,primal_feasibility_tolerance=1.e-9))
    if r.status==2:
        return None
    assert r.success,r.message
    w = np.maximum(r.x.reshape(-1,k),0)
    w /= w.sum(1,keepdims=True)
    w = np.broadcast_to(w,(n,k))
    assert (np.abs(w.sum(1)-1)<1.e-10).all()
    assert ((A*w).sum((1,2))<=b+1.e-7).all()
    assert abs((w*profit).sum()+r.fun)<1.e-7
    return w


class Board:
    def __init__(self,job):
        cfg=read(job)
        self.family=cfg["family"]
        self.uuid=cfg["uuid"]
        self.keys = sorted(k for k in cfg["arms"] if k not in ADAPTIVE)
        self.allkeys = [*self.keys,TARGET]
        by = {(r["product"],r["arm"]):r for r in load_csv(job,"by")}
        log = {k:[] for k in self.allkeys}
        for r in load_csv(job,"all"):
            if r["arm"] in log:
                log[r["arm"]].append(r)
        self.items=log[TARGET]
        ids=[r["id"] for r in self.items]
        assert len(ids)==len(set(ids))==506
        assert all([r["id"] for r in v]==ids for v in log.values())
        self.member = np.array([np.repeat([r["product"]==p for r in self.items],2) for p in P])
        assert (self.member.sum(0)==1).all()
        self.draws=np.stack([np.array([[float(r["forward"]),float(r["reverse"])] for r in log[k]]).ravel() for k in self.allkeys])
        self.counts=np.array([int(by[p,TARGET]["tiny"]) for p in P])
        assert self.counts.sum()==213
        self.data={m:np.array([[float(by[p,k][m]) for k in self.allkeys] for p in P])
                   for m in (*QUAL,"fp")}
        self.data["capture2048"]*=self.counts[:,None]/213
        macro={r["arm"]:r for r in load_csv(job,"macro")}
        for m,array in self.data.items():
            np.testing.assert_allclose(array.sum(0),[float(macro[k][m]) for k in self.allkeys],atol=1e-10,rtol=0)
        assert tuple(self.data[m][:,-1].sum() for m in QUAL[:4])==GOLD
        assert self.data["fp"][:,-1].sum()==16

    def scenario(self,rate):
        self.rate="observed" if rate is None else f"{rate:.2f}"
        w=self.w=np.repeat(mass(self.items,rate)/2,2)
        self.freq=self.member@w
        v=self.conditional=self.member*w/self.freq[:,None]
        self.times=v@self.draws.T
        self.tail=quantile(self.draws[-1],w)
        self.local=np.array([quantile(self.draws[-1],row) for row in v])
        self.tailprob=np.stack([(self.draws>t)@u for t,u in zip(self.local,v,strict=True)])
        self.data["mean"]=self.times*self.freq[:,None]
        self.data["excess"]=(self.member*w)@(self.draws>self.tail).T
        self.gold={m:values[:,-1].sum() for m,values in self.data.items()}
        self.val={m:values[:,:-1] for m,values in self.data.items()}

    def constraints(self,mean="G",fp="G",tail="G",match=()):
        # P adds six local constraints. For means and counts these imply the pooled one.
        out=[]
        for m,level in (("mean",mean),("fp",fp)):
            if level=="G":
                out.append((self.val[m],self.gold[m]))
            if level=="P":
                v=self.times if m=="mean" else self.data[m]
                out.extend((v[:,:-1]*selector[:,None],v[i,-1]) for i,selector in enumerate(np.eye(N)))
        if tail in ("G","P"):
            out.append((self.val["excess"],.05))
        if tail=="P":
            out.extend((self.tailprob[:,:-1]*selector[:,None],.05) for selector in np.eye(N))
        out.extend((-self.val[m],-self.gold[m]) for m in match)
        return out

    def summary(self,w):
        out={m:float((z*w).sum()) for m,z in self.val.items()}
        proba=(w.T@self.member)*self.w
        rows,cols=np.where(proba>0)
        out["p95"]=quantile(self.draws[rows,cols],proba[rows,cols])
        out["max_product_ms_over"]=float((np.sum(w*self.times[:,:-1],axis=1)-self.times[:,-1]).max())
        out["max_product_fp_over"]=float((np.sum(w*self.val["fp"],axis=1)-self.data["fp"][:,-1]).max())
        out["max_product_tail_prob"]=float((self.tailprob[:,:-1]*w).sum(1).max())
        return out

    def details(self,w):
        for i,p in enumerate(P):
            probs=w[i,:,None]*self.conditional[i]
            rows,cols=np.where(probs>0)
            result=dict(product=p,prob=report(w[i],self.keys),mean=w[i]@self.times[i,:-1],
                budget=self.times[i,-1],p95=quantile(self.draws[rows,cols],probs[rows,cols]),tail=self.local[i])
            for m in (*QUAL,"fp"):
                u=self.data[m][i]*(213/self.counts[i] if m=="capture2048" else 1.)
                result[m]=w[i]@u[:-1]
                result["target_"+m]=u[-1]
            yield result


def panel(board,prior,solutions,details,local):
    s=board
    def submit(limits,goal,benefits=(),shared=False,name=None):
        objective=s.val[goal]*(-1 if goal in ("mean","fp") else 1)
        weights=lp(objective,s.constraints(*limits,match=benefits),shared)
        index=dict(family=s.family,scenario=s.rate,limits=limits,criterion=name or goal,
                   shared=int(shared))
        row=dict(**index,budget=s.gold["mean"],tail=s.tail,feasible=int(weights is not None))
        if weights is not None:
            row.update(s.summary(weights))
            for key in (*QUAL,"fp"):
                row["target_"+key]=s.gold[key]
            if s.rate in ("observed","0.01") and not shared:
                details.extend(dict(**index,**r) for r in s.details(weights))
        solutions.append(row)
        return row

    for goal in ("micro","joint2048","half2048","capture2048"):
        ref=prior[s.family,s.rate,"mean_fp_tail_max_"+goal]
        row=submit("GGG",goal,shared=True)
        np.testing.assert_allclose([row["budget"],row["tail"],row[goal]],
                                   [float(ref[k]) for k in ("budget","tail",goal)],atol=1.e-7,rtol=0)
    for m,f,t in product("GP","GP","-GP"):
        expired()
        code=m+f+t
        for goal in QUAL:
            submit(code,goal)
        for variant,benefits in (("binary",QUAL[:2]),("all",QUAL)):
            d=submit(code,"mean",benefits,name="min_time_"+variant)
            if d["feasible"]:
                assert d["mean"]<=s.gold["mean"]+1.e-7
    for kind,benefits in (("binary",QUAL[:2]),("all",QUAL)):
        submit("-GG","mean",benefits,name="uncapped_ms_"+kind)
        submit("G-G","fp",benefits,name="uncapped_fp_"+kind)
    # Each local upper ignores the pooled tail, so is optimistic even under PPP.
    for i,p in enumerate(P):
        def sub(v):
            return v[i:i+1,:-1]
        def cap(v):
            return (sub(v),v[i,-1])
        for code in ("G","P"):
            limits=[cap(s.times),cap(s.data["fp"])]
            if code=="P":
                limits.append((sub(s.tailprob),.05))
            out=dict(family=s.family,scenario=s.rate,product=p,tail_applied=int(code=="P"),
                     budget=s.times[i,-1],fp=s.data["fp"][i,-1],tail=s.local[i])
            for q in QUAL[:4]:
                a=s.data[q]
                w=lp(sub(a),limits)
                out["target_"+q]=a[i,-1]
                out[q]=float((w*sub(a)).sum()) if w is not None else ""
                if q=="micro" and w is not None:
                    out["weights"]=report(w[0],s.keys)
            local.append(out)


def main():
    source,*jobs=parents()[:5]
    assert jobs==list(read(source)["jobs"])
    prior={(r["family"],r["scenario"],r["rule"]):r for r in load_csv(source,"optimistic") if r["target"]==TARGET}
    sol=[]; details=[]; local=[]; cards={}
    for job in jobs:
        b=Board(job)
        cards[b.family]=b.uuid
        for rate in SCENARIOS:
            b.scenario(rate)
            panel(b,prior,sol,details,local)
    assert set(cards)==set(FAMILIES)
    table("upper.csv",sol)
    table("decomposition.csv",details)
    table("local.csv",local)
    short=[r for r in sol if r["scenario"] in ("observed","0.01") and r["limits"] in ("GGG","PPP","PGG","GPG","PPG")
           and r["criterion"] in ("micro","min_time_binary","min_time_all")]
    table("main.csv",short)
    table("local_main.csv",[r for r in local if r["scenario"]=="observed" and r["tail_applied"]])
    dump_metrics([metric("DINO27e1","six-dev",r["family"]+"."+r["limits"],"micro_upper",r["micro"],
        "expected_count","main.csv") for r in short if r["criterion"]=="micro" and r["scenario"]=="observed"
        and not r["shared"] and r["feasible"]])
    save("summary.json",dict(cards=cards,source=source,jobs=jobs,n=len(sol),target=TARGET,
        limits="Mean/FP/P95. G global, P per product, - none. P for P95 also imposes G. Left inverse empirical CDF.",
        costs="Observed or equal products at hypothetical defect rates. Quality always on all 506 original items.",
        upper="Post hoc only. Distributions on complete already measured paths, one draw per item. Capture pooled.",
        local="Per-product upper limits ignore pooled tail.",matched_global=64))


if __name__=="__main__":
    main()
