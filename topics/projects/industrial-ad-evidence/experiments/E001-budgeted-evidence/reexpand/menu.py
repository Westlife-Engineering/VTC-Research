"""DINO37i. Single-card, input-independent menus and realized B3 budget assignments."""
import numpy as np
from common import expired,save
from contrast.score import P
from frontier.mixture import mixture_nearest,report
from productmix.upper import Board,QUAL,lp,load_csv
from reexpand.router import STATIC,DYNAMIC,LOW,HIGH,KEYS
from scorecard import parents,read,table,metric,dump_metrics

TARGETS=("main","rare","area","tail","depth","restored","full","mean")
PROFILES=(None,.01,.05)


class Card(Board):
    def __init__(self,job,target,logs,by,macro):
        cfg=read(job)
        assert target in DYNAMIC and tuple(read(cfg["source"])["keys"])==KEYS
        self.uuid=cfg["uuid"]
        self.keys=list(STATIC)
        self.allkeys=self.keys+[target]
        self.items=logs[target]
        ids=[v["id"] for v in self.items]
        assert len(ids)==len(set(ids))==506
        assert all([v["id"] for v in logs[k]]==ids for k in self.allkeys)
        self.member=np.array([np.repeat([v["product"]==p for v in self.items],2) for p in P])
        self.draws=np.stack([np.array([[float(r["forward"]),float(r["reverse"])] for r in logs[k]]).ravel()
                             for k in self.allkeys])
        self.counts=np.array([int(by[p,target]["tiny"]) for p in P])
        self.data={m:np.array([[float(by[p,k][m]) for k in self.allkeys] for p in P]) for m in (*QUAL,"fp")}
        self.data["capture2048"]*=self.counts[:,None]/213
        for k,v in self.data.items():
            np.testing.assert_allclose(v.sum(0),[float(macro[a][k]) for a in self.allkeys],atol=1.e-10,rtol=0)


def simulate(card,target,weights,model,group,rule):
    d=dict(target=target,scenario=card.rate,rule=rule,model=model,allocation=group,feasible=int(weights is not None),
          budget=card.gold["mean"],target_p95=card.tail,**{"target_"+q:card.gold[q] for q in (*QUAL,"fp")})
    if weights is not None:
        sol=card.summary(weights)
        d.update(sol)
        d.update({"difference_"+q:card.gold[q]-sol[q] for q in (*QUAL,"fp")})
        if group=="common":
            d["weights"]=report(weights[0],card.keys)
        if rule.endswith("G") or rule.endswith("P"):
            assert sol["p95"]<=card.tail+1.e-8
        assert sol["mean"]<=card.gold["mean"]+1.e-8
    return d


def match(card,target):
    values=[]
    for kind,ids in (("neighbors",np.arange(len(card.keys))),
                     ("same_phase",np.array([i for i,k in enumerate(card.keys) if ".l3-12." in k and ".phase." in k])),
                     ("own_routes",np.array([card.keys.index(k.name) for k in (LOW,HIGH)]))):
        times=card.val["mean"].sum(0)
        probs=mixture_nearest(times[ids],card.gold["mean"])
        w=None
        if probs is not None:
            v=np.zeros_like(times)
            v[ids]=probs
            w=np.broadcast_to(v,(len(P),len(v)))
            assert np.isclose((w*card.val["mean"]).sum(),card.gold["mean"])
        values.append(simulate(card,target,w,kind,"common","G--"))
    return values


def panel(job):
    logs={k:[] for k in KEYS}
    for r in load_csv(job,"all"):
        logs[r["arm"]].append(r)
    by={(r["product"],r["arm"]):r for r in load_csv(job,"by")}
    macro={r["arm"]:r for r in load_csv(job,"macro")}
    bound=[];detail=[];adjacent=[]
    for target in TARGETS:
        card=Card(job,target,logs,by,macro)
        for rate in PROFILES:
            expired()
            card.scenario(rate)
            adjacent+=match(card,target)
            for rule in ("G--","GG-","GGG","GPG","PPP"):
                for group in ("common","product"):
                    for objective,guards in (("micro",()),("half2048",()),("joint",( "micro","tp")),
                                              ("all",QUAL)):
                        q="half2048" if guards else objective
                        w=lp(card.val[q],card.constraints(*rule,match=guards),shared=group=="common")
                        d=simulate(card,target,w,objective,group,rule)
                        bound.append(d)
                        if w is not None and target in ("main","rare","depth") and rule=="GGG" and group=="product":
                            detail.extend(dict(target=target,scenario=card.rate,model=objective,**r) for r in card.details(w))
        print(target,len(bound),flush=True)
    return bound,detail,adjacent


def main():
    job=parents()[0]
    bound,detail,adjacent=panel(job)
    primary=[r for r in bound if r["target"]=="main" and r["scenario"] in ("observed","0.01")]
    table("upper.csv",bound)
    table("core.csv",primary)
    table("comparison.csv",[r for r in bound if r["rule"]=="GGG" and r["scenario"]=="observed"])
    table("weights.csv",detail)
    table("adjacent.csv",adjacent)
    dump_metrics([metric("DINO37i","six-dev",r["target"],"half_vs_nearest",r["difference_half2048"],"items","adjacent.csv")
                  for r in adjacent if r["model"]=="neighbors" and r["scenario"]=="observed" and r["feasible"]])
    save("summary.json",dict(job=job,uuid=read(job)["uuid"],targets=TARGETS,fixed=list(STATIC),profiles=PROFILES,
        nearest="Time only. Two adjacent fixed paths. Same_phase uses 98,196,392 late phase. Own_routes always 98 and 392 late phase.",
        limits="Expected development performance. G pooled P per-product - unconstrained, in order mean, FP, P95 (empirical CDF inverse).",
        models="Joint maximizes half with micro and total TP guards, all adds guards for joint hit, half and coverage. LP sees outcomes.",
        note="Each fixed path uses its own training normal cut. No assignment cost. Latency reweighted by scenario, quality unweighted."))


if __name__=="__main__":
    main()
