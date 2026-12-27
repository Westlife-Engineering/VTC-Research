"""OU04a. Retain matched query photos, code polarity and pivot occupancy when varying the order."""
from itertools import product
from batchrule.design import FACTORS
from batchrule.measure import record,stratum
from batchrule.visual_score import merge
from scorecard import table,parents
from common import save


def stats(x,arm,o):
    a = record(x["q"],x["obs"][arm])
    order = [p for p in FACTORS if not p[0] and p[3]==o]
    pairs = []
    for _,j,t,r in order:
        u,v = a[0,j,t,r],a[1,j,t,r]
        pairs.append(dict(both=u["hit"]*v["hit"],flipped=int(u["pred"]!=v["pred"]),hit=u["hit"]+v["hit"],
                          choose_a=u["letter_a"]+v["letter_a"],direction=int(u["margin"]+v["margin"]>0),
                          gap=.5*(u["margin"]+v["margin"])))
    assert len(pairs)==4
    return pairs


def main():
    ids = parents()
    late,_,_,_ = merge(ids[0],ids[1:2])
    early,_,_,_ = merge(ids[0],ids[2:3])
    rest,_,_,_ = merge(ids[0],ids[3:6])
    assert len(late)==len(early)==15 and len(rest)==30
    assert [(x["key"],x["q"]) for x in late]==[(x["key"],x["q"]) for x in early]
    by_order,moves = [],[]
    for group,o in product(("change","fixed"),(0,1)):
        db = {}
        for batch,xs in (("late",late),("early",early),("late_rest",rest)):
            selected = [x for x in xs if stratum(x["q"])==group]
            for a in selected[0]["obs"]:
                v = [k for x in selected for k in stats(x,a,o)]
                db[batch,a] = v
                by_order.append(dict(group=group,last_demo="both" if o else "pivot",test=batch,
                              arm=a,n=len(selected),pairs=len(v),**{key:sum(q[key] for q in v) for key in v[0]}))
        for u,v in (("late","early"),("late","late"),("early","early"),("late_rest","late_rest")):
            arms = [(k,k) for k in early[0]["obs"]] if u!=v else [("triad.query","triad.pivot")]
            for a,b in arms:
                x,y = db[u,a],db[v,b]
                for key in ("both","direction"):
                    pairs = list(zip(x,y,strict=True))
                    moves.append(dict(group=group,last_demo="both" if o else "pivot",arm=u+"."+a,vs=v+"."+b,
                        outcome=key,pairs=len(x),gain=sum(r[key]*(1-s[key]) for r,s in pairs),
                        loss=sum(s[key]*(1-r[key]) for r,s in pairs),shared=sum(s[key]*r[key] for r,s in pairs)))
    table("order.csv",by_order)
    table("contrast.csv",moves)
    save("summary.json",dict(inputs=ids,comparisons=len(moves),orders=len(by_order)))


if __name__=="__main__":
    main()
