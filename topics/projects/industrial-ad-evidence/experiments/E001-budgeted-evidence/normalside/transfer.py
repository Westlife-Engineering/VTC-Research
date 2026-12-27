"""PE02. Product-level rankings, using normal images to predict 7B OF sensitivity."""
import csv
from itertools import permutations,product,combinations

import numpy as np
from scipy.stats import rankdata

from amend.panel import SETS
from amend.score import join
from common import expired,save,parent_file
from normalside.grade import contrast
from scorecard import parents,read,table

C = list(SETS)
GROUPS = [[c for c in C if SETS[c][0]==a] for a in ("x","y")]
assert sum(GROUPS,[])==C
ASSIGN = [a+b for a,b in product(*(permutations(g) for g in GROUPS))]


def load(rid,key):
    with parent_file(rid,key+".csv").open() as f:
        return list(csv.DictReader(f))


def real(rid):
    info = read(rid)
    model,rows,_ = join(info["inputs"])
    ref = {r["category"]:r for r in load(rid,"truth") if r["task"]=="where"}
    assert model==info["model"]
    out = []
    for c in C:
        expired()
        combos = []
        for kind in (0,1,"both"):
            g = [r for r in rows if r[0]==c and (kind=="both" or r[2]//2==kind)]
            assert len(g)==(12 if kind=="both" else 6)
            stats = contrast([t[3] for t in g],[t[2]%2 for t in g])
            out.append(dict(model=model,category=c,kind=kind,**stats))
            combos.append(stats)
        for key in ("full","mean","delta"):
            assert np.isclose(np.mean([d[key] for d in combos[:2]]),combos[-1][key])
        for key,r in (("delta","separation_change"),("shift","common"),("full_hit","full_hit"),
                      ("mean_hit","mean_hit"),("tilt","net"),("invalid","invalid")):
            assert np.isclose(combos[-1][key],float(ref[c][r]))
    return out


def compare(x,y):
    rx,ry = rankdata(x),rankdata(y)
    rho = round(float(np.corrcoef(rx,ry)[0,1]),8) if np.std(rx)*np.std(ry)>0 else None
    p = [(x[i]-x[j])*(y[i]-y[j]) for i,j in combinations(range(6),2) if i//3==j//3]
    return dict(rho=rho,right=sum(x*y>0),wrong=sum(x*y<0),target_nonzero=sum(y!=0),
                same_axis=sum(v>0 for v in p),reverse=sum(v<0 for v in p))


def main():
    pilot,*runs = parents()
    h = read(pilot)
    assert h["readable"]
    normal = {(r["target"],r["source"],r["kind"]):r for r in load(pilot,"matrix")}
    actual = sum([real(rid) for rid in runs],[])
    table("real.csv",actual)
    product_rows,stats,assignment = [],[],[]
    for model in ("7B","3B"):
        obs = {r["category"]:r for r in actual if r["model"]==model and r["kind"]=="both"}
        for c in C:
            s = normal[c,c,"spot"]
            u = normal[c,c,"light"]
            product_rows.append(dict(model=model,category=c,spot=s["delta"],light=u["delta"],
                   edge=s["delta_0"],center=s["delta_1"],synthetic_net=int(s["gain"])-int(s["loss"]),
                   **{k:obs[c][k] for k in ("full","mean","delta","gain","loss","full_hit","mean_hit","tilt","shift")}))
        for endpoint in ("delta","net","tilt","shift"):
            y = np.array([obs[c]["gain"]-obs[c]["loss"] if endpoint=="net" else obs[c][endpoint] for c in C])
            def signal(c,s,kind,field):
                return float(normal[c,s,kind][field])
            def estimate(c,s):
                def spot(k):
                    return signal(c,s,"spot",k)
                light = signal(c,s,"light","delta")
                if endpoint in ("tilt","shift"):
                    return dict(common=spot("shift"),tilt=spot("tilt"))
                return dict(spot=spot("delta"),light=light,specific=spot("delta")-light,
                    edge=spot("delta_0"),center=spot("delta_1"),native=-spot("full"),
                    answers=spot("gain")-spot("loss"))
            for name in estimate(C[0],C[0]):
                preds = np.array([[estimate(c,s)[name] for c,s in zip(C,a,strict=True)] for a in ASSIGN])
                values = [compare(x,y) for x in preds]
                own = values[0]
                if endpoint=="delta" and name=="spot":
                    for a,v in zip(ASSIGN,values,strict=True):
                        assignment.append(dict(model=model,assignment="/".join(a),**v))
                for key,x in (("same",preds[0]),("others",(3*preds.mean(0)-preds[0])/2)):
                    r = compare(x,y)
                    ge = sum(v["rho"] is not None and v["rho"]>=r["rho"] for v in values) if r["rho"] is not None else None
                    stats.append(dict(model=model,target=endpoint,method=name,images=key,**r,
                                 ge=ge,defined=sum(v["rho"] is not None for v in values)))
    table("products.csv",product_rows)
    table("scores.csv",stats)
    table("assign.csv",assignment)
    save("summary.json",dict(inputs=parents(),products=C,assignments=len(ASSIGN),
                             primary=stats[0]["rho"],real=72,normal=24))


if __name__=="__main__":
    main()
