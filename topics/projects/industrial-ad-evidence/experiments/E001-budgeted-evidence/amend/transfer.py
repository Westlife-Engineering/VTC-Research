"""OG02. Product and model transfer. Compare counts by orientation, logit contrasts in their own units."""
import csv
from itertools import product,permutations
import numpy as np

from amend.anticipate_score import agree,MODES,TARGETS,SETS
from common import expired,parent_file,save
from scorecard import dump_metrics,metric,parents,read,table

MODELS = ("3B","7B")
GOALS = ("common","net","order","net_order")
PERMS = list(permutations(SETS))


def get(rid,m):
    assert read(rid)["model"]==m
    def rows(path):
        with parent_file(rid,path+".csv").open() as f:
            data = list(csv.DictReader(f))
        assert {r["model"] for r in data}=={m}
        return data
    reality = {(r["category"],r["task"]):r for r in rows("truth")}
    norm = {(r["category"],r["task"],r["normal"]):r for r in rows("normal")}
    assert set(reality)==set(product(SETS,TARGETS))
    assert set(norm)==set(product(SETS,TARGETS,(*SETS,"gray")))
    for k,r in reality.items():
        assert int(r["invalid"])==0
        assert int(r["net"])==int(r["gain0"])-int(r["loss0"])-int(r["gain1"])+int(r["loss1"])
        for goal,tail in (("common",""),("order","_order")):
            v = lambda s: float(norm[(*k,s)][goal])
            assert float(r["same"+tail])==v(k[0])
            assert float(r["gray"+tail])==v("gray")
            assert np.isclose(float(r["others"+tail]),np.mean([v(q) for q in SETS if q!=k[0]]))
    return reality,norm


def scale_free(y,x,continuous):
    result = agree(x,y)
    if not continuous:
        result.pop("mae")
    return result


def summarize(panels):
    stats,null,check,bycat = [],[],[],[]
    for (src,(fore,norm)),(dst,(truth,_)),goal in product(panels.items(),panels.items(),GOALS):
        expired()
        pos = "order" in goal
        continuous = not goal.startswith("net")
        tail = "_order" if pos else ""
        field = "order" if pos else "common"
        base = dict(src=src,dst=dst,goal=goal,units="logit" if continuous else "answer_count")
        idx = list(truth)
        obs = np.array([float(truth[k][goal]) for k in idx])
        pred = {tag:np.array([float(fore[k][tag+tail]) for k in idx]) for tag in MODES}
        lookup = [dict(zip(SETS,p,strict=True)) for p in PERMS]
        bysrc = np.array([[float(norm[(*k,perm[k[0]])][field]) for k in idx] for perm in lookup])
        assert np.array_equal(bysrc[0],pred["same"])
        for scope in ("all","single","joint",*TARGETS):
            ix = np.array([scope=="all" or scope==t or (scope=="single" and not t.startswith("joint")) or
                           (scope=="joint" and t.startswith("joint")) for c,t in idx])
            y,x = obs[ix],bysrc[:,ix]
            for tag,u in pred.items():
                s = scale_free(y,u[ix],continuous)
                stats.append(dict(**base,scope=scope,method=tag,**s))
            value = (np.sign(x)*y).sum(1)
            summary = dict(**base,scope=scope,n=len(y),perms=len(value),signed=value[0],mean=value.mean(),
                           at_least=int((value>=value[0]-1.e-9).sum()))
            if continuous:
                mae = np.abs(x-y).mean(1)
                summary.update(mae=mae[0],avg_mae=mae.mean(),mae_le=int((mae<=mae[0]+1.e-9).sum()))
            null.append(summary)
        for c in SETS:
            ix = np.array([k[0]==c for k in idx])
            a,b = pred["same"],pred["others"]
            for ix_,name,out in ((ix,c,bycat),(~ix,c,check)):
                row = dict(**base,category=name)
                for method,est in (("same",a),("other",b)):
                    s = scale_free(obs[ix_],est[ix_],continuous)
                    row.update({method+"_"+k:s[k] for k in ("informative","right","tie","wrong","signed","potential")})
                    if continuous:
                        row[method+"_mae"] = s["mae"]
                out.append(row)
    return stats,null,check,bycat


def main():
    ids = parents()
    p = {m:get(r,m) for m,r in zip(MODELS,ids[:2],strict=True)}
    rows = summarize(p)
    for name,t in zip(("direction","enumerate","omit","product"),rows,strict=True):
        table(name+".csv",t)
    dump_metrics([metric("OG02 "+r["src"]+" to "+r["dst"]+" "+r["goal"],"mmad",r["method"],
               "direction correct",r["right"],"count","direction.csv") for r in rows[0] if r["scope"]=="all"])
    save("summary.json",dict(inputs=ids,keys=24,n=72,products=6,normal_per_product=4,
             convention="net is difference of correct-count changes between field values, no logit-count MAE"))


if __name__=="__main__":
    main()
