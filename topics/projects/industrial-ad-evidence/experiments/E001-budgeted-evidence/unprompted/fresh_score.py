"""OJ03. Compare disclosure and correctness of open positions without discarding omissions."""
from itertools import product
import numpy as np

from amend.panel import SETS,select
from common import expired,parent_file,read_jsonl,save
from scorecard import dump_metrics,metric,parents,read,table
from unprompted.fresh import KEYS,FRESH,follow,new_rows,LIMIT
from unprompted.rubric import SIDE,classify,match

ARMS = (*FRESH,"blind")
BASELINE = (("mean","full"),("detail","mean"),("small","mean"),("full","blind"),("mean","blind"))
CENTER = r"cent(?:er|re|ral|rally|ered|red)|middle|midpoint|midway"


def join(ids):
    base,lock = ids[:2]
    data = new_rows(base,lock)
    actual = {r["ticket"]:r for r in select(read(base)["inputs"][0]) if r["order"]>0}
    out,checks,models = [],[],set()
    for j,rid in enumerate(ids[2:4]):
        h = read(rid)
        assert h["inputs"][0]==base and h["lock"]==lock and h["part"]==str(j)
        assert h["n"]==24 and h["calls"]==99 and h["cap"]==LIMIT and h["arms"]==list(FRESH)
        assert len(h["checks"])==12 and h["keys"]==list(KEYS)
        models.add(h["model"])
        checks.extend(h["checks"])
        reference = read(rid,"blind.json")
        q = [x for x in data if list(SETS).index(x["category"])%2==j]
        assert len(q)==24
        for x,z in zip(q,read_jsonl(parent_file(rid,"fresh.jsonl")),strict=True):
            expired()
            u = actual.pop(z["ticket"])
            c = u["category"]
            assert x["ticket"]==u["ticket"] and x["sha256"]==u["image"]==z["digest"]
            assert h["questions"][c]==follow(c) and tuple(z["arms"])==FRESH
            assert z["templates"]["392"]==z["templates"]["196"]
            a = dict(z["arms"],blind=reference[c])
            assert all(set(r)==set(KEYS) for r in a.values())
            out.append((u,a))
    assert len(models)==1 and not actual
    return models.pop(),out,checks


def position(c,v):
    return classify(c,"where",v["raw"],v["stop"])


def measure(p,y):
    return dict(hit=(p==y).sum(),wrong=((p>=0)&(p!=y)).sum(),stated=(p>=0).sum(),absent=(p==-1).sum(),
                conflict=(p==-2).sum(),negative=(p==-3).sum(),truncated=(p==-4).sum())


def change(p,q,y):
    v,w = p==y,q==y
    return dict(prior=w.sum(),hit=v.sum(),gain=(v&~w).sum(),loss=(w&~v).sum(),change=(p!=q).sum(),
                wrong_to_right=(v&~w&(q>=0)).sum(),new=(v&(q<0)).sum(),right_to_wrong=(~v&w&(p>=0)).sum(),
                omitted=(w&(p<0)).sum(),extra_wrong=((p>=0)&~v&(q<0)).sum(),named_delta=(p>=0).sum()-(q>=0).sum())


def pair_stats(p,rows):
    # Same type and replicate, with both sides. Also all 2 by 2 cross-replicate combinations.
    hits = []
    for c,f,i,j in product(dict.fromkeys(u["category"] for u,a in rows),range(2),(1,2),(1,2)):
        by = {(u["where"],u["order"]):p[t] for t,(u,a) in enumerate(rows) if u["category"]==c and u["defect"]==f}
        assert len(by)==4
        x,z = by[0,i],by[1,j]
        hits.append((i==j,x==0 and z==1,x==1 and z==0,x==z and x>=0,min(x,z)<0))
    arr = np.array(hits)
    return dict(pairs=len(hits),both=arr[:,1].sum(),reversed=arr[:,2].sum(),same=arr[:,3].sum(),
         incomplete=arr[:,4].sum(),exact_pair=arr[arr[:,0],1].sum())


def evaluate(m,rows):
    counts,moves,contrast = [],[],[]
    for group in ("all","x","y",*SETS):
        expired()
        r = [(u,a) for u,a in rows if group in ("all",u["category"],u["axis"])]
        meta = dict(model=m,group=group,images=len(r))
        preds = {}
        truth = np.array([u["where"] for u,a in r])
        for arm,k in product(ARMS,KEYS):
            responses = [a[arm][k] for u,a in r]
            assert all(0<len(z["tokens"])<=LIMIT and z["stop"] in ("eos","cap") for z in responses)
            p = np.array([position(u["category"],a[arm][k]) for u,a in r])
            preds[arm,k] = p
            missing_center = sum(s==-1 and match(CENTER,v["raw"]) for s,v in zip(p,responses,strict=True))
            off = sum(s==-1 and match("|".join(SIDE["y" if u["axis"]=="x" else "x"]),z["raw"])
                      for s,(u,a),z in zip(p,r,responses,strict=True))
            cnt = [len(v["tokens"]) for v in responses]
            counts.append(dict(**meta,arm=arm,task=k,**measure(p,truth),center_without_side=missing_center,
                     off_axis_only=off,total_tokens=sum(cnt),average=np.mean(cnt),max_tokens=max(cnt),
                     unique=len({v["raw"] for v in responses})))
            contrast.append(dict(**meta,arm=arm,task=k,**pair_stats(p,r)))
        comps = [((a,k),(b,k)) for a,b in BASELINE for k in KEYS]
        comps += [((a,k),(a,v)) for a in ARMS for k,v in [*((k,"short") for k in KEYS[1:]),
                                               ("KW","WK"),("KW","shape"),("KW","sentence")]]
        if group in ("all","x","y"):
            for a,b in comps:
                moves.append(dict(**meta,arm=".".join(a),baseline=".".join(b),**change(preds[a],preds[b],truth)))
    return counts,moves,contrast


def main():
    ids = parents()
    m,r,audit = join(ids)
    a,b,c = evaluate(m,r)
    for name,x in zip(("answers","moves","pairs"),(a,b,c),strict=True):
        table(name+".csv",x)
    dump_metrics([metric("fresh "+m+" "+r["task"],"mmad",r["arm"],"correct side",r["hit"],"count",
                 "answers.csv") for r in a if r["group"]=="all"])
    save("summary.json",dict(inputs=ids,model=m,n=len(r),checks=len(audit),top=sum(x["top_match"] for x in audit),
                       error=max(x["diff"] for x in audit)))


if __name__=="__main__":
    main()
