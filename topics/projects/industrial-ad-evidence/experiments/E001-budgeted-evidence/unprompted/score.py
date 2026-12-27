"""OJ01. Literal pre-registered scoring and two masked, independent semantic readings."""
from itertools import product

import numpy as np

from amend.panel import SETS,select
from common import expired,parent_file,read_jsonl,save,sha
from scorecard import dump_metrics,metric,parents,read,table
from unprompted import review_one,review_two
from unprompted.blind import collect,order
from unprompted.lock import ARMS,ORDER,SEED,subset
from unprompted.rubric import classify

METHODS = (*ARMS,"blind")
GRADES = ("literal","broad","one","two","one_loose","two_loose","agree","agree_loose")
PAIR = (("mean","full"),("detail","mean"),("detail","full"),("full","blind"))
ASK = ("separate","KW","WK")
FIELDS = ("kind","where")


def code(x,wide):
    f,s = x
    assert f in "ABabXU" and s in "01XU"
    a = f.upper() if wide else f
    return {"A":0,"B":1,"X":-2}.get(a,-1),{"0":0,"1":1,"X":-2}.get(s,-1)


def semantic(a,b):
    def consensus(x,y):
        return tuple(u if u==v else -5 for u,v in zip(x,y,strict=True))
    i,j,k,l = code(a,False),code(b,False),code(a,True),code(b,True)
    return dict(one=i,two=j,one_loose=k,two_loose=l,agree=consensus(i,j),agree_loose=consensus(k,l))


def annotate(c,s,stop,a,b):
    d = {k:tuple(classify(c,f,s,stop,k=="broad") for f in FIELDS) for k in ("literal","broad")}
    d.update(semantic(a,b))
    if stop!="eos":
        return {k:(-4,-4) for k in d}
    return d


def join(ids):
    base,gen,audit,uid = ids[:4]
    h,rows = collect(ids)
    r = read(audit)
    data = parent_file(audit,"review.jsonl")
    assert r["inputs"][:2]==ids[:2] and r["seed"]==SEED and r["digest"]==sha(data.read_bytes())
    assert review_one.DIGEST==r["digest"]==review_two.DIGEST
    pairs = order(rows)
    labels = {}
    for i,(item,t,x,y) in enumerate(zip(read_jsonl(data),pairs,review_one.CODES,review_two.CODES,strict=True)):
        assert item==dict(item=i,category=t[0],text=t[1])
        labels[t] = x,y
    assert len(labels)==r["unique"]
    assert read(base)["inputs"][0]==uid and subset(uid)==[x for x,z in rows]
    truth = {u["ticket"]:u for u in select(read(uid)["inputs"][0]) if u["order"]==0}
    scored = []
    for x,out in rows:
        expired()
        u = truth.pop(x["ticket"])
        c = x["category"]
        assert c==u["category"]
        obs = {}
        for arm in METHODS:
            for q in ORDER:
                z = out[arm][q]
                d = annotate(c,z["raw"],z["stop"],*labels[c,z["raw"]])
                obs[arm,q] = (z,d)
        scored.append((c,u["defect"],u["where"],obs))
    assert len(scored)==24 and not truth
    return h,scored,labels


def agreement(labels):
    out = []
    for group in ("all",*SETS):
        group_keys = [t for t in labels if group=="all" or t[0]==group]
        for broad,f in product((False,True),(0,1)):
            x,y = np.array([[code(k,broad)[f] for k in labels[t]] for t in group_keys]).T
            a = (x>=0)&(y>=0)
            lit = np.array([classify(c,FIELDS[f],txt,"eos",broad) for c,txt in group_keys])
            exact = (x==y)&a
            out.append(dict(group=group,level="broad" if broad else "specific",field=FIELDS[f],
                distinct=len(x),same=(x==y).sum(),both_named=a.sum(),agreed=exact.sum(),
                opposite=(a&(x!=y)).sum(),only_one=((x>=0)^(y>=0)).sum(),
                literal=(lit>=0).sum(),literal_agreed=(exact&(x==lit)).sum(),
                literal_opposite=(exact&(lit>=0)&(lit!=x)).sum()))
    return out


def predict(row,arm,q,level):
    fields = row[-1]
    if q=="separate":
        return tuple(fields[arm,t][1][level][i] for i,t in enumerate(FIELDS))
    return fields[arm,q][1][level]


def study(model,rows):
    counts,moves,style,cost = [],[],[],[]
    for group in ("all",*SETS):
        expired()
        r = [x for x in rows if group=="all" or x[0]==group]
        y = np.array([x[1:3] for x in r])
        base = dict(model=model,group=group,n=len(r))
        for arm,q in product(METHODS,ORDER):
            a = [x[3][arm,q][0] for x in r]
            cost.append(dict(**base,arm=arm,task=q,tokens=sum(len(p["tokens"]) for p in a),
                cap=sum(p["stop"]=="cap" for p in a),unique=len({p["raw"] for p in a}),
                equal_blind=sum(p["raw"]==x[3]["blind",q][0]["raw"] for p,x in zip(a,r,strict=True))))
        for level in GRADES:
            if group!="all" and level not in ("literal","agree_loose"):
                continue
            flags,results = {},{}
            for arm,q in product(METHODS,ASK):
                pred = np.array([predict(x,arm,q,level) for x in r])
                hit = pred==y
                known = pred>=0
                hits = np.column_stack((hit,hit.all(1)))
                flags[arm,q],results[arm,q] = hits,pred
                counts.append(dict(**base,level=level,arm=arm,task=q,type_hit=hit[:,0].sum(),
                  location_hit=hit[:,1].sum(),joint=hits[:,2].sum(),both_known=known.all(1).sum(),
                  **{field+"_"+tag:mask[:,j].sum() for j,field in enumerate(FIELDS)
                     for tag,mask in (("wrong",known&~hit),("absent",pred==-1),("both",pred==-2),
                                   ("neg",pred==-3),("cap",pred==-4),("disagree",pred==-5))}))
            if group!="all":
                continue
            comps = [((a,q),(b,q)) for a,b in PAIR for q in ASK]
            comps += [((a,q),(a,v)) for a in METHODS for q,v in (("WK","KW"),("KW","separate"),("WK","separate"))]
            for a,b in comps:
                for j,f in enumerate((*FIELDS,"joint")):
                    u,v = flags[a][:,j],flags[b][:,j]
                    if j<2:
                        x,w = results[a][:,j],results[b][:,j]
                        changes = (x!=w).sum()
                        opposite = ((x>=0)&(w>=0)&(x!=w)).sum()
                    else:
                        changes = (results[a]!=results[b]).any(1).sum()
                        opposite = ((results[a]>=0)&(results[b]>=0)&(results[a]!=results[b])).any(1).sum()
                    moves.append(dict(**base,level=level,arm=".".join(a),baseline=".".join(b),field=f,
                       prior=v.sum(),hit=u.sum(),gain=(u&~v).sum(),loss=(v&~u).sum(),changes=changes,opposite=opposite))
            for arm in METHODS:
                z = np.stack([flags[arm,q] for q in ASK])
                for j,f in enumerate((*FIELDS,"joint")):
                    w = z[:,:,j]
                    style.append(dict(**base,level=level,arm=arm,field=f,
                        stable=w.all(0).sum(),either=w.any(0).sum(),both_orders=w[1:].all(0).sum(),
                        only_separate=(w[0]&~w[1:].any(0)).sum(),joint_only=(~w[0]&w[1:].any(0)).sum()))
    return counts,moves,style,cost


def main():
    ids = parents()
    h,obs,labels = join(ids)
    a,b,c,d = study(h["model"],obs)
    for path,data in zip(("answers","moves","both","length","agreement"),(a,b,c,d,agreement(labels)),strict=True):
        table(path+".csv",data)
    dump_metrics([metric("open "+r["task"]+" "+r["level"],"mmad",r["arm"],"joint",r["joint"],
                   "count","answers.csv") for r in a if r["group"]=="all" and r["level"] in ("literal","agree_loose")])
    save("summary.json",dict(inputs=ids,n=len(obs),unique=len(labels),model=h["model"],checks=len(h["checks"]),
        top=sum(t["top_match"] for t in h["checks"]),error=max(t["diff"] for t in h["checks"]),
        native=sum(e["identical"] for e in h["native"]),direct=len(h["native"])))


if __name__=="__main__":
    main()
