"""RK. Match OQ query identities before building the product x class x replicate x order arrays."""
from itertools import product
import sys

import numpy as np

from common import expired, parent_file, read_jsonl, save
from handbook.panel import CHAPTERS
from handbook.score import margin, prediction
from languageshift.design import FORMS, KEYS, LIMIT, retrieve
from scorecard import dump_metrics, metric, parents, read, table

ARMS = ("full","mean","blind")
SEED = 431
N = 4096


def collect(design, uid, split):
    q,labels,_ = retrieve(design)
    h = read(uid)
    assert h["inputs"][0]==design and h["phase"] in (split,"all")
    assert h["keys"]==list(KEYS) and h["cap"]==LIMIT and h["tokens"]==[32,33]
    assert len(h["checks"])==16 and h["calls"]==4*h["n"]+16
    blind = read(uid,"blind.json")
    assert set(blind)==set(h["layout"])==set(CHAPTERS)
    size = {"pilot":2,"rest":4}[split]
    jobs = [(x,y) for x,y in zip(q,labels,strict=True) if h["phase"] in ("all",x["split"])]
    assert len(jobs)==h["n"]
    items = {}
    for (x,y),r in zip(jobs,read_jsonl(parent_file(uid,"answers.jsonl")),strict=True):
        expired()
        c = y["category"]
        assert r["ticket"]==x["ticket"] and r["digest"]==x["sha256"] and r["category"]==c
        assert r["arms"]["full"]["coords"]==list(range(196))
        assert r["arms"]["mean"]["coords"]==[28*i+2*j for i in range(7) for j in range(7)]
        assert set(h["layout"][c])==set(KEYS)
        assert len({w[1] for w in h["layout"][c].values()})==16
        if split!=x["split"]:
            continue
        i = (c,y["kind"],y["rep"])
        assert i not in items
        items[i] = {a:r["arms"][a]["answers"] for a in ARMS[:2]}
        items[i]["blind"] = blind[c]
    assert len(items)==16*size
    data = {}
    for arm,s in product(ARMS,FORMS):
        scores,preds,strict = [],[],[]
        for ix in sorted(items):
            z = items[ix][arm]
            assert set(z)==set(KEYS)
            for j in (0,1):
                u = z[s+str(j)]
                assert len(u["scores"])==2 and 0<len(u["tokens"])<=LIMIT
                scores.append(margin(u,j))
                preds.append(prediction(u,j))
                strict.append(prediction(u,j,True))
        assert np.isfinite(scores).all()
        data[arm,s] = tuple(np.array(v).reshape(8,2,size,2) for v in (scores,preds,strict))
    return data,h


def gap(x):
    """Average of two order-aligned logit changes. Last three axes are product, class, replicate."""
    return (x[...,0,:,None]-x[...,1,None,:])/2


def center(x):
    return x-x.mean((-2,-1),keepdims=True)


def pearson(x,y):
    x,y = x-x.mean(),y-y.mean()
    d = np.linalg.norm(x)*np.linalg.norm(y)
    return float((x*y).sum()/d) if d else None


def null(x,y):
    # Permute target image identities independently within each product and defect,
    # preserving both orderings, both budgets and all uses of that image.
    rng = np.random.default_rng(SEED)
    i = rng.random((N,*y.shape)).argsort(axis=-1)
    yp = np.take_along_axis(y[None],i,axis=-1)
    a,b = center(gap(x)),center(gap(yp))
    r = (b*a).sum((1,2,3))/(np.linalg.norm(a)*np.linalg.norm(center(gap(y))))
    return np.quantile(r,[.025,.975])


def transfer(x,y):
    a,b = gap(x),gap(y)
    ax,by = center(a),center(b)
    r = pearson(ax,by)
    assert r is not None
    keep = [i for i,c in enumerate(sorted(CHAPTERS)) if c!="hazelnut"]
    leave = [pearson(np.delete(ax,i,0),np.delete(by,i,0)) for i in range(len(a))]
    lower,upper = null(x,y)
    matched = np.eye(x.shape[-1],dtype=bool)
    strong = (np.abs(a)>.125)&(np.abs(b)>.125)
    same = a*b>0
    return dict(pairs=a.size,raw_r=pearson(a,b),centered_r=r,no_hazel_r=pearson(ax[keep],by[keep]),
        loo_min=min(leave),loo_max=max(leave),aligned_r=pearson(center_diag(a,matched),center_diag(b,matched)),
        null_lo=lower,null_hi=upper,positive_x=(a>0).sum(),positive_y=(b>0).sum(),
        positive_both=((a>0)&(b>0)).sum(),same=same.sum(),strong=strong.sum(),strong_same=(same&strong).sum(),
        n_products_positive=sum((ax*by).sum((1,2))>0))


def center_diag(a,matched):
    u = a[:,matched]
    return u-u.mean(1,keepdims=True)


def details(data,arm,s):
    z,p,t = data[arm,s]
    gold = np.arange(2)[None,:,None,None]
    correct = p==gold
    diff = np.stack([gap(z[...,i]) for i in range(2)],axis=-1)
    both = correct.all(-1)
    four = both[:,0,:,None]&both[:,1,None,:]
    if arm=="blind":
        assert (diff==0).all() and not four.any()
    stats = dict(questions=p.size,hits=correct.sum(),valid=(p>=0).sum(),strict=(t==gold).sum(),
        chose_A=(p==np.arange(2)).sum(),chose_first_type=(p==0).sum(),both=both.sum(),
        pairs=four.size,four=four.sum(),direction=(diff>0).all(-1).sum(),gap=diff.mean(),
        letter_bias=(z[...,0]-z[...,1]).mean()/2)
    return stats,dict(hit=correct,both=both,four=four,direction=(diff>0).all(-1))


def main():
    ids = parents()
    counts,moves,changes,edges,terms,products = [],[],[],[],[],[]
    for uid,phase in zip(ids[1:],sys.argv[1:],strict=True):
        data,h = collect(ids[0],uid,phase)
        meta = dict(model=h["model"],phase=phase)
        states = {}
        for arm,s in product(ARMS,FORMS):
            stat,states[arm,s] = details(data,arm,s)
            counts.append(dict(**meta,form=s,arm=arm,**stat))
        loss = {s:data["full",s][0]-data["mean",s][0] for s in FORMS}
        for s in FORMS:
            row = dict(**meta,form=s)
            for label,ref in states["full",s].items():
                now = states["mean",s][label]
                row.update({label+"_lost":(ref&~now).sum(),label+"_gained":(~ref&now).sum()})
            moves.append(row)
            for i,c in enumerate(sorted(CHAPTERS)):
                u,v = h["layout"][c][s+"0"][0],h["layout"][c][s+"1"][0]
                assert u==v
                terms.append(dict(**meta,form=s,product=c,text=u,full=u+196,mean=u+49))
        for a,b in (("1EE","1ZZ"),("1EE","1ZE"),("1EE","1EZ"),("1ZE","1ZZ"),("1EZ","1ZZ"),
                    ("1EE","2EE"),("1ZZ","2ZZ"),("2EE","2ZZ"),("2EE","2ZE"),("2EE","2EZ")):
            expired()
            pair = dict(**meta,source=a,target=b)
            x,y = loss[a].mean(-1),loss[b].mean(-1)
            changes.append(dict(**pair,**transfer(x,y)))
            for label in states["full",a]:
                shared = states["full",a][label]&states["full",b][label]
                ax = shared&~states["mean",a][label]
                by = shared&~states["mean",b][label]
                edges.append(dict(**pair,unit=label,n=shared.size,full_both=shared.sum(),only_source=(ax&~by).sum(),
                                  only_target=(by&~ax).sum(),lost_both=(ax&by).sum(),kept_both=(shared&~ax&~by).sum()))
            if (a,b)==("1EE","1ZZ"):
                for i,c in enumerate(sorted(CHAPTERS)):
                    u,v = gap(x)[i],gap(y)[i]
                    products.append(dict(**pair,product=c,pairs=u.size,english_loss=u.mean(),chinese_loss=v.mean(),
                                      r=pearson(u,v),same=(u*v>0).sum()))
    for name,rows in zip(("counts","moves","transfer","shared","length","products"),
                         (counts,moves,changes,edges,terms,products),strict=True):
        table(name+".csv",rows)
    dump_metrics([metric("RK "+r["model"],r["phase"],r["source"]+"-"+r["target"],
        "centered pair loss Pearson",r["centered_r"],"r","transfer.csv") for r in changes])
    save("summary.json",dict(inputs=ids,seed=SEED,draws=N,splits=sys.argv[1:]))


if __name__=="__main__":
    main()
