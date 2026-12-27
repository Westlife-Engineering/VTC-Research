"""PF04. Distinguish option-order invariance, correct invariance and format defects."""
from itertools import product
import numpy as np
from amend.design import desired,index,parse,spec
from amend.panel import SETS
from amend.period import strip_dot
from attributelearn.geometry import QUERIES
from attributelearn.score import ARMS,audit
from attributelearn.factors import FACTOR
from attributelearn.factor_score import collect
from common import save
from scorecard import parents,read,table


def grade(d,code,q,j):
    k = q+str(j)
    a = d[k]
    truth = desired(k,code)
    bare = parse(k,a)
    answer = parse(k,dict(a,raw=strip_dot(a["raw"])))
    z = a["scores"][:spec(k)[-1]]
    w = index(k,truth)
    margin = z[w]-max(t for b,t in enumerate(z) if b!=w)
    return [answer,answer==truth,bare>=0,bare==truth,answer>=0,margin]


def votes(data,a,q,cats):
    return np.asarray([[[*grade(data[c][a][key],key[0],q,j)] for j in range(2)]
                       for c in cats for key in sorted(data[c][a])],dtype=float)


def report(model,data):
    out = []
    for a,q,c in product((*ARMS,*FACTOR),QUERIES,("all",*SETS)):
        cats = SETS if c=="all" else [c]
        r = votes(data,a,q,cats)
        base = votes(data,"mean",q,cats)
        p,hit,valid_strict,strict,valid,gap = r.transpose(2,0,1)
        stable = (p[:,0]==p[:,1])&(p.min(1)>=0)
        both = hit.min(1)==1
        assert np.all(~both|stable)
        hits = hit.astype(bool)
        prev = base[...,1].astype(bool)
        changed = p!=base[...,0]
        near = np.minimum(np.abs(gap),np.abs(base[...,5]))<=.03125
        row = dict(model=model,category=c,arm=a,question=q,photos=len(r),valid=int(valid.sum()),
               strict_valid=int(valid_strict.sum()),strict=int(strict.sum()),hit=int(hit.sum()),
               correct_both=int(both.sum()),stable=int(stable.sum()),stable_wrong=int((stable&~both).sum()),
               gain_both=int((both&~prev.all(1)).sum()),loss_both=int((~both&prev.all(1)).sum()),
               changed=int(changed.sum()),near_true=int((changed&near).sum()))
        for j in range(2):
            row.update({f"hit{j}":int(hit[:,j].sum()),f"gain{j}":int((hits[:,j]&~prev[:,j]).sum()),
                       f"loss{j}":int((prev[:,j]&~hits[:,j]).sum())})
        out.append(row)
    return out


def main():
    ids = parents()
    first,details,checks = [],[],[]
    for j,model in enumerate(("3B","7B")):
        d,g,a = read(ids[j]),read(ids[j+2]),[]
        assert d["model"]==g["model"]==model
        anchor = d["inputs"][0]
        data,baseline,_ = audit(model,d["inputs"][1:4],anchor)
        assert all(r["n"]==r["exact_seq"]==r["exact_scores"] for r in baseline)
        z,_,m = collect(g["inputs"][:2])
        assert model==m
        for c in SETS:
            for k in ("full","mean","contrast"):
                assert z[c][k]==data[c][k]
            for k in FACTOR:
                data[c][k] = z[c][k]
        rows = report(model,data)
        first.extend(r for r in rows if r["category"]=="all")
        details.extend(r for r in rows if r["category"]!="all")
        for name,uids in (("PF02",d["inputs"][1:4]),("PF03",g["inputs"][:2])):
            test = [t for uid in uids for t in read(uid)["checks"]]
            for k in sorted({t["name"] for t in test}):
                vals = [t for t in test if t["name"]==k]
                checks.append(dict(model=model,source=name,arm=k,n=len(vals),
                     same=sum(t["top_match"] for t in vals),max_option=max(v["pair"] for v in vals),
                     max_vocab=max(v["diff"] for v in vals)))
    table("consistency.csv",first)
    table("order.csv",details)
    table("batch.csv",checks)
    save("summary.json",dict(inputs=ids,n=72,questions=QUERIES))


if __name__=="__main__":
    main()
