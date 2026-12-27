"""OF03. Same claims in reversed sentence order. Only compare corresponding fields."""
import csv
from itertools import product
import numpy as np

from amend.verify import FACTS,WAYS
from amend.verify_score import collect,unpack,score,METHODS,EXTRA,CONTEXTS
from common import expired,parent_file,save
from scorecard import dump_metrics,metric,parents,read,table


def compare(m,orig,rev):
    summary,moves = [],[]
    n = len(orig)
    assert n==len(rev)
    for arm in (*METHODS,*EXTRA):
        expired()
        for a,b in zip(orig,rev,strict=True):
            assert a[:2]==b[:2]
        data = []
        for j,rows in enumerate((orig,rev)):
            y,d = (np.stack(w) for w in zip(*(unpack(q[arm],v) for c,v,q in rows),strict=True))
            data.append((y,d))
            for f,p in product(range(2),repeat=2):
                label = dict(model=m,arm=arm,field=FACTS[f],polarity=WAYS[p],draft=("TL","LT")[j],
                             focal_last=bool(f!=j))
                q,g = y[:,f,p],d[:,f,p]
                x = q[:,:,1:]
                fixed = (x>=0).all((1,2))
                match = np.array([0,1])[None,:,None]
                other = np.array([1,0])[None,None,:]
                delta = g[:,:,1]-g[:,:,2]
                summary.append(dict(**label,images=n,n=4*n,hit=int((x==match).sum()),valid=int((x>=0).sum()),
                    keep=int((x==1).sum()),target_all=int((x==match).all((1,2)).sum()),
                    other_all=int((x==other).all((1,2)).sum()),always_keep=int((x==1).all((1,2)).sum()),
                    always_reject=int((x==0).all((1,2)).sum()),incomplete=int((~fixed).sum()),
                    disagree_correct=int(((x==match)&(other!=match)).sum()),
                    focal_effect=float((g[:,1,1:]-g[:,0,1:]).mean()),other_effect=float(delta.mean()),
                    change_other=int((x[:,:,0]!=x[:,:,1]).sum()),
                    change_focal=int((x[:,1]!=x[:,0]).sum())))
        (p1,g1),(p2,g2) = data
        for f,p,j in product(range(2),range(2),range(3)):
            a,b = p1[:,f,p,:,j],p2[:,f,p,:,j]
            ok,now = a==[0,1],b==[0,1]
            v,w = g1[:,f,p,:,j],g2[:,f,p,:,j]
            moves.append(dict(model=m,arm=arm,field=FACTS[f],polarity=WAYS[p],other=CONTEXTS[j],n=ok.size,
                    prior=int(ok.sum()),hit=int(now.sum()),gain=int((~ok&now).sum()),loss=int((ok&~now).sum()),
                    changed=int((a!=b).sum()),error=float(np.abs(v-w).max())))
    return summary,moves


def main():
    ids = parents()
    m,a,_ = collect(ids)
    model,b,checks = collect([ids[0],*ids[3:5]],True)
    assert m==model and read(ids[5])["inputs"][:3]==ids[:3]
    for j in range(2):
        initial,reversed_ = read(ids[1+j]),read(ids[3+j])
        anchor = initial["inputs"]+[ids[1+j]]
        assert reversed_["inputs"][:len(anchor)]==anchor and reversed_["base"]==initial["base"]
    x,y = compare(m,a,b)
    # Recompute all reference counts from the old generations. The single-claim prompts are unchanged.
    with parent_file(ids[5],"checks.csv").open() as f:
        old = {(r["arm"],r["field"],r["polarity"],r["other"]):int(r["correct"]) for r in csv.DictReader(f)
               if r["group"]=="all"}
    assert len(old)==len(y)
    for r in y:
        assert r["prior"]==old[tuple(r[k] for k in ("arm","field","polarity","other"))]
    z = score(m,b)
    for path,items in zip(("effect","order","checks","other","combined","moves"),(x,y,*z),strict=True):
        table(path+".csv",items)
    dump_metrics([metric("OF03 "+m+" "+r["field"]+" "+r["draft"],"mmad",r["arm"],
                        "all claims follow focal field",r["target_all"],"count","effect.csv") for r in x
                  if r["polarity"]=="correct"])
    control = [r for r in y if r["other"]=="alone"]
    save("summary.json",dict(inputs=ids,n=len(b),model=m,checks=len(checks),top=sum(r["top_match"] for r in checks),
          error=max(r["diff"] for r in checks),repeat=sum(r["n"] for r in control),
          changes=sum(r["changed"] for r in control),repeat_error=max(r["error"] for r in control)))


if __name__=="__main__":
    main()
