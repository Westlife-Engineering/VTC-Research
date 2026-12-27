"""OS01a. Condition on product and specific defect type to test localization beyond canonical sites."""
from itertools import permutations
from collections import Counter
import numpy as np

from common import expired,save
from handbook.panel import CHAPTERS,retrieve
from multitask.panel import rgb
from multitask.release import BOX,load
from scorecard import dump_metrics,metric,parents,read,table
from semanticbudget.layout import ALL,MAIN,OTHERS
from semanticbudget.score import observations


def shuffled(m):
    """Compare own to the expectation over every nonidentity partner, with exactly balanced donors."""
    n = len(m)
    assert m.shape==(n,n) and n>=2
    diag = np.diag(m)
    null = (m.sum(1)-diag)/(n-1)
    p = np.array([seq for seq in permutations(range(n)) if all(i!=j for i,j in enumerate(seq))])
    means = m[np.arange(n),p].mean(1)
    assert abs(means.mean()-null.mean())<1e-9
    return diag,null,means


def placement(group,index):
    s = np.stack([u["area"] for u in group])
    levels = np.stack([u["maps"][i] for u,i in zip(group,index,strict=True)])
    assert len(group)==12 and np.all((levels==2).sum(1)==4)
    return s @ (levels==2).astype(float).T


def evaluate(data):
    rows,pieces = [],[]
    for method in (*MAIN,*("rotation"+str(j) for j in range(8))):
        product,labels,observed,matched,other = [],[],[],[],[]
        for c in CHAPTERS:
            expired()
            group = sorted([x for x in data if x["category"]==c],key=lambda x:x["truth"])
            assert [x["truth"] for x in group]==[0]*6+[1]*6
            j = list(CHAPTERS).index(c)
            src = OTHERS[(j+int(method[-1]))%8] if method.startswith("rotation") else method
            x = placement(group,[ALL.index(src)]*len(group))
            for t in range(2):
                ids = np.arange(6)+t*6
                a,b,d = shuffled(x[ids][:,ids])
                assert len(d)==265
                r = x[ids][:,np.arange(6)+(1-t)*6].mean(1)
                pieces.append(dict(method=method,category=c,kind=CHAPTERS[c][t],n=len(ids),
                      own=a.mean(),same=b.mean(),other=r.mean(),increment=(a-b).mean(),
                      permutations=len(d),better=(a.mean()>d+1e-9).sum(),equal=(np.abs(a.mean()-d)<=1e-9).sum()))
                product.extend([c]*6)
                labels.extend([t]*6)
                observed.extend(a)
                matched.extend(b)
                other.extend(r)
        prod = np.array(product)
        aa,bb,rr = map(np.array,(observed,matched,other))
        for c in ("all",*CHAPTERS):
            mark = (prod==c) if c!="all" else np.ones(len(prod),bool)
            a,b,r = (v[mark] for v in (aa,bb,rr))
            inc = a-b
            rows.append(dict(method=method,category=c,n=len(a),own=a.mean(),same=b.mean(),other=r.mean(),
                    instance=inc.mean(),kind=(b-r).mean(),above=(inc>1e-9).sum(),below=(inc< -1e-9).sum(),
                    median=np.median(inc),leave=(aa[~mark]-bb[~mark]).mean() if c!="all" else ""))
    return rows,pieces


def main():
    ids = parents()
    assert read(ids[2])["inputs"][:2]==ids[:2]
    data = observations(*ids[:2])
    q,t,_ = retrieve(ids[0])
    boxes = load("mmad_bbox.json",BOX)
    sizes = Counter()
    for r,u in zip(q,t,strict=True):
        expired()
        b = boxes[u["uid"]]
        size = rgb(r).size
        assert size==(b["width"],b["height"])
        sizes[str(size)] += 1
    a,b = evaluate(data)
    table("exchange.csv",a)
    table("strata.csv",b)
    for first,second in (("semantic","rotation0"),("foreign","rotation1")):
        for k in ("own","instance","same","kind"):
            assert [u[k] for u in a if u["method"]==first]==[u[k] for u in a if u["method"]==second]
    dump_metrics([metric("MMAD handbook","mmad",u["method"],"self minus same-class coverage",u["instance"],
                     "fraction","exchange.csv") for u in a if u["category"]=="all"])
    save("summary.json",dict(inputs=ids,images=len(data),sizes=sizes,groups=16,derangements=265))


if __name__=="__main__":
    main()
