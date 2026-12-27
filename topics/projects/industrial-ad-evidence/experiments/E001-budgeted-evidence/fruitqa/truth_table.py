"""NO04. All 10 x 10 digit pairs are existing, independent text-only generations from NO03."""
import itertools

import numpy as np

from common import parent_file,read_jsonl,save
from fruitqa.design import DECISIONS,WORDS,parse
from scorecard import parents,read,table


def target(k,a,b):
    return {"more_n":a>b,"more_t":b>a,"equal":a==b,"mixed":bool(a and b),
            "two":a+b==2,"three":a+b==3}[k]


def evaluate(cells,domain):
    plans = []
    for i,k in enumerate(DECISIONS):
        y = np.asarray([target(k,a,b) for a,b in domain])
        ans = np.asarray([cells[z][i][0] for z in domain])
        other = np.asarray([cells[z[::-1]][i][0] for z in domain])
        valid = np.isin(ans,["Yes","No"])
        rev = np.isin(other,["Yes","No"])
        good = (ans=="Yes")
        margin = np.array([cells[v][i][1] for v in domain])
        d = margin[y,None]-margin[None,~y]
        auc = ((d>0)+.5*(d==0)).mean()
        change = np.array([target(k,b,a)!=target(k,a,b) for a,b in domain])
        moves = (ans!=other)&valid&rev
        plans.append(dict(task=k,n=len(y),positive=int(y.sum()),tp=int((good&y).sum()),fp=int((good&~y).sum()),
                          correct=int(((good==y)&valid).sum()),invalid=int((~valid).sum()),yes=int(good.sum()),
                          changed=int(moves.sum()),expected=int(change.sum()),both=int((moves&change).sum()),
                          auc=auc,gap=margin[y].mean()-margin[~y].mean(),max_gap=margin.max(),min_gap=margin.min()))
    return plans


def main():
    ids = parents()
    out = []
    for rid in ids[:2]:
        h = read(rid)
        assert h["keys"]==list(DECISIONS)
        z = read_jsonl(parent_file(rid,"catalog.jsonl"))
        assert len(z)==h["n"]==101
        cells = {}
        for r in z:
            if r["fields"] is None:
                continue
            assert len(r["answers"])==6
            cells[tuple(r["fields"])] = [(parse(k,a["raw"]),a["scores"][WORDS.index("Yes")]-a["scores"][WORDS.index("No")])
                                         for k,a in zip(DECISIONS,r["answers"],strict=True)]
        domain = list(itertools.product(range(10),repeat=2))
        assert set(domain)==set(cells)
        for scope,values in (("all",domain),("small",[v for v in domain if sum(v)<=4])):
            out.extend(dict(model=h["model"],scope=scope,**p) for p in evaluate(cells,values))
    assert len({v["model"] for v in out})==2
    table("truth.csv",out)
    save("summary.json",dict(inputs=ids,n=100,small=15,source="language only, one response per field combination"))


if __name__=="__main__":
    main()
