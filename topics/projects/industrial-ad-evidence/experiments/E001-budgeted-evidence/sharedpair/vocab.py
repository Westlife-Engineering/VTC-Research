"""Separate top-k ordering under ties, paired candidate success and strict full-vocabulary success."""
from collections import Counter
from itertools import product
import numpy as np
from scorecard import parents,read,table
from common import parent_file,read_jsonl,save
from sharedpair.design import WORDS,CODES,answer
from semanticpair.extract import read_gap


def test(events,labels):
    overall=Counter()
    pairs=[Counter() for _ in range(2)]
    for item,obs in events:
        for h in CODES:
            ans={}
            for w in WORDS:
                q=obs[w+"."+h]
                sign=answer(item["s"],item["k"],w,h)
                gap,free,mass=read_gap(q,labels)
                target=labels["Left"] if sign>0 else labels["Right"]
                tied=gap==0
                joint=gap*sign>0
                top=q["first"]==target
                tt=q["top_logits"][0]==q["top_logits"][1]
                outside=free==0
                assert not top or joint or tied
                assert not (top and tied) or tt
                overall.update(n=1,valid=int(not outside),outside=int(outside),strict=int(joint),
                    tied=int(tied),top_tie=int(tt),free=int(top),free_strict=int(top and not tt),
                    tie_rescue=int(top and tied),lost=int(joint and not top))
                ans[w]=(joint,top,top and not tt,tied,outside,sign)
            for a,b in product(("line","dot"),("red","blue")):
                u,v=ans[a],ans[b]
                ok=u[0] and v[0]
                top=u[1] and v[1]
                if top and not ok:
                    assert u[3] or v[3]
                pairs[int(u[-1]!=v[-1])].update(n=1,strict=int(ok),tied=int(u[3] or v[3]),
                     free=int(top),free_strict=int(u[2] and v[2]),outside=int(u[4] or v[4]),
                     tie_rescue=int(top and not ok),lost=int(ok and not top))
    assert overall["strict"]+overall["tie_rescue"]-overall["lost"]==overall["free"]
    return [dict(scope="single",**overall)]+[dict(scope=c,**r) for c,r in zip(("same","conflict"),pairs)]


def main():
    prior=parents()[0]
    data=read_jsonl(parent_file(prior,"events.jsonl"))
    rows=test([(item,item["obs"]) for item in data],read(prior)["labels"])
    table("vocab.csv",rows)
    save("summary.json",dict(inputs=parents(),rows=rows))


if __name__=="__main__":
    main()
