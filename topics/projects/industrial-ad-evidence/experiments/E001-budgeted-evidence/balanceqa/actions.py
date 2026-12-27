"""Check constant-quantity plans and enumerate the within-quartet assignment baselines."""
from itertools import permutations
from collections import Counter
import numpy as np
from common import parent_file,read_jsonl,save
from balanceqa.design import NUTS,NUMBERS,PAIRS,ARMS,works,parse,load
from balanceqa.score import truth
from balanceqa.evaluate import assign,decode_one
from scorecard import read,parents,table


def actions(name,groups):
    rows=[]
    for key in ("all","1","2","impossible"):
        subset=[(a,b,plan) for row in groups for (a,b),plan in row.items()
                if key=="all" or key==(str(abs(a-2)) if a+b==4 else "impossible")]
        assert subset
        hist=Counter(t for a,b,t in subset)
        assert set(hist)<=set(["no"]+[s+" "+str(i) for s in ("first","second") for i in range(10)])
        rows.append(dict(arm=name,case=key,n=len(subset),
                         first=sum(t.startswith("first") for a,b,t in subset),
                         second=sum(t.startswith("second") for a,b,t in subset),
                         one=sum(t.endswith(" 1") for a,b,t in subset),
                         two=sum(t.endswith(" 2") for a,b,t in subset),
                         direction=sum(t.split()[0]==("first" if a>b else "second") for a,b,t in subset),
                         executed=sum(works(a,b,t) for a,b,t in subset)))
    return rows


def null(name,arrays):
    # Randomly relabel the four photographs within each quartet. With sign
    # supplied, only the two magnitudes within each sign can be permuted.
    result=[]
    for method in ("all","know_direction"):
        dist=np.ones(1,dtype=np.int64)
        total=0
        flip=0
        for inferred,target in arrays:
            assert sorted(inferred)==sorted(target)==list(NUTS)
            total+=sum(a==b for a,b in zip(inferred,target))
            flip+=sum((a>2)!=(b>2) for a,b in zip(inferred,target))
            choices=[z for z in permutations(target) if method=="all" or
                     all((a>2)==(b>2) for a,b in zip(z,target))]
            hits=[sum(a==b for a,b in zip(z,target)) for z in choices]
            dist=np.convolve(dist,np.bincount(hits,minlength=5))
        result.append(dict(arm=name,baseline=method,n=4*len(arrays),correct=total,bad_sign=flip,
                 assignments=int(dist.sum()),mean=float(np.average(np.arange(len(dist)),weights=dist)),
                 ge=int(dist[total:].sum()),fraction=float(dist[total:].sum()/dist.sum())))
    return result


def main():
    ids=parents()
    panel,run,score=ids[:3]
    assert read(score)["inputs"]==[panel,run]
    labels=truth(panel)
    controls=read(run,"controls.json")
    results=read_jsonl(parent_file(run,"groups.jsonl"))
    rows=load(panel)
    counts=[]
    baselines=[]
    for name in ("gold","blind"):
        truthset=[d["out"] for d in controls["records"]] if name=="gold" else [controls["blind"]["out"]]*12
        counts+=actions(name,[{k:parse(v[1]["raw"],"plan") for k,v in zip(NUMBERS,truthset,strict=True)}])
    for arm in ARMS:
        groups,arrays=[],[]
        for seq,z in zip(rows,results,strict=True):
            target=[labels[r["ticket"]] for r in seq]
            pred=assign([decode_one(s[arm]["out"])["values"] for s in z["single"]])
            arrays.append((pred,target))
            groups.append({(target[i],target[j]):parse(q[arm]["out"][1]["raw"],"plan")
                          for (i,j),q in zip(PAIRS,z["direct"],strict=True)})
        baselines+=null(arm,arrays)
        counts+=actions(arm,groups)
    table("actions.csv",counts)
    table("reference.csv",baselines)
    save("summary.json",dict(inputs=ids,n=24,groups=6))


if __name__=="__main__":
    main()
