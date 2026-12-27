"""T4i controller test. Uses offline z only, never used for timing or as model input."""
from types import SimpleNamespace
import torch

from accelerated.binary import ARMS,DEPTHS,OnlineBinary,key,random_mask
from accelerated.verify import PRODUCT_ORDER,dev
from common import save
from scorecard import parents,read


def oracle(p,u21,m06):
    archive=read(u21,p+".json")
    table=read(m06,p+".json")
    assert table["ids"]==archive["ids"]
    rows=dev(p)
    ids=table["ids"]
    ix=[ids.index(q["id"]) for q in rows]
    assert sorted(ix)==list(range(16,len(rows)+16))
    values={key(d):table["scores"]["b"+str(d)] for d in DEPTHS}
    fit={k:z[:16] for k,z in values.items()}
    cut={k:max(z) for k,z in fit.items()}
    targets={}
    masks={}
    for label,arm in ARMS.items():
        a=key(arm.levels[0])
        indexes=set()
        if arm.r:
            plan="+".join(key(d) for d in arm.levels)
            item=archive["decisions"][plan][label.split(".")[1]]
            scores=item["scores"]
            assert item["cut"]==max(scores[:16])
            assert item["alarm"]==[j for j,v in enumerate(scores) if v>item["cut"]]
            indexes=set(item["request"])
            if arm.kind=="shuffle":
                masks[label]=random_mask(p,len(rows),len(set(ix)&indexes))
        else:
            scores=table["scores"][label]
            indexes=set(table["calls"][label])
        t=max(scores[:16])
        cut[label]=t
        preds=[]
        for i,j in enumerate(ix):
            z=tuple(values[key(d)][j] for d in arm.levels)
            assert arm.value(z,cut[a])==scores[j]
            active=len(z)>1
            alert=scores[j]>t
            forced=None
            if arm.kind=="shuffle":
                forced=masks[label][i]
                active=forced
                if not active:
                    alert=z[0]>t
            if arm.kind in ("need","band"):
                active=j in indexes
            preds.append((alert,active,z if active else z[:1],forced))
        targets[label]=preds
    return dict(rows=rows,train=ids[:16],fit=fit,cut=cut,targets=targets,masks=masks)


def test_product(p,u21,m06):
    plan=oracle(p,u21,m06)
    keys=tuple(plan["fit"])
    fake=OnlineBinary(SimpleNamespace(cut=plan["cut"],norm={k:(0.,1.) for k in keys}),None)
    n=0
    for label,arm in ARMS.items():
        for alert,active,z,forced in plan["targets"][label]:
            seen=[]
            def submit(image,k,striped,prior=None,x=None):
                assert prior==x==(seen[-1] if seen else None)
                assert k==key(arm.levels[len(seen)])
                value=z[len(seen)]
                seen.append(k)
                return SimpleNamespace(hidden=k,top=torch.tensor(value,dtype=torch.double))
            fake.submit=submit
            assert fake.score(None,arm,forced)==(alert,active,z)
            assert len(z)==len(seen)
            n+=1
    return n


if __name__=="__main__":
    u21,m06,*others=parents()
    total=sum(test_product(p,u21,m06) for p in PRODUCT_ORDER)
    assert total==len(ARMS)*506
    save("summary.json",dict(u21=u21,m06=m06,total=total,arms=list(ARMS),timing=False))
