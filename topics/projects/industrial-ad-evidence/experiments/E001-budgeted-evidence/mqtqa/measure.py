"""OE01. Keep out-of-vocabulary generations, conditional rankings, and semantic order apart."""
from slotqa.design import WORDS
from slotqa.measure import KEYS,gold,parse,ranking


def relaxed(key,a):
    z=a["raw"].strip().removesuffix(".")
    return parse(key,dict(stop=a["stop"],raw=z))


def outcome(ans,state):
    truth=gold(state)
    out={}
    for k,a in ans.items():
        options=KEYS[k]
        if k=="reverse":
            options=options[::-1]
        margin=min(ranking(ans,k,truth[k],b) for b in options if b!=truth[k])
        generated=parse(k,a)
        out[k]=dict(cand=int(margin>0),margin=margin,correct=int(generated==truth[k]),
            soft=int(relaxed(k,a)==truth[k]),parsed=int(generated!="?"),first=a["first"],
            cap=int(a["stop"]=="cap"),teacher=int(a["teacher"]),raw=a["raw"],semantic=generated)
    return out


def order(rows,method):
    for x,y in (("FT","TF"),("ET","FE")):
        a,b=gold(x),gold(y)
        allpairs=[(r,s) for r in rows for s in rows if r["slots"]==x and s["slots"]==y]
        for mode in ("balanced","color"):
            use=allpairs if mode=="balanced" else [(r,s) for r,s in allpairs if r["color"]==s["color"]]
            if not use:
                continue
            for task in ("upper","lower","fields","above","action","reverse"):
                if task!="fields" and a[task]==b[task]:
                    continue
                keys=("upper","lower") if task=="fields" else (task,)
                def logit(r):
                    return sum(ranking(r["answer"],k,a[k],b[k]) for k in keys)
                d=[logit(r)-logit(s) for r,s in use]
                yield dict(method=method,states=x+"-"+y,question=task,kind=mode,n=len(use),
                    both_correct=sum(r["flags"][task]*s["flags"][task] for r,s in use),
                    wins=sum(v>0 for v in d),ties=d.count(0),delta=sum(d)/len(d))


def change(a,b):
    return dict(gain=sum(not x and y for x,y in zip(a,b,strict=True)),
                lost=sum(x and not y for x,y in zip(a,b,strict=True)),
                same_right=sum(x and y for x,y in zip(a,b,strict=True)),
                same_wrong=sum(not x and not y for x,y in zip(a,b,strict=True)))


def coupled(rows, other, task, aux="count"):
    """Cross-tabulate signed changes. Condition the pairing null on the physical state."""
    hist={}
    for a,b in zip(rows,other,strict=True):
        state=a["slots"]
        assert a["ticket"]==b["ticket"] and state==b["slots"]
        d,e=(b["flags"][k]-a["flags"][k] for k in (aux,task))
        hist.setdefault(state,[]).append((d,e))
    for d in (-1,0,1):
        for e in (-1,0,1):
            actual=sum(group.count((d,e)) for group in hist.values())
            expected=sum(sum(i==d for i,j in group)*sum(j==e for i,j in group)/len(group)
                         for group in hist.values())
            yield dict(source=aux,target=task,delta_source=d,delta_target=e,n=actual,
                       within_state_expected=expected)


def rankchanges(left,right):
    """Compare the same bottle pair under different allocations. Split ties symmetrically."""
    for x,y in (("FT","TF"),("ET","FE")):
        p,q=gold(x),gold(y)
        for keys in (("upper","lower"),("above",),("action",),("reverse",)):
            if p[keys[0]]==q[keys[0]]:
                continue
            def margin(u):
                return sum(ranking(u["answer"],k,p[k],q[k]) for k in keys)
            def sign(u,v):
                return (margin(u)>margin(v))+.5*(margin(u)==margin(v))
            use=[(i,j) for i,a in enumerate(left) for j,b in enumerate(left)
                 if a["slots"]==x and b["slots"]==y and a["color"]==b["color"]]
            if use:
                r=[(sign(left[i],left[j]),sign(right[i],right[j])) for i,j in use]
                yield dict(states=x+"-"+y,task=keys[0] if len(keys)==1 else "fields",
                           n=len(use),before=sum(a for a,b in r),after=sum(b for a,b in r),
                           gain=sum(max(b-a,0) for a,b in r),loss=sum(max(a-b,0) for a,b in r))
