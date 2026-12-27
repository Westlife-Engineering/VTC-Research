"""C11c. Separate learnt label, order, and menu preference on a balanced design."""
from itertools import product
import numpy as np
from common import PRODUCTS,EXPAND,read_jsonl,parent_file,save
from scorecard import read,parents,table,metric,dump_metrics
from semanticpair.cards import TEMP,COLOUR
from semanticpair.listing import ALPHABETS,CONDITIONS,POLAR,definitions

P = PRODUCTS+EXPAND
LIST = ("p","m","x")


def decode(data,protocol):
    labels = protocol["labels"]
    rows = []
    assert protocol["questions"]==definitions()
    for r in data:
        o = r["order"]
        assert o in (-1,1)
        for w,c in product(COLOUR,CONDITIONS):
            lang,head,ls = c.split(".")
            raw = r["obs"][w+"."+c]
            a,b = [labels[u] for u in ALPHABETS[lang]]
            target = o*(1 if w=="red" else -1)
            dest = target*POLAR[head]
            value = raw["gap"]
            margin = value*dest
            assert abs(value-raw["logits"][0]+raw["logits"][1])<1.e-6
            free = raw["first"]
            rows.append(dict(product=r["product"],id=r["id"],word=w,order=o,vocab=lang,head=head,
                listing=ls,answer=free,gap=value,content=value*target,margin=margin,letter=int(value>0),
                correct=int(margin>0),tie=int(margin==0),aligned=int(value*target>0),
                mass=np.exp(raw["logprob"]).sum(),free=int(free==(a if dest>0 else b)),in_pair=int(free in (a,b)),
                **{f"t{int(t*10)}":1/(1+np.exp(-margin/t)) for t in TEMP}))
    assert len(rows)==len(data)*len(COLOUR)*len(CONDITIONS)
    return rows


def reduce(rows,scope,vocab,universe):
    # n photos x two prompts x listing x label assignment x image order.
    index = {(r["id"],r["word"],r["listing"],r["head"],r["order"]):r for r in rows}
    keys = list(product(universe,COLOUR,LIST,POLAR,(1,-1)))
    assert set(keys)==set(index) and len(keys)==len(rows)
    def get(name):
        return np.array([index[k][name] for k in keys]).reshape(len(universe),2,3,2,2)
    base = dict(product=scope,vocab=vocab,n=len(universe))
    cross = []
    results = []
    fields = ("correct","tie","free","in_pair","mass","gap","content","margin","t5","t10","t20","aligned")
    arrays = {f:get(f) for f in fields}
    for i,ls in enumerate(LIST):
        for j,h in enumerate(POLAR):
            for w,ix in (("all",slice(None)),("red",0),("blue",1)):
                select = np.s_[:,ix,i,j]
                a = arrays["margin"][select]
                z = a.mean(-1)
                r = {k:v[select].mean() for k,v in arrays.items()}
                cross.append(dict(**base,listing=ls,head=h,word=w,
                    paired=(z>0).mean(),zero=(z==0).mean(),joint_swap=(a>0).all(-1).mean(),
                    **{f"s{int(t*10)}":np.mean(1/(1+np.exp(-z/t))) for t in TEMP},**r))
        for kind in ("raw","swap"):
            s = arrays["margin"][:,:,i]
            ok = (s if kind=="raw" else s.mean(-1,keepdims=True))>0
            acc = ok.mean()
            worst = ok.mean((0,1,3)).min()
            both = ok.all(2).mean()
            full = ok.reshape(len(universe),-1).all(1).mean()
            success = (acc>=.85 and worst>=.75 and both>=.70 and full>=.50)
            results.append(dict(**base,arm=".".join((vocab,ls,kind)),listing=ls,kind=kind,
                 accuracy=acc,worst=worst,flip_right=both,all_correct=full,passed=int(success)))
    # Saturated 2x2 on the ordered image sensitivity, red and blue oriented together.
    y = arrays["content"][:,:,:2].mean(-1)
    v = np.array([1.,-1.])
    D = {"default":y,"header":y*v[None,:],"listing":y*v[:,None],"match":y*v[:,None]*v[None,:]}
    fact = dict(**base,**{k:z.mean() for k,z in D.items()})
    for k,z in D.items():
        a = z.mean((1,2,3))
        fact[k+"_positive"] = np.mean(a>0)
        fact[k+"_negative"] = np.mean(a<0)
    r = get("gap")[:,:,:2]
    fact.update(reverse_list=(r[:,:,0]*r[:,:,1]<0).mean(),
                reverse_header=(r[:,:,:,0]*r[:,:,:,1]<0).mean(),
                follows_header=(arrays["margin"][:,:,:2]>0).mean(),
                follows_list=(arrays["content"][:,:,:2]*v[:,None,None]>0).mean(),
                follows_default=(arrays["content"][:,:,:2]>0).mean())
    return cross,results,fact


def main():
    source = parents()[0]
    info = read(source)
    events = read_jsonl(parent_file(source,"events.jsonl"))
    rows = decode(events,info["protocol"])
    n = 24 if info["selection"] else 72
    assert len(events)==2*n and len({r["id"] for r in events})==n
    details,passes,terms = [],[],[]
    for scope,vocab in product(("all",*P),ALPHABETS):
        panel = [r for r in rows if r["vocab"]==vocab and (scope=="all" or r["product"]==scope)]
        ids = sorted({r["id"] for r in panel})
        a,b,c = reduce(panel,scope,vocab,ids)
        details.extend(a)
        passes.extend(b)
        terms.append(c)
    for name,records in (("cross",details),("items",rows),("gates",passes),("terms",terms)):
        table(name+".csv",records)
    agg = [r for r in passes if r["product"]=="all"]
    dump_metrics([metric("C11c" if n==24 else "C11d","trainfit-only",r["arm"],"min_code",r["worst"],"fraction","gates.csv") for r in agg])
    save("summary.json",dict(source=source,count=len(rows),passed=[r["arm"] for r in agg if r["passed"]],
        scope=f"{n} training normals only. Display size 224 and k6 fixed. Header and list crossed, optional answer omission.",
        contrast="Multiply answer gap by red/blue polarity and order. Crossed 2x2 excludes omission. Positive means tracks target under that specific sign rule."))
if __name__=="__main__":
    main()
