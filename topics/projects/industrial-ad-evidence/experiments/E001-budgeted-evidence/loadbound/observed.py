"""DINO21a. Original trainfit only. Quality audit with label-blind random budgets."""
from math import comb
import numpy as np
from common import PRODUCTS,EXPAND,expired,parent_file,save
from scorecard import parents,read,table,metric,dump_metrics
from evidence.verify import groups
from normalshift.routing import VIEWS as CHANNELS
from decision.counterfactual import distribution,exact
from loadbound.design import TAIL,VIEWS,FIRST,FIXED,ORIGINAL,proposals,evaluate,units,values

P = PRODUCTS+EXPAND


def labels(g,offset):
    pos = g["pos"]
    return dict(pos=pos+offset,neg=g["neg"]+offset,micro=pos[g["tiny"][pos]]+offset)


def rank(z,g):
    n = len(g["neg"])
    w = np.array([comb(i,14)/comb(n,14) for i in range(n+1)])
    counts = (z[...,g["micro"],None]>z[...,None,g["neg"]]).sum(-1)
    return w[counts].mean(-1)


def load(base,q,p):
    rows,h,g,refs = groups(p)
    ids = [r["id"] for r in rows]
    reference = read(q,p+".json")
    assert reference["ids"]==ids+[r["id"] for r in h]
    config = read(base,p+".json")
    assert config["views"]==list(CHANNELS) and config["ids"][:-16]==reference["ids"]
    with np.load(parent_file(base,p+".npz"),allow_pickle=False) as a:
        raw = a["raw"][:,:len(ids)].copy()
    return ids,raw,labels(g,0),reference["records"]


def shuffle(x,z,t,call,g):
    """Uniform random allocation of the observed count within product.
    Also independently permute the fit allocation to refit the cut.
    """
    rows = np.stack((x,z),axis=1)
    hist = np.bincount(call[:16].astype(int),minlength=2)
    cuts,mass = distribution(rows[:16],hist)
    rate = np.bincount(call[16:].astype(int),minlength=2)
    alt = exact(rows,rate,cuts,mass)
    first,second = (rows>t).T
    fixed = first*(1-call[16:].mean())+second*call[16:].mean()
    out = {}
    for name,field in (("micro","micro"),("pos","tp"),("neg","fp")):
        where = g[name]
        out.update({field+"_first":first[where].sum(),field+"_perm":fixed[where].sum(),
                    field+"_perm_recut":alt[where].sum(),field+"_up":((~first&second)[where]).sum(),
                    field+"_down":((first&~second)[where]).sum()})
    return out


def product(p,ids,raw,g,ref):
    rows = []
    states = {}
    n = len(ids)
    tiny,neg,pos = (g[k] for k in ("micro","neg","pos"))
    def add(name,x,z,t,use,d,u,nfit,nloo,fallback,view,bridge=None):
        dev = np.arange(16,n)
        assert len(neg)+len(pos)==len(dev)
        flag = z>t
        assert np.array_equal(np.where(use,z,x)>t,flag)
        h0,h1 = (np.asarray(ref[k]["pos_hits"]) for k in (FIRST,view))
        hit = np.where(use[tiny],h1,h0) if name not in ("first","fixed") else h1
        if bridge:
            old = ref[bridge]
            np.testing.assert_allclose(old["scores"][:n],z,rtol=0,atol=1.e-12)
            assert abs(old["cut"]-t)<1.e-12
            assert np.flatnonzero(use).tolist()==[i for i in old["call"] if i<n]
            assert np.array_equal(hit,old["pos_hits"])
        second = view.startswith("588")
        patches = ((42*42 if name=="fixed" else 20*20)*len(dev) +
                   (42 if second else 56)**2*use[dev].sum())
        log = dict(product=p,arm=name,n=len(dev),n_micro=len(tiny),n_neg=len(neg),n_pos=len(pos),
                d=d,u=u,fit=nfit,loo=nloo,fallback=int(fallback),cut=t,calls=use[dev].sum(),
                normal_calls=use[neg].sum(),tiny_calls=use[tiny].sum(),pos_calls=use[pos].sum(),
                rate=use[neg].mean(),frequency=use[dev].mean(),patches=patches,
                m14=rank(z,g),micro=flag[tiny].sum(),fp=flag[neg].sum(),tp=flag[pos].sum(),
                hit=hit.sum(),joint=(flag[tiny]&hit).sum(),full_hit=h1.sum(),full_joint=(flag[tiny]&h1).sum(),
                **shuffle(x,z,t,use,g))
        rows.append(log)
        states[name]=dict(t=float(t),d=d,u=u,fit=nfit,loo=nloo,call=np.flatnonzero(use).tolist(),
            alarm=np.flatnonzero(flag).tolist(),score=z.tolist(),hit=hit.tolist(),view=view)
    for name,col,view in (("first",0,FIRST),("fixed",6,FIXED)):
        m,s = units(raw[:,:16])
        x = ((raw-m)/s)[col]
        add(name,x,x,x[:16].max(),np.zeros(n,bool),0,0,0,0,False,view,view)
    for arm,cols in TAIL.items():
        expired()
        stream = raw[[0,*cols]]
        tr = stream[:,:16]
        x,y = values(stream,*units(tr))
        z = (x+y)/2
        add(arm+".mean",x,z,z[:16].max(),np.ones(n,bool),None,None,16,16,False,VIEWS[arm])
        for key,(d,u,fit,loo,bad) in proposals(tr[None],True):
            d,u = float(d[0]),float(u[0])
            _,z,t,use,_ = evaluate(stream,tr,tr,d,u)
            assert int(fit[0])==use[:16].sum()
            add(arm+"."+key,x,z,t[0],use,d,u,int(fit[0]),int(loo[0]),bad[0],VIEWS[arm],
                ORIGINAL[arm] if key=="sym_12" else None)
    save(p+".json",dict(ids=ids,states=states))
    pairs = []
    for name,st in states.items():
        if "." not in name:
            continue
        for base in ("fixed",name.split(".")[0]+".sym_12"):
            old = states[base]
            rec = dict(product=p,arm=name,base=base)
            for k,where in (("micro",tiny),("fp",neg),("tp",pos),("normal_calls",neg),("calls",np.arange(16,n))):
                key = "call" if "calls" in k else "alarm"
                a,b = (np.isin(where,v[key]) for v in (old,st))
                rec.update({k+"_up":(b&~a).sum(),k+"_down":(a&~b).sum()})
            pairs.append(rec)
    return rows,pairs


def aggregate(rows):
    out=[]
    for arm in dict.fromkeys(r["arm"] for r in rows):
        for label,ps in (("all",P),("P1",EXPAND)):
            take = [r for r in rows if r["arm"]==arm and r["product"] in ps]
            assert len(take)==len(ps)
            worst = max(take,key=lambda a:a["rate"])
            entry = dict(cohort=label,arm=arm,worst=worst["product"],max_rate=worst["rate"],
                max_frequency=max(a["frequency"] for a in take),
                max_fpr=max(a["fp"]/a["n_neg"] for a in take),
                min_recall=min(a["micro"]/a["n_micro"] for a in take))
            for k in take[0]:
                if k in ("product","arm","cut","d","u"):
                    continue
                op = np.mean if k in ("rate","frequency","m14") else np.sum
                entry[k] = op([r[k] for r in take])
            entry["patch_per"] = entry["patches"]/entry["n"]
            out.append(entry)
    return out


def main():
    base,q,live,audit = parents()[:4]
    assert read(audit)["quality"]==q and read(audit)["source"]==live
    data,pairs = [],[]
    for p in P:
        rows,paired = product(p,*load(base,q,p))
        data += rows
        pairs += paired
    agg = aggregate(data)
    for r in agg:
        if r["cohort"]=="all" and ("_" not in r["arm"] or r["arm"].endswith("_12")):
            print(r["arm"],*(round(r[k],4) for k in ("m14","micro","fp","calls","normal_calls","max_rate","joint","patch_per")))
    table("products.csv",data)
    table("macro.csv",agg)
    table("paired.csv",pairs)
    dump_metrics([metric("DINO21a","six-dev",r["arm"],"max_rate",r["max_rate"],"fraction","macro.csv")
                  for r in agg if r["cohort"]=="all"])
    save("summary.json",dict(base=base,quality=q,live=live,audit=audit,products=P,tail=TAIL,arms=len(agg)//2,
        candidate="Both in-sample and 16 separate full refits of 15 normals, assessed by a single held-out action per fold. Folds overlap.",
        exposure="trainfit16 and eight extra references only for fitting. Development labels only for measurement.",
        permutation="Exact uniform count permutation within product. Same cut, or independently reassign the fit count and take the new maximum.",
        full="m14 on complete scores. Binary calls reproduce own full score threshold. Full location reported separately."))
if __name__=="__main__":
    main()
