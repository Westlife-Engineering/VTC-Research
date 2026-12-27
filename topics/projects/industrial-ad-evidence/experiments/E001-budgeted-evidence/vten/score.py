"""V10c. Replay D23d without unsealing a threshold. Integrate max of four within-light normals."""
from collections import defaultdict
from itertools import combinations
from math import comb
import numpy as np
from common import expired,parent_file,save
from crossdata.records import samples,CATS,V03,LOCK
from mapfusion.review import calls,POLICY
from scorecard import parents,read,table,dump_metrics,metric
from vten.geometry import GEOMS,BUDGETS


def law(s):
    """Strict comparisons preserve the multiplicities of tied maxima."""
    n = len(s)
    assert 4<=n<=11
    values = np.sort(s)[3:]
    weights = np.array([comb(j,3) for j in range(3,n)])
    np.testing.assert_array_equal(np.repeat(values,weights),np.sort([max(c) for c in combinations(s,4)]))
    return values,weights/comb(n,4)


def per_light(z,indices,labels,tiny):
    x,y,s = [z[k][16:][indices] for k in ("x","y","s")]
    good = ~labels
    levels,mass = law(s[good])
    cuts = np.r_[z["s"][:16].max(),levels]
    actions = {mode:calls(x,cuts,np.arange(len(s)),mode) for mode in POLICY}
    alert = s>cuts[:,None]
    needed = actions["need"][1]
    assert np.array_equal(np.where(needed,(x+y)/2,x)>cuts[:,None],alert)
    assert np.array_equal(alert[0],z["flag"][16:][indices])
    assert np.array_equal(needed[0],z["need"][16:][indices])
    assert (actions["positive"][0]>=alert).all()
    np.testing.assert_allclose(actions["uniform"][1].sum(1),actions["positive"][1].sum(1))
    diff = s[:,None]-s[good]
    auc = ((diff>0)+.5*(diff==0)).mean(1)
    state = {}
    for mode,(use,charged) in actions.items():
        state[mode] = dict(calls=charged[0].sum(),neg_calls=charged[0,good].sum(),
                           m4_ncall=(mass@charged[1:]).sum(),m4_neg=(mass@charged[1:,good]).sum())
    return alert,actions,mass,auc,state


def reports(covered,pixels,names):
    # Threshold each offset on each mask first. The 15 wrong offsets are then averaged.
    base = np.stack([covered>0,2*covered>=np.maximum(1,pixels[:,None]),
                     covered/np.maximum(1,pixels[:,None])],axis=2)
    out = {k:base[:,names.index(k)] for k in ("first","high","shape25","shape50")}
    for key in ("shape25","shape50"):
        where = [i for i,k in enumerate(names) if k.startswith(key+".q")]
        assert len(where)==15
        out[key+"_off"] = base[:,where].mean(1)
    return out


def single(state,truth,labels,tiny,meta,regular):
    alert,actions,mass,auc,cost = state
    normal = ~labels
    def mix(mode,report):
        w = actions[mode][0][:,:,None]
        return truth["first"]+w*(truth[report]-truth["first"])
    baseline = mix("need","high")[:,:,0]
    for report in list(truth)[1:]:
        for mode in POLICY:
            if mode=="never" and report!="high":
                continue
            used = actions[mode][1]
            hit,major,capture = mix(mode,report).transpose(2,0,1)
            joint = alert*hit
            half = alert*major
            if mode=="positive":
                np.testing.assert_allclose(joint,alert*truth[report][:,0],rtol=0,atol=1e-14)
            # Relative to deterministic need/high, gains and losses remain exact for mixtures.
            delta = joint-alert*baseline
            for subset,pos in (("tiny",tiny),("all",labels)):
                d = dict(**meta,mode=mode,report=report,subset=subset)
                d.update(n=pos.sum(),normals=normal.sum(),fp=alert[0,normal].sum(),
                         auc=auc[pos].mean(),**cost[mode])
                events = dict(tp=alert,hit=hit,major=major,coverage=capture,joint=joint,
                              half=half,capture=alert*capture,up=np.maximum(delta,0),down=np.maximum(-delta,0))
                for key,val in events.items():
                    d[key] = val[0,pos].sum()
                    d["m4_"+key] = mass@val[1:,pos].mean(axis=1)
                if mode!="uniform" and not report.endswith("_off"):
                    v = np.stack([alert[0,normal],used[0,normal]],axis=1)
                    u = np.stack([event[0,pos] for event in (alert,used,hit,joint,half)],axis=1)
                    event = np.r_[v.ravel(),u.ravel()]
                    key = (report,mode,subset)
                    if meta["light"]=="regular":
                        regular[key] = event
                    else:
                        change = event-regular[key]
                        for prefix,sign in (("gain",1),("loss",-1)):
                            n = v.size
                            counts = np.r_[(sign*change[:n]>0).reshape(v.shape).sum(0),
                                           (sign*change[n:]>0).reshape(u.shape).sum(0)]
                            cols = ("fp","normal_call","tp","call","hit","joint","half")
                            d.update({f"{prefix}_{name}":k for name,k in zip(cols,counts,strict=True)})
                yield d


def evaluate(p,src,job,info):
    _,rows = samples(p)
    dev = rows[16:]
    assert read(src,p+".json")["ids"]==[r["id"] for r in rows]
    assert read(job,p+".json")["ids"]==[r["id"] for r in dev]
    with np.load(parent_file(job,p+".npz")) as pay:
        cover,pixels = pay["cover"],pay["pixels"]
    labels = np.array([r["label"] for r in dev],bool)
    tiny = np.array([r["tiny"] for r in dev],bool)
    assert np.array_equal(labels,pixels>0) and not (tiny&~labels).any()
    lights = sorted({r["source_lighting"] for r in dev},key=lambda l:(l!="regular",l))
    ix = {l:np.array(sorted((i for i,r in enumerate(dev) if r["source_lighting"]==l),
                            key=lambda i:dev[i]["group"])) for l in lights}
    def signature(l):
        return [(dev[j]["group"],labels[j],tiny[j]) for j in ix[l]]
    assert all(signature(l)==signature("regular") for l in lights)
    for s,(low,high) in enumerate(info["scales"]):
        with np.load(parent_file(src,f"{p}.{low}.npz")) as z:
            states = {l:per_light(z,i,labels[i],tiny[i]) for l,i in ix.items()}
        for g,geom in enumerate(GEOMS):
            for a,area in enumerate(BUDGETS):
                regular = {}
                for l,i in ix.items():
                    expired()
                    truth = reports(cover[g,s,i,:,a],pixels[i],info["outputs"])
                    meta = dict(product=p,light=l,low=low,high=high,geom=geom,area=area)
                    yield from single(states[l],truth,labels[i],tiny[i],meta,regular)


KEY = ("low","high","geom","area","subset","report","mode","condition")


def groups(rows,cols):
    out = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in cols)].append(r)
    return out


def summarize(rows):
    product,macro = [],[]
    for r in rows:
        r["condition"] = "regular" if r["light"]=="regular" else "shifted"
    for vals,block in groups(rows,(*KEY,"product")).items():
        fixed = dict(zip((*KEY,"product"),vals,strict=True))
        assert len(block)==(1 if fixed["condition"]=="regular" else (6 if fixed["product"]=="vial" else 5))
        cols = [k for k in block[0] if k not in fixed and k!="light"]
        avg = np.asarray([[r[k] for k in cols] for r in block],float).mean(0)
        product.append({**fixed,**dict(zip(cols,avg,strict=True))})
    for vals,block in groups(product,KEY).items():
        d = dict(zip(KEY,vals,strict=True))
        assert [r["product"] for r in block]==list(CATS)
        for k in block[0]:
            if k in d or k=="product":
                continue
            rate = k=="auc" or (k.startswith("m4_") and k not in ("m4_ncall","m4_neg"))
            d[k] = (np.mean if rate else np.sum)([r[k] for r in block])
        assert d["n"]==(35 if d["subset"]=="tiny" else 60) and d["normals"]==27
        macro.append(d)
    return product,macro


def comparisons(product):
    idx = groups(product,KEY)
    for vals,block in idx.items():
        d = dict(zip(KEY,vals,strict=True))
        if d["mode"] not in ("positive","all","need") or d["report"].endswith("_off"):
            continue
        base = {"need_high":("need","high")}
        if d["mode"]=="positive":
            base.update(same_cost=("uniform",d["report"]),need=("need",d["report"]))
        if d["report"]!="high":
            base.update(misalign=(d["mode"],d["report"]+"_off"),high=(d["mode"],"high"))
        for name,(mode,report) in base.items():
            other = dict(d,mode=mode,report=report)
            ref = idx[tuple(other[k] for k in KEY)]
            if d==other:
                continue
            out = dict(**d,versus=name)
            for k in ("joint","hit","half","m4_joint","m4_half"):
                v = np.asarray([a[k]-b[k] for a,b in zip(block,ref,strict=True)])
                out[k] = np.mean(v) if k.startswith("m4") else np.sum(v)
                if k in ("joint","m4_joint"):
                    out[k+"_better"] = (v>1.e-12).sum()
                    out[k+"_worse"] = (v< -1.e-12).sum()
                    factor = 3 if k.startswith("m4") else 1
                    out[k+"_loo_lo"] = (v.sum()-v.max())/factor
                    out[k+"_loo_hi"] = (v.sum()-v.min())/factor
                    for p,val in zip(CATS,v,strict=True):
                        out[k+"_"+p] = val
            yield out


def main():
    src,job,v03,d23 = parents()[:4]
    info = read(job)
    assert v03==V03 and info["manifest"]==LOCK and info["source"]==src and read(src)["review"]==d23
    assert tuple(info["geometry"])==GEOMS and tuple(info["budget"])==BUDGETS
    lights = [r for p in CATS for r in evaluate(p,src,job,info)]
    product,macro = summarize(lights)
    comp = list(comparisons(product))
    table("lights.csv",lights)
    table("products.csv",product)
    table("macro.csv",macro)
    table("contrasts.csv",comp)
    keep = lambda r:r["geom"]=="native" and r["area"]==2048
    table("main.csv",[r for r in macro if keep(r)])
    table("fixed_products.csv",[r for r in product if keep(r) and r["mode"] in ("need","positive","all")])
    table("fixed_contrasts.csv",[r for r in comp if keep(r)])
    table("fixed_lights.csv",[r for r in lights if keep(r) and r["mode"]=="positive" and
                             r["report"] in ("shape25","shape50","high")])
    dump_metrics([metric("V10c",r["condition"],".".join(str(r[k]) for k in KEY),
                         "m4_joint",r["m4_joint"],"ratio","macro.csv") for r in macro if keep(r)])
    save("summary.json",dict(source=src,masks=job,review=d23,rows=len(lights),arms=len(macro),
         manifest=LOCK,reference="up and down relative to need with high-only report",
         lighting="gain or loss of shifted relative to regular matched scenes. Fixed deterministic only.",
         rule="Sum per-scene counts. Average shifted lights within product. AUROC and m4 ratios macro by product.",
         m4="Within product and lighting, integrate all four-normal maxima and recompute gate and uniform rate.",
         contrasts="same_cost positive minus uniform, misalign aligned minus shifted positions, high same-mode fine"))


if __name__=="__main__":
    main()
