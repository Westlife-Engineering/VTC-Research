"""DINO14b. Cross the means, scales and final development cut. Never read a new query."""
from itertools import permutations, product

import numpy as np

from common import OUT, auc, expired, parent_file, save
from evidence.policy import standard
from evidence.verify import groups
from scale.score import alerts
from scorecard import parents, read, table, metric, dump_metrics
from smalltower.pairs import formula, gate, online
from stability.repeat import P, PRODUCTS, original

VIEWS = ("280.12","784.12","784.far","336.12","280.11","588.11","588.12")
ARMS = {"g2":(0,1), "far":(0,2), "first":(0,), "last":(1,), "lastfar":(2,),
        "pair336":(0,3),"pair588":(4,0,5,6)}
ROUTES = ("g2","far")
MAIN = ("TTT","TTF","FFT","FFF")
CONFIG = tuple(map("".join,product("TF",repeat=3)))
COUNTS = "n n_tiny n_neg micro tp fp calls normal_calls tiny_calls expensive patch_queries win tie".split()
RATE = "m14 auc_all tiny_auc".split()
PAIRS = (("g2","far"),("first","g2"),("last","g2"),("lastfar","far"),
         ("pair336","g2"),("pair336","far"),("pair588","g2"),("pair588","far"))


def load(p,info,old4,old9,old11):
    rows,h,g,ref = groups(p)
    fit = original(p)
    ids = [r["id"] for r in rows+h]
    ctrl = read(old4,p+".json")
    fixed = read(old11,p+".json")
    baseline = read(info["curve"],p+".json")
    f = info["index"][p]
    assert ids==baseline["ids"]==ctrl["ids"]==fixed["ids"]==read(old9,p+".json")["ids"]
    assert f["refs"]==[r["id"] for r in ref] and f["fit"]==[r["id"] for r in fit]
    with np.load(parent_file(info["peaks"],p+".npz"),allow_pickle=False) as z:
        far = z["784.far32.score"]
    def get(view):
        s,layer = view.split(".")
        v = far if layer=="far" else baseline["scores"][f"{s}.half.b{layer}.global.cell2"]
        return np.r_[v,f["scores"][view]]
    raw = np.stack([get(v) for v in VIEWS])
    assert raw.shape==(7,len(ids)+16) and np.isfinite(raw).all()
    g.update(tidx=g["pos"][g["tiny"][g["pos"]]],dev=np.arange(16,len(rows)),n=len(rows),
        pools={"T":np.arange(16),"F":np.arange(len(ids),len(ids)+16)})
    prior = {"first":fixed["scores"]["s280.b12"],"last":fixed["scores"]["s784.b12"],
             "lastfar":standard(far),"pair336":fixed["scores"]["s280_336.b12"],
             "pair588":fixed["scores"]["s280_588.b11_12"]}
    assert np.array_equal(prior["first"],ctrl["z"]["D280"])
    assert np.array_equal(prior["last"],ctrl["z"]["D784"])
    calls = {}
    with np.load(parent_file(old9,p+".npz"),allow_pickle=False) as old:
        for key,arm in (("g2","g2_g2"),("far","g2_far32")):
            prior[key] = old[arm+".score"]
            calls[key] = old[arm+".call"]
    assert np.array_equal(prior["g2"],ctrl["plans"]["D280.D784.r15"]["score"])
    assert np.flatnonzero(calls["g2"]).tolist()==ctrl["plans"]["D280.D784.r15"]["call"]
    return rows+h+fit,g,raw,prior,calls


def normalize(raw,mu_ids,sd_ids):
    m = np.take(raw,mu_ids,axis=1).mean(1)
    s = np.take(raw,sd_ids,axis=1).std(1)
    assert s.min()>1.e-8
    return (raw-m[:,None])/s[:,None],m,s


def classify(arm,z,cap,g):
    reads = z[list(ARMS[arm])]
    if arm in ROUTES:
        x,y = reads
        score = formula(x,y,"r15")
    else:
        score = reads.mean(0)
    top = cap[score[cap].argmax()]
    cut = score[top]
    if arm in ROUTES:
        flag,call = online(x,y,cut,"r15")
    else:
        flag = score>cut
        call = np.full(len(score),arm.startswith("pair"),bool)
    assert np.array_equal(flag,score>cut)
    tp,neg,tiny,dev = g["pos"],g["neg"],g["tidx"],g["dev"]
    beats = score[tiny,None]>score[neg]
    ncall = int(call[dev].sum())
    high = len(dev) if arm in ("last","lastfar") else (ncall if arm in ROUTES else 0)
    patches = len(dev)*((784 if arm in ("last","lastfar") else 280)//14)**2
    patches += ncall*({"pair336":24,"pair588":42}.get(arm,56))**2
    match = score[g["ix"]]-score[g["n"]:-16]
    row = dict(n=len(dev),n_tiny=len(tiny),n_neg=len(neg),tp=int(flag[tp].sum()),fp=int(flag[neg].sum()),
        micro=int(flag[tiny].sum()),calls=ncall,tiny_calls=int(call[tiny].sum()),normal_calls=int(call[neg].sum()),
        expensive=high,patch_queries=patches,m14=float(alerts(beats,14).mean()),
        tiny_auc=float((beats+.5*(score[tiny,None]==score[neg])).mean()),
        auc_all=auc(score[dev],np.isin(dev,tp)),win=int((match>0).sum()),tie=int((match==0).sum()))
    return row,dict(score=score,flag=flag,call=call,beats=beats,top=top,cut=cut)


def delta(a,b,g):
    left,u = a
    right,v = b
    d = {k:right[k]-left[k] for k in COUNTS+RATE}
    for key,mode,ix in (("micro","flag","tidx"),("fp","flag","neg"),("tp","flag","pos"),
                        ("calls","call","dev"),("tiny_calls","call","tidx"),("normal_calls","call","neg")):
        x,y = u[mode][g[ix]],v[mode][g[ix]]
        d[key+"_up"],d[key+"_down"] = int((y&~x).sum()),int((x&~y).sum())
        assert d[key+"_up"]-d[key+"_down"]==d[key]
    return d


def attribution(arm,base):
    parts = {k:dict.fromkeys(COUNTS+RATE,0.) for k in ("mean","std","cut")}
    for path in permutations(range(3)):
        now = "TTT"
        for j in path:
            alt = now[:j]+"F"+now[j+1:]
            panel = parts[("mean","std","cut")[j]]
            for k in panel:
                panel[k] += (base[alt,arm][0][k]-base[now,arm][0][k])/6
            now = alt
    for k in COUNTS+RATE:
        total = sum(q[k] for q in parts.values())
        assert abs(total-base["FFF",arm][0][k]+base["TTT",arm][0][k])<1.e-7
    return parts


def aggregate(rows,fields):
    out = []
    for label,ps in (("all",P),("P0",PRODUCTS),("P1",P[2:])):
        for key in dict.fromkeys(tuple(r[k] for k in fields) for r in rows):
            block = [r for r in rows if tuple(r[k] for k in fields)==key and r["product"] in ps]
            assert len(block)==len(ps) and set(r["product"] for r in block)==set(ps)
            d = dict(zip(fields,key),cohort=label)
            for k in block[0]:
                if k in RATE:
                    x = [r[k] for r in block]
                    d[k] = np.mean(x)
                    leave = (sum(x)-np.array(x))/(len(ps)-1)
                    d[k+"_lo"],d[k+"_hi"] = leave.min(),leave.max()
                if k in COUNTS or k.endswith(("_up","_down")):
                    d[k] = sum(r[k] for r in block)
            out.append(d)
    return out


def main():
    job,old4,old9,old11 = parents()
    info = read(job)
    assert read(old4)["curves"]==info["curve"]==read(old11)["curves"]
    products,paired,attrib,deletion,stats,checks = [],[],[],[],[],[]
    for p in P:
        expired()
        rows,g,raw,prior,actions = load(p,info,old4,old9,old11)
        pools = g["pools"]
        ids = [r["id"] for r in rows]
        out = {"raw":raw}
        base = {}
        count = len(ids)-16
        for cfg in CONFIG:
            z,m,s = normalize(raw,pools[cfg[0]],pools[cfg[1]])
            if len(set(cfg))==1:
                for j,k in enumerate(VIEWS):
                    stats.append(dict(product=p,source=cfg[0],view=k,mean=m[j],std=s[j]))
            for arm in ARMS:
                item,state = classify(arm,z,pools[cfg[-1]],g)
                base[cfg,arm] = item,state
                if cfg=="TTT":
                    assert np.array_equal(prior[arm],state["score"][:count])
                    assert np.array_equal(np.asarray(prior[arm])>max(prior[arm][:16]),state["flag"][:count])
                    if arm in ROUTES:
                        assert np.array_equal(actions[arm],state["call"][:count])
                    checks.append(dict(product=p,arm=arm,scores=count,alarms=count,
                                       calls=count if arm in ROUTES else 0))
                for k in ("score","flag","call"):
                    out[".".join((cfg,arm,k))]=state[k]
                top = state["top"]
                products.append(dict(product=p,config=cfg,arm=arm,**item,cut=state["cut"],top=int(top-pools[cfg[2]][0]),
                    top_id=ids[top],gap=state["cut"]-np.partition(state["score"][pools[cfg[2]]],-2)[-2]))
        for cfg in MAIN:
            for a,b in PAIRS:
                paired.append(dict(product=p,event="arms",first=a,second=b,fixed=cfg,**delta(base[cfg,a],base[cfg,b],g)))
            for arm in ARMS:
                for alt in MAIN:
                    if (cfg,alt) in (("TTT","TTF"),("TTT","FFT"),("TTT","FFF"),("TTF","FFF"),
                                     ("FFT","FFF"),("TTF","FFT")):
                        paired.append(dict(product=p,event="pool",first=cfg,second=alt,fixed=arm,
                                           **delta(base[cfg,arm],base[alt,arm],g)))
        for arm in ARMS:
            for k,v in attribution(arm,base).items():
                attrib.append(dict(product=p,arm=arm,factor=k,**v))
        for cfg in MAIN:
            for role in ("standard","cut","joint"):
                if role=="joint" and cfg[0]!=cfg[2]:
                    continue
                for j in range(16):
                    norm = pools[cfg[0]]
                    subset = pools[cfg[2]]
                    src = norm if role=="standard" else subset
                    if role!="cut":
                        norm = np.delete(norm,j)
                    if role!="standard":
                        subset = np.delete(subset,j)
                    z,_,_ = normalize(raw,norm,norm)
                    for arm in ARMS:
                        old = base[cfg,arm]
                        new = classify(arm,z,subset,g)
                        change = delta(old,new,g)
                        deletion.append(dict(product=p,arm=arm,config=cfg,role=role,idx=j,id=ids[src[j]],
                                is_top=int(src[j]==old[1]["top"]),**change))
        np.savez_compressed(OUT/(p+".npz"),**out)
        save(p+".json",dict(ids=ids,rows=g["n"],views=VIEWS,roles=[r["role"] for r in rows],
             raw="trainfit, public development, G02 matched controls, original fit"))
        print(p,len(checks),flush=True)
    macro = aggregate(products,["arm","config"])
    effects = aggregate(paired,["event","first","second","fixed"])
    impact = aggregate(attrib,["arm","factor"])
    for name,rows in (("macro",macro),("products",products),("effects",effects),("pairs",paired),("attribution",impact),
                 ("contributions",attrib),("deletion",deletion),("checks",checks),("stats",stats)):
        table(name+".csv",rows)
    for r in macro:
        if r["cohort"]=="all" and r["config"] in MAIN:
            print(r["config"],r["arm"],*(round(r[k],4) for k in ("m14","micro","fp","calls","tp")))
    dump_metrics([metric("DINO14b","six-dev",r["config"]+"."+r["arm"],"m14",r["m14"],"fraction","macro.csv")
                  for r in macro if r["cohort"]=="all" and r["config"] in MAIN])
    save("summary.json",dict(parents=parents(),configs=CONFIG,arms=ARMS,views=VIEWS,nchecks=len(checks),
        checks={k:sum(q[k] for q in checks) for k in ("scores","alarms","calls")},
        calls="Second encoder invocation at L2 input only. A single 784 view is expensive but has no second read.",
        patches="Total query-side patch rows, no class token. Shared blocks use a single pass per resolution.",
        exposure="Exploration. Last letter selects the maximum pool. First two letters select mean and standard deviation."))


if __name__=="__main__":
    main()
