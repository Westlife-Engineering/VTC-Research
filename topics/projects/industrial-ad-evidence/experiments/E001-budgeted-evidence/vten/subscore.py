"""V11b. Same alarms as V10c. Move only the first report and audit every zero-offset cell."""
import csv
import numpy as np
from common import expired,parent_file,save
from crossdata.records import CATS,V03,LOCK,samples
from scorecard import parents,read,table,dump_metrics,metric
from vten.score import per_light,groups


def cell(meta,alert,mass,active,events,who,ref):
    val,npx = events
    low = val["zero"]
    early = alert & ~active
    query = alert & active
    def eventcount(v):
        return v[0].sum()
    def emit(move,mode,report,v,baseline):
        f = v/npx
        delta = (v[0]-baseline[0])/npx
        out = dict(**meta,move=move,mode=mode,report=report,n=len(npx),tp=eventcount(alert),
                   early=eventcount(early),queried=eventcount(query),calls=who[mode]["calls"],
                   rise=(delta>0).sum(),drop=(delta<0).sum(),worst=delta.min(),best=delta.max())
        for key,e in (("hit",v>0),("major",2*v>=npx),("coverage",f)):
            out[key] = eventcount(e)
            for prefix,gate in (("e_",early),("q_",query),("t_",alert)):
                out[prefix+key] = eventcount(gate*e)
            out["m4_"+key] = mass@(alert[1:]*e[1:]).mean(1)
        if move=="zero":
            old = ref[mode,report]
            for key,orig in (("hit","hit"),("t_hit","joint"),("major","major"),("t_major","half"),
                    ("tp","tp"),("coverage","coverage"),("t_coverage","capture"),
                    ("m4_hit","m4_joint"),("m4_major","m4_half"),("m4_coverage","m4_capture"),("calls","calls")):
                assert abs(float(old[orig])-out[key])<1e-10
        return out
    for loc in ("high","shape50"):
        high = val[loc]
        baseline = np.where(active,high,low)
        use = np.where(active|early,high,low)
        yield emit("zero","positive",loc,use,baseline)
        for key,u in val.items():
            if key in ("high","shape50"):
                continue
            if loc=="high":
                yield emit(key,"never",loc,u,low)
            yield emit(key,"need",loc,np.where(active,high,u),baseline)


def evaluate(p,info,job,truth):
    _,rows = samples(p)
    dev = rows[16:]
    assert read(info["original"],p+".json")["ids"]==[r["id"] for r in dev]
    with np.load(parent_file(job,p+".npz")) as a:
        adjusted,idx = a["cover"],a["idx"]
    prior = read(info["original"])
    with np.load(parent_file(info["original"],p+".npz")) as a:
        orig,pixels = a["cover"],a["pixels"]
    labels,tiny = (np.array([r[k] for r in dev],bool) for k in ("label","tiny"))
    np.testing.assert_array_equal(np.flatnonzero(tiny),idx)
    lights = sorted({r["source_lighting"] for r in dev})
    slices = {l:np.array([i for i,r in enumerate(dev) if r["source_lighting"]==l]) for l in lights}
    for s,(low,high) in enumerate(info["scales"]):
        with np.load(parent_file(info["source"],f"{p}.{low}.npz")) as z:
            plans = {l:per_light(z,i,labels[i],tiny[i]) for l,i in slices.items()}
        for l,i in slices.items():
            expired()
            alert,actions,mass,_,cost = plans[l]
            sub = tiny[i]
            pos,active = alert[:,sub],actions["need"][1][:,sub].astype(bool)
            j = i[sub]
            ix = np.searchsorted(idx,j)
            assert np.array_equal(idx[ix],j)
            for g,geom in enumerate(info["geometry"]):
                for b,area in enumerate(info["budget"]):
                    meta = dict(product=p,low=low,high=high,light=l,condition="regular" if l=="regular" else "shifted",
                                geom=geom,area=area)
                    val = {k:np.broadcast_to(adjusted[g,s,ix,u,b],pos.shape)
                           for u,k in enumerate(info["keys"])}
                    for k in ("high","shape50"):
                        val[k] = orig[g,s,j,prior["outputs"].index(k),b]
                    ref = truth[p,l,str(low),geom,str(area)]
                    yield from cell(meta,pos,mass,active,(val,pixels[j]),cost,ref)


KEY = ("low","high","condition","geom","area","report","mode","move")


def summarize(rows):
    by,totals = [],[]
    for key,block in groups(rows,(*KEY,"product")).items():
        fixed = dict(zip((*KEY,"product"),key,strict=True))
        cols = [k for k in block[0] if k!="light" and k not in fixed]
        avg = np.asarray([[v[k] for k in cols] for v in block]).mean(0)
        d = {**fixed,**dict(zip(cols,avg,strict=True))}
        d.update(worst=min(v["worst"] for v in block),best=max(v["best"] for v in block))
        by.append(d)
    for key,block in groups(by,KEY).items():
        assert [r["product"] for r in block]==list(CATS)
        d = dict(zip(KEY,key,strict=True))
        for k in block[0]:
            if k not in d and k!="product":
                fn = {"best":max,"worst":min}.get(k,np.mean if k.startswith("m4_") else np.sum)
                d[k] = fn([r[k] for r in block])
        assert d["n"]==35 and d["tp"]>0
        d.update(macro=np.mean([r["coverage"]/r["n"] for r in block]))
        totals.append(d)
    for r in by+totals:
        r.update(geometry=r["coverage"]/r["n"],conditional=r["t_coverage"]/r["tp"] if r["tp"] else None,
                 joint=r["t_coverage"]/r["n"],stop=r["e_coverage"]/r["early"] if r["early"] else None)
    return by,totals


def compare(by):
    index = groups(by,KEY)
    for key,block in index.items():
        d = dict(zip(KEY,key,strict=True))
        if d["move"]!="median":
            continue
        refs = [(name,d["mode"]) for name in ("zero","median_away","warm")]
        if d["mode"]=="need":
            refs.append(("zero","positive"))
        for base,mode in refs:
            target = dict(d,move=base,mode=mode)
            others = index[tuple(target[k] for k in KEY)]
            out = dict(**d,versus=base if mode==d["mode"] else "positive")
            for k,den in (("coverage","n"),("t_coverage","tp"),("t_major","n"),("m4_coverage",None)):
                a = np.array([r[k] for r in block])-np.array([r[k] for r in others])
                b = np.array([r[den] for r in block]) if den else np.ones(len(block))
                assert (b.sum()-b>0).all()
                loo = (a.sum()-a)/(b.sum()-b)
                out.update({k:a.sum()/b.sum(),k+"_better":(a>1e-12).sum(),k+"_worse":(a< -1e-12).sum(),
                            k+"_lo":loo.min(),k+"_hi":loo.max()})
                for p,v in zip(CATS,loo,strict=True):
                    out[k+"_omit_"+p] = v
            yield out


def main():
    job,score,manifest = parents()[:3]
    info = read(job)
    assert manifest==V03 and info["manifest"]==LOCK and read(score)["masks"]==info["original"]
    truth = {}
    for r in csv.DictReader(parent_file(score,"lights.csv").open()):
        if r["subset"]=="tiny":
            key = tuple(r[k] for k in ("product","light","low","geom","area"))
            truth.setdefault(key,{})[r["mode"],r["report"]] = r
    lights = [r for p in CATS for r in evaluate(p,info,job,truth)]
    products,totals = summarize(lights)
    comparisons = list(compare(products))
    table("lights.csv",lights)
    table("products.csv",products)
    table("totals.csv",totals)
    table("comparisons.csv",comparisons)
    for filename,rows in (("V11-main",totals),("V11-by",products),("V11-loo",comparisons)):
        table(filename+".csv",[r for r in rows if r["area"]==2048 and r["geom"]=="native"])
    dump_metrics([metric("V11b",r["condition"],".".join(str(r[k]) for k in KEY),"m4_coverage",
                 r["m4_coverage"],"ratio","totals.csv") for r in totals if r["area"]==2048 and r["geom"]=="native"])
    save("summary.json",dict(source=job,previous=score,products=CATS,light_rows=len(lights),arms=len(totals),
         zero_checks=sum(r["move"]=="zero" for r in lights),manifest=LOCK,
         notation="geometry = total coverage / n, conditional = on alarms, joint = coverage times alarm / n",
         prefix="e_ early alerts, q_ upgraded alerts, t_ all alerts. m4_ macro and joint. stop per early alert.",
         change="rise/drop vs zero (positive vs need zero), worst and best are extreme delta across light-frames.",
         comparisons="median minus reference. pooled coverage/n, t_coverage/tp, t_major/n, m4 product macro"))


if __name__=="__main__":
    main()
