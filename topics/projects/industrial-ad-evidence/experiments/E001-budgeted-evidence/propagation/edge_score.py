"""DINO24b. Quantify an effect outside the original two early cells."""
import csv
from collections import defaultdict
import numpy as np
from scipy.ndimage import label

from common import parent_file,expired,save,sha
from contrast.score import P
from evidence.verify import mask_pixels
from propagation.audit import load,support,measure,value
from propagation.swap import EARLY,G,TAPS,regions,distances,top,ARMS as ORIGINAL
from propagation.send import ARMS,FULL,LAST
from scorecard import parents,read,table


def component(row,s,t):
    if row["role"]!="dev" or not row["label"]:
        return "na"
    y,x = mask_pixels(row["mask_path"],row["mask_sha256"])
    image = np.zeros((1024,1024),bool)
    image[y,x] = True
    codes,_ = label(image,structure=np.ones((3,3),int))
    ids = codes[y,x]
    grid = (2*y+1)*G//2048*G+(2*x+1)*G//2048
    a = set(ids[np.isin(grid,s)])
    b = set(ids[np.isin(grid,t)])
    if a and b:
        return "shared" if a&b else "distinct"
    return "early" if a else "late" if b else "miss"


def collect(run):
    cfg = read(run)
    p = cfg["product"]
    rows,h,refs,masks,hidden = support(p)
    old,prior,past = load(cfg["prior"],rows+h,refs)
    cut = max(value(m.max(1)) for m in old[:16,TAPS.index(12)])
    events = list(csv.DictReader(parent_file(run,"details.csv").open()))
    maps = np.load(parent_file(run,"maps.npy"),allow_pickle=False)
    assert len(maps)==len(events)==cfg["n"]
    counter = 0
    out = []
    for i,row in enumerate((rows+h)[16:]):
        expired()
        uid = row["id"]
        category = "hidden" if row["role"]=="hidden" else ("visible" if uid in hidden else
                           "positive" if row["label"] else "normal")
        u = old[16+i,TAPS.index(12)]
        t = top(u.max(1))
        d = distances(t)
        for j,k in enumerate(EARLY):
            early = old[16+i,TAPS.index(k)].max(1)
            spots = regions(early,u.max(1),uid)
            s = spots["peak"]
            if set(s)&set(t):
                continue
            exact = int(np.array_equal(d[s],d[spots["radius"]]))
            mind = int(min(d[s]))
            comp = component(row,s,t)
            group = dict(id=uid,depth=k,product=p,kind=category,part=comp,dist=mind,exact=exact,
                         tiny=int(bool(row.get("tiny"))),partner=hidden.get(uid,""))
            results = defaultdict(dict)
            for arm in ARMS:
                zone = spots[arm]
                a = ORIGINAL.index(arm)
                w = measure(u,past[i,j,a],zone,t,cut)
                results["swap"][arm] = w
                for mode in (FULL if k==9 else LAST):
                    v = maps[counter]
                    info = events[counter]
                    counter += 1
                    assert (info["id"],int(info["depth"]),info["arm"],info["mode"])==(uid,k,arm,mode)
                    assert info["sha256"]==sha(v.tobytes())
                    assert int(info["donor"])==int(prior[(i*2+j)*len(ORIGINAL)+a]["donor"])
                    assert np.array_equal(v[zone],u[zone])
                    event = measure(u,v,zone,t,cut)
                    if k==11 and mode=="send":
                        assert event["fixed"]==w["fixed"] and event["moved"]==w["outside"]
                    if mode=="direct":
                        assert event["spread"]==0
                    event.update(raw=float(info["raw_norm"]),matched=float(info["matched_norm"]))
                    results[mode][arm] = event
            for mode,z in results.items():
                a,b = z["peak"],z["radius"]
                if mode!="swap":
                    assert a["matched"]==b["matched"] and a["matched"]<=min(a["raw"],b["raw"])+1.e-6
                r = dict(**group,mode=mode,z=a["z"],a_fixed=a["fixed"],b_fixed=b["fixed"],
                         a_moved=a["moved"],b_moved=b["moved"],a_down=a["alert_down"],a_up=a["alert_up"],
                         b_down=b["alert_down"],b_up=b["alert_up"],peak_strength=a.get("raw",0),
                         control_strength=b.get("raw",0),scaled=a.get("matched",0))
                for key in ("fixed","patch","centered","spread","full","outer_only","mean_abs"):
                    r[key] = a[key]-b[key]
                out.append(r)
    assert counter==len(events)
    return out


def splits(r):
    yield "all"
    yield r["kind"]
    if r["kind"] in ("visible","positive"):
        yield "labelled"
        if r["tiny"]:
            yield "tiny"
        yield r["part"]
    if r["part"]!="shared":
        yield "not_shared"
    if r["exact"]:
        yield "equal_distance"


def summarize(z):
    x = np.asarray([r["fixed"] for r in z])
    ix = np.argmax(abs(x))
    result = dict(n=len(z),positive=int((x>0).sum()),median=np.median(x),
        q10=np.percentile(x,10),q90=np.percentile(x,90),
        drop_one=np.mean(np.delete(x,ix)) if len(x)>1 else "",
        extreme=x[ix])
    for k in ("a_fixed","b_fixed","fixed","patch","centered","spread","full","outer_only","mean_abs",
              "peak_strength","control_strength","scaled"):
        result[k] = np.mean([r[k] for r in z])
    for k in ("a_down","a_up","b_down","b_up","exact"):
        result[k] = sum(r[k] for r in z)
    return result


def summarize_runs(rows):
    pools = defaultdict(list)
    for r in rows:
        ranges = ["all","adjacent" if r["dist"]<=2 else "far"]
        if r["dist"]<=2:
            ranges.append("side" if r["dist"]==1 else "corner")
        for subset in splits(r):
            for span in ranges:
                pools[r["depth"],r["mode"],subset,span,"all"].append(r)
                if subset in ("all","shared","not_shared") and span in ("adjacent","far"):
                    pools[r["depth"],r["mode"],subset,span,r["product"]].append(r)
    for (k,m,s,d,p),z in pools.items():
        yield dict(depth=k,mode=m,subset=s,span=d,product=p,**summarize(z))


def paired(rows):
    allrows = {(r["id"],r["depth"],r["mode"]):r for r in rows}
    pools = defaultdict(list)
    for r in rows:
        b = allrows.get((r["partner"],r["depth"],r["mode"]))
        if b:
            assert b["kind"]=="hidden" and b["product"]==r["product"]
            pools[r["depth"],r["mode"],"all"].append((r,b))
            if max(r["dist"],b["dist"])<=2:
                pools[r["depth"],r["mode"],"adjacent"].append((r,b))
    for (k,m,d),z in pools.items():
        out = dict(depth=k,mode=m,span=d,n=len(z))
        for key in ("fixed","a_fixed","b_fixed","centered"):
            y = [a[key]-b[key] for a,b in z]
            out[key] = np.mean(y)
            out[key+"_median"] = np.median(y)
        for key in ("z","a_moved","b_moved"):
            out[key] = sum(a[key]>b[key] for a,b in z)
        yield out


def main():
    ids = parents()[:6]
    assert {read(r)["product"] for r in ids}==set(P)
    runs = sum((collect(r) for r in ids),[])
    assert len(runs)==235*(1+len(FULL))+162*(1+len(LAST))
    table("events.csv",runs)
    totals = list(summarize_runs(runs))
    table("strata.csv",totals)
    table("effects.csv",[r for r in totals if r["product"]=="all" and
                    r["span"] in ("all","adjacent","far") and r["subset"] in ("all","shared","not_shared")])
    table("detail.csv",[r for r in totals if r["mode"]=="matched" and r["product"]=="all"])
    table("byproduct.csv",[r for r in totals if r["product"]!="all" and
                         r["mode"] in ("send","matched") and r["subset"]=="all"])
    table("g02.csv",list(paired(runs)))
    checks = []
    for half in EARLY:
        for mode in ("send","matched"):
            z = [r for r in runs if r["mode"]==mode and r["depth"]==half and r["dist"]<=2]
            for p in P:
                vals = [r for r in z if r["product"]!=p]
                checks.append(dict(depth=half,mode=mode,omit=p,**summarize(vals)))
    table("omit.csv",checks)
    save("summary.json",dict(runs=ids,events=len(runs),n={k:sum(
           r["depth"]==k and r["mode"]=="matched" for r in runs) for k in EARLY},
           max_error=max(read(r)["max_error"] for r in ids),
           sign="Fixed T drop due to peak source minus matched-distance control."))


if __name__=="__main__":
    main()
