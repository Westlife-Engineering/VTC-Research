"""V05. Within-scene acquisition changes and support on V03 with V04 regression."""
import csv

import numpy as np

from common import expired, paired, parent_file, read_jsonl, save, sha
from crossdata.records import CATS, LOCK, TAPS, samples
from crossdata.score import flips, masks, readout, reduce_table, stats
from scale.area import top
from scorecard import dump_metrics, metric, parents, read, table
from smalltower.bounds import MARGIN, simulate
from vfive.predict import SIDES, SUPPORT

V04 = "20261226T205829Z-gpu39-d1da64b871294626b707f5c1f4e2d275"


def inventory():
    ids = parents()
    v4 = read(V04)
    assert ids[0] == V04 and len(ids) == 5 and v4["manifest"] == LOCK
    index = {}
    for run in ids[1:]:
        info = read(run)
        assert info["manifest_sha256"] == LOCK and info["layer"] == 12
        assert tuple(info["sides"]) == SIDES and tuple(info["support"]) == SUPPORT
        index[info["product"], 0] = run
    for run in v4["parents"]:
        info = read(run)
        assert info["manifest_sha256"] == LOCK and tuple(info["layers"]) == TAPS
        index[info["product"], info["side"]] = run
    assert set(index) == {(p, s) for p in CATS for s in (0, 392, 672)}
    return index


def load(index, p, ref, query):
    refs = [r["id"] for r in ref]
    run = index[p, 0]
    d = read(run)
    assert d["refs"] == refs and d["ids"] == [r["id"] for r in query]
    checks = list(csv.DictReader(parent_file(run, "checks.csv").open()))
    assert len(checks) == len(query)*len(SIDES)
    for s in SIDES:
        rows = [r for r in checks if int(r["side"]) == s]
        paired(rows, query)
        data = np.load(parent_file(run, f"{s}.npy"), allow_pickle=False)
        assert data.shape == (len(query), len(SUPPORT), (s//28)**2, 4)
        assert np.isfinite(data).all() and (data[:,:-1] >= data[:,1:]).all()
        assert all(sha(a.tobytes()) == r["sha"] for a,r in zip(data,rows,strict=True))
        yield s, "dino", {k:data[:,i] for i,k in enumerate(SUPPORT)}
        if s in (392,672):
            q = index[p,s]
            assert read(q)["ref"] == refs
            rows = read_jsonl(parent_file(q, "square.jsonl"))
            paired(rows,query)
            maps = np.load(parent_file(q, "square.npy"), allow_pickle=False)
            assert maps.shape == (len(query), len(TAPS), (s//28)**2) and np.isfinite(maps).all()
            assert all(sha(a.tobytes()) == r["sha"] for a,r in zip(maps,rows,strict=True))
            for t in (20,23):
                yield s, f"qwen{t}", {"local":maps[:,TAPS.index(t),:,None]}


def outputs(matrix, rule):
    if rule == "area":
        z, picks, _ = top(matrix, .01*matrix.shape[1])
        return z[16:], picks[16:], float(z[:16].max())
    return readout(matrix, int(rule), np.ones(matrix.shape[1],bool))


def work(upper, truth, loc):
    """Offline number of patch bounds >= final last selected global cell score."""
    point = np.take_along_axis(truth.max(-1), loc[:,-1:], axis=1)
    keep = upper.astype(float)+MARGIN >= point[:,None]
    refined = np.where(keep, truth, -np.inf).max(-1)
    indices = np.argsort(-refined, kind="stable", axis=1)[:,:loc.shape[1]]
    assert np.array_equal(indices,loc)
    assert np.array_equal(np.take_along_axis(refined,loc,axis=1),
                          np.take_along_axis(truth.max(-1),loc,axis=1))
    return keep.sum((1,2))


def per_product(p, index):
    ref,query = samples(p)
    dev = query[16:]
    y = np.array([r["label"] for r in dev],bool)
    tiny = np.array([r["tiny"] for r in dev],bool)
    lights = ["regular"] + sorted({r["source_lighting"] for r in dev}-{"regular"})
    by_light = {l:np.array(sorted([i for i,r in enumerate(dev) if r["source_lighting"]==l],
                                 key=lambda i:dev[i]["group"])) for l in lights}
    assert len({tuple((dev[i]["group"],y[i],tiny[i]) for i in ix) for ix in by_light.values()}) == 1
    assert len({dev[i]["group"] for i in by_light["regular"]}) == len(by_light["regular"])
    truth = masks(dev, [(s//28,s//28) for s in SIDES])
    results, contrasts, cost, workload = [], [], [], []
    stored, fields = {}, {}
    for s, model, data in load(index,p,ref,query):
        g = s//28
        for rule in (("2","area","6") if s==672 else ("2","area")):
            for policy,distances in data.items():
                expired()
                z,loc,cut = outputs(distances.max(-1),rule)
                arm = f"{model}-{s}-{policy}-{rule}"
                fields[arm] = dict(arm=arm,side=s,model=model,support=policy,rule=rule,
                    mass=.01 if rule=="area" else int(rule)/(g*g),loc_cells=loc.shape[1])
                if policy == "global":
                    need = work(data["local"][16:],distances[16:],loc)
                    if rule == "2":
                        route = simulate(data["local"], distances, cut, "patch", MARGIN)
                        assert np.array_equal(route["need"][16:], need)
                        for j,r in enumerate(dev):
                            cost.append(dict(product=p,arm=arm,light=r["source_lighting"],group=r["group"],
                                y=int(y[j]),patches=4*g*g,**{k:int(v[j+16]) for k,v in route.items()}))
                for light, ix in by_light.items():
                    rec, actions = stats(truth[g,g],y,tiny,z,loc,cut,ix)
                    stored[arm,light] = actions
                    results.append(dict(product=p,**fields[arm],light=light,**rec,
                                        **flips(stored[arm,"regular"],actions)))
                    if policy == "global":
                        amount = need[ix]
                        workload.append(dict(product=p,arm=arm,light=light,n=len(ix),patches=4*g*g,
                            need=amount.mean(),peak=int(amount.max()),above64=float((amount>64).mean()),
                            above256=float((amount>256).mean()),fraction=amount.mean()/(4*g*g),
                            normal=amount[~y[ix]].mean(),abnormal=amount[y[ix]].mean()))
    for arm,f in fields.items():
        s,m,b,r = (f[k] for k in ("side","model","support","rule"))
        left = []
        if b == "global":
            left.append(("support",f"dino-{s}-local-{r}"))
        if m == "dino" and b == "local":
            left.append(("same_cell",f"dino-{s}-cell-{r}"))
            if s in (392,672):
                left.extend(("tower",f"qwen{t}-{s}-local-{r}") for t in (20,23))
        if m == "dino" and b in ("local","global") and s in (672,896) and r!="6":
            left.extend(("scale",f"dino-{v}-{b}-{r}") for v in ((336,392) if s==672 else (336,672)))
        for name,first in left:
            for light in lights:
                contrasts.append(dict(product=p,first=first,second=arm,contrast=name,
                    light=light,**flips(stored[first,light],stored[arm,light])))
    return results, contrasts, cost, workload


def conditions(data, keys):
    out = []
    for condition in ("regular","shifted"):
        selected = [r for r in data if (r["light"] == "regular") == (condition == "regular")]
        out.extend(dict(**r,condition=condition) for r in reduce_table(selected,keys))
    return out


def aggregate(data,keys):
    grouped = conditions(data, ["product"]+keys)
    pooled = reduce_table(grouped, keys+["condition"])
    counts = ("normals fp all_n all_tp all_hit all_alert_hit all_other_expect tiny_n tiny_tp "
              "tiny_hit tiny_alert_hit tiny_other_expect").split()
    for r in pooled:
        block = [q for q in grouped if all(r[k]==q[k] for k in keys+["condition"])]
        assert len(block)==len(CATS)
        for key in r:
            if key in counts or key.endswith(("_up","_down")):
                r[key] = sum(v[key] for v in block)
    return grouped, pooled


def verify(prod):
    old = list(csv.DictReader(parent_file(V04, "products.csv").open()))
    n, fields = 0, 0
    for r in prod:
        if not r["model"].startswith("qwen") or r["rule"] != ("2" if r["side"]==392 else "6"):
            continue
        src, = [v for v in old if v["mode"]=="square" and v["region"]=="full" and
               v["product"] == r["product"] and v["condition"]==r["condition"] and
               int(v["side"])==r["side"] and int(v["layer"])==int(r["model"][4:])]
        n += 1
        for k in r.keys() & src.keys() - {"product","side","condition"}:
            assert float(src[k]) == r[k], (k,src[k],r[k])
            fields += 1
    assert n == 32 and fields >= 32*36
    return dict(rows=n,numeric_checks=fields)


def rounds(routes):
    """Pair every additional light to the same product and scene. Equal weight per scene."""
    base = {(r["group"], r["arm"]):r for r in routes if r["light"]=="regular"}
    assert len(base)==87*len(SIDES)
    for r in routes:
        b = base[r["group"],r["arm"]]
        assert (b["y"],b["product"]) == (r["y"],r["product"])
        for k in ("exact","binary","need"):
            r[k+"_delta"] = r[k]-b[k]
            r[k+"_up"] = int(r[k]>b[k])
            r[k+"_down"] = int(r[k]<b[k])
        for k in (64,256):
            r["above"+str(k)] = int(r["need"]>k)
    table("routes.csv",routes)
    group = conditions(routes,["arm","product","group"])
    table("route_products.csv",reduce_table(group,["arm","product","condition"]))
    pooled = reduce_table(group,["arm","condition"])
    for r in pooled:
        block = [v for v in group if v["arm"]==r["arm"] and v["condition"]==r["condition"]]
        assert len(block)==87
        r.pop("y")
        for k in ("exact","binary","need"):
            for label,y in (("normal",0),("abnormal",1)):
                r[k+"_"+label] = np.mean([q[k] for q in block if q["y"]==y])
            r[k+"_p95_of_scene_mean"] = np.percentile([q[k] for q in block],95)
    return pooled


def main():
    index = inventory()
    data, pairs, routes, workloads = [], [], [], []
    for p in CATS:
        a,b,c,d = per_product(p,index)
        data.extend(a)
        pairs.extend(b)
        routes.extend(c)
        workloads.extend(d)
        print(p,len(a),len(b),flush=True)
    keys = ["arm","model","side","support","rule"]
    prod,summary = aggregate(data,keys)
    regression = verify(prod)
    pp, effects = aggregate(pairs,["first","second","contrast"])
    assert len(summary)==2*(3*9+2*5)
    metrics = []
    for r in summary:
        assert (r["all_n"],r["normals"],r["tiny_n"])==(60,27,35)
        for k in ("all_auc","tiny_auc","all_hit_rate","tiny_hit_rate","fpr"):
            metrics.append(metric("V05",r["condition"],r["arm"],k,r[k],"fraction","summary.csv"))
    at = {(v["arm"],v["condition"],v["product"]):v for v in prod}
    for r in pp+effects:
        for k in ("tiny_auc","all_auc","tiny_cover_adj","all_cover_adj"):
            def value(arm,p):
                v = at[arm,r["condition"],p]
                if k.endswith("_adj"):
                    a = k.split("_")[0]
                    return v[a+"_hit_rate"]-v[a+"_other"]
                return v[k]
            delta = {p:value(r["second"],p)-value(r["first"],p) for p in CATS}
            if "product" in r:
                r["delta_"+k] = delta[r["product"]]
            else:
                r["delta_"+k] = np.mean(list(delta.values()))
                leave = [np.mean([d for p,d in delta.items() if p!=q]) for q in CATS]
                r["min_leave_"+k],r["max_leave_"+k] = min(leave),max(leave)
    paths = rounds(routes)
    for name,rows in (("lights",data),("summary",summary),("products",prod),("pairs",pp),
                      ("effects",effects),("workload",workloads),("cost",paths)):
        table(name+".csv",rows)
    dump_metrics(metrics)
    save("summary.json",dict(manifest=LOCK,parents=parents(),regression=regression,arms=len(summary)//2,
         scenes=87, regular="60 defects inc. 35 tiny, 27 normal",shifted="within-scene repeated measures",
         rule="2 or 6 whole cells, or exact top 1% integral with ceil support for location",
         retrieval="local 3x3 FP32 margin +0.0002, DINO5 0/8/16/.../all patch schedule, dual-peak rule only"))


if __name__ == "__main__":
    main()
