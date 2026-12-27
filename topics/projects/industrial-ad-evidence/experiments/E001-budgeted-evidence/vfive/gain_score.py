"""V07. Same-scene, same-product paired shifts. Label access only after prediction."""
import csv
from collections import defaultdict

import numpy as np

from common import expired, parent_file, save
from crossdata.records import CATS, LOCK, samples
from crossdata.score import flips, masks, reduce_table, stats
from scorecard import parents, read, table
from vfive.relay import SIDES, SUPPORT, ARMS, MAX, Q, controls
from vfive.score import conditions, outputs

KEYS = ["side","rule","support","arm"]
COUNTS = set(("normals fp all_n all_tp all_hit all_alert_hit all_other_expect tiny_n tiny_tp "
              "tiny_hit tiny_alert_hit tiny_other_expect fixed_fp fixed_tiny fixed_all").split())


def charts(items):
    groups = defaultdict(list)
    for r in items:
        groups[tuple(r[k] for k in KEYS+["condition"])].append(r)
    for key,block in groups.items():
        assert len(block)==len(CATS)
        for omit in ("none","vial"):
            z = [r for r in block if r["product"]!=omit]
            rec = dict(zip(KEYS+["condition"],key,strict=True),omit=omit)
            for k,v in z[0].items():
                if type(v) not in (float,int) or k in rec:
                    continue
                vals = [r[k] for r in z]
                rec[k] = float((sum if k in COUNTS or k.endswith(("_up","_down")) else np.mean)(vals))
            yield rec


def load(run,prior,summary,offsets):
    cfg = read(run)
    p = cfg["product"]
    ref,rows = samples(p)
    assert cfg["manifest"]==LOCK and [r["id"] for r in rows]==cfg["ids"]
    assert cfg["refs"]==[r["id"] for r in ref]
    assert tuple(cfg["arms"])==ARMS and tuple(cfg["support"])==SUPPORT
    inputs = list(csv.DictReader(parent_file(run,"inputs.csv").open()))
    assert [r["id"] for r in inputs]==cfg["ids"]
    v = np.array([int(r["code"]) for r in inputs])
    raw = np.array([float(r["offset"]) for r in inputs])
    assert np.array_equal(v,np.rint(raw*Q).clip(-MAX,MAX))
    for name,ix in zip(("same","wrong"),controls(rows),strict=True):
        assert [int(r[name]) for r in inputs]==ix
        assert np.array_equal(np.sort(v[:16]),np.sort(v[ix[:16]]))
        assert np.array_equal(np.sort(v[16:]),np.sort(v[ix[16:]]))
    dev = rows[16:]
    truth = masks(dev,[(s//28,s//28) for s in SIDES])
    y = np.array([r["label"] for r in dev],bool)
    tiny = np.array([r["tiny"] for r in dev],bool)
    all_lights = ["regular"]+sorted({r["source_lighting"] for r in dev}-{"regular"})
    index = {l:np.array(sorted([i for i,r in enumerate(dev) if r["source_lighting"]==l],
                                key=lambda i:dev[i]["group"])) for l in all_lights}
    key = index["regular"]
    assert len({tuple((dev[i]["group"],y[i],tiny[i]) for i in ix) for ix in index.values()})==1
    for light,ix in [("fit",np.arange(16))]+[(l,u+16) for l,u in index.items()]:
        offsets.append(dict(product=p,light=light,n=len(ix),median=np.median(raw[ix]),
                       value=np.mean(v[ix]/Q),abs_mean=np.mean(np.abs(v[ix]/Q)),
                       at_limit=np.mean(abs(v[ix])==MAX),zero=np.mean(v[ix]==0)))
    checks = 0
    for s in SIDES:
        expired()
        g = s//28
        maps = np.load(parent_file(run,f"{s}.npy"),allow_pickle=False)
        assert maps.shape==(len(rows),len(ARMS),len(SUPPORT),g*g,4) and np.isfinite(maps).all()
        assert np.array_equal(maps[:,0],np.load(parent_file(cfg["source"],f"{s}.npy"),allow_pickle=False))
        cells = maps.max(-1)
        for support,d in zip(SUPPORT,cells.transpose(2,1,0,3),strict=True):
            for rule in ("2","area"):
                actions = {}
                for name,m in zip(ARMS,d,strict=True):
                    z,loc,cut = outputs(m,rule)
                    if name=="base":
                        base,basecut = z,cut
                    if rule=="2":
                        fit = np.sort(m[:16],axis=1)[:,-2:].astype(float).mean(1)
                        assert fit.max()==cut
                    else:
                        from scale.area import top
                        fit = top(m[:16],.01*m.shape[1])[0]
                        assert fit.max()==cut
                    sd = float(np.std(fit))
                    assert sd>0
                    for light,ix in index.items():
                        rec,flag = stats(truth[g,g],y,tiny,z,loc,cut,ix)
                        if name=="base":
                            old = prior[p,f"dino-{s}-{support}-{rule}",light]
                            assert all(float(old[k])==val for k,val in rec.items())
                            checks += 1
                        actions[name,light] = flag
                        a = flips(actions[name,"regular"],flag)
                        b = {"from_original_"+k:v for k,v in flips(actions["base",light],flag).items()}
                        drift = z[ix]-z[key]
                        change = z[ix]-base[ix]
                        diagnostics = dict(joint_signed=float(drift.mean()),fit_sd=sd,delta_cut=cut-basecut,
                                          fixed_fp=int(np.sum((z[ix]>basecut)&~y[ix])),
                                          fixed_tiny=int(np.sum((z[ix]>basecut)&tiny[ix])),
                                          fixed_all=int(np.sum((z[ix]>basecut)&y[ix])))
                        for label,mask in (("normal",~y[ix]),("tiny",tiny[ix]),("all",y[ix])):
                            x = drift[mask]
                            diagnostics.update({label+"_mad":float(np.mean(abs(x))),
                                                label+"_signed":float(np.mean(x)),
                                                label+"_sd_mad":float(np.mean(abs(x))/sd),
                                                label+"_change":float(np.mean(change[mask])),
                                                label+"_smaller":float(np.mean(abs(x)<abs(base[ix][mask]-base[key][mask])))})
                        summary.append(dict(product=p,light=light,arm=name,side=s,support=support,rule=rule,
                                        **rec,**a,**b,**diagnostics))
    return checks


def main():
    old,*sources = parents()[:5]
    prior = {(r["product"],r["arm"],r["light"]):r for r in csv.DictReader(parent_file(old,"lights.csv").open())}
    assert set(read(r)["product"] for r in sources)==set(CATS)
    assert all(read(r)["source"] in read(old)["parents"] for r in sources)
    summary,offsets = [],[]
    checks = sum(load(r,prior,summary,offsets) for r in sources)
    table("lights.csv",summary)
    table("levels.csv",offsets)
    products = conditions(summary,["product"]+KEYS)
    chart = list(charts(products))
    table("products.csv",products)
    table("macro.csv",chart)
    keep = lambda r:r["support"]=="global" and r["rule"]=="2"
    table("main.csv",[r for r in chart if keep(r)])
    table("main_by.csv",[r for r in products if keep(r)])
    table("main_light.csv",[r for r in summary if keep(r) and r["side"]==672])
    save("summary.json",dict(previous=old,sources=sources,manifest=LOCK,checks=checks,
                 lights=len(summary),products=len(products),macro=len(chart),arms=ARMS,
                 weighting="Scene within product, lights averaged per product, macro means and expected counts."))


if __name__=="__main__":
    main()
