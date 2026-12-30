"""J9. Where does the correct view matter when the query reads an extra support?

Base routes select 12 cells with R2. All no-bank routes use the same R2
no-bank gate. All bank routes use the same R2 bank gate. No other decision
is transferred. Thresholds are re-estimated per arm only in the sensitivity
columns. A separate conditional interval treats the two anchor cuts as fixed.
"""
import argparse
from collections import defaultdict, Counter
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_camera_stats import SPLITS, arm_stats, transitions
from .inc_stats import bootstrap
from .runlog import write_json


ARMS = tuple(k+"0" for k in "cdefa")+tuple(a+b for a,b in product("cdef",repeat=2))+("ca","ac","aa")
POLICY = {k:"c0" if k[1]=="0" else "cc" for k in ARMS}
OUTCOMES = ("hit10","fp10","hit5","fp5")
MARGINS = ("mV","mN","D","C")


def design():
    """Signed effects. Factorial terms average over the opposing factor."""
    effects = {"cc-c0":{"cc":1,"c0":-1}}
    for x,y in ("cd","ca","ce","cf","ef"):
        cells = [x+x,x+y,y+x,y+y]
        for name,coeff in (
            ("bank",(.5,-.5,.5,-.5)),("pool",(.5,.5,-.5,-.5)),
            ("interaction",(1,-1,-1,1)),("together",(1,0,0,-1)),
            ("bank_given_first",(1,-1,0,0)),("bank_given_second",(0,0,1,-1))):
            effects[x+y+"."+name] = dict(zip(cells,coeff))
        effects[x+y+".advantage"] = {x+x:1,x+"0":-1,y+y:-1,y+"0":1}
        effects[x+y+".pool_only"] = {x+"0":1,y+"0":-1}
    for x in "defa":
        effects[x+x+"-"+x+"0"] = {x+x:1,x+"0":-1}
    for key in ("bank","pool","interaction","advantage"):
        effects["cd-ef."+key] = {**effects["cd."+key],**{k:-v for k,v in effects["ef."+key].items()}}
    # Within the same R2-correct pool, compare the effect of the shifted camera
    # in a matching product against the effect of shifting an unrelated product.
    effects["cc-cd-ce+cf"] = {"cc":1,"cd":-1,"ce":-1,"cf":1}
    assert all(set(c)<=set(ARMS) and sum(c.values())==0 for c in effects.values())
    return effects


def source(root):
    hashes = {}
    def get(path):
        hashes[str(path)] = digest(path)
        return path
    folder = root/"summary/bank-source"
    audit = json.loads(get(folder/"audit.json").read_bytes())
    f = get(folder/"cases.csv")
    assert digest(f)==audit["sha"][f.name]
    batch,data = {},defaultdict(dict)
    for b,sig in SPLITS.items():
        path = get(root/"config"/(b+".json"))
        assert digest(path)==sig
        ids = json.loads(path.read_bytes())
        assert len(set(ids))==len(ids)==180 and not set(ids)&batch.keys()
        batch.update(dict.fromkeys(ids,b))
    ids = sorted(batch)
    with f.open() as stream:
        for row in csv.DictReader(stream):
            pid,arm = row["pair_id"],row["arm"]
            assert pid in batch and row["batch"]==batch[pid] and pid not in data[arm]
            data[arm][pid] = row
    assert set(data)==set(ARMS)
    base = data["c0"]
    for d in data.values():
        assert sorted(d)==ids and all(all(d[i][k]==base[i][k] for k in
                    ("product","camera","batch","code","bin","coverage")) for i in ids)
    prior = root/"summary/few-joined"
    for j in [get(prior/"paired2.json")]:
        meta = json.loads(j.read_bytes())
        assert digest(get(prior/"cases.csv"))==meta["cases"]
        assert digest(get(prior/"paired2.csv"))==meta["table"]
    old = {"core12.pool.r2":"c0","bank.all.r2":"cc"}
    counts = Counter()
    with (prior/"cases.csv").open() as handle:
        for z in csv.DictReader(handle):
            if z["arm"] in old:
                a = old[z["arm"]]
                counts[a]+=1
                assert all(z[k]==data[a][z["pair_id"]][k] for k in
                           ("n","v","N_binary_pred","V_binary_pred","camera","product","bin"))
    assert counts=={"c0":360,"cc":360}
    gnames,g = np.unique([base[i]["product"] for i in ids],return_inverse=True)
    cams = np.array([base[i]["camera"] for i in ids])
    split = np.array([batch[i] for i in ids])
    assert len(gnames)==18 and Counter(zip(g,split,cams))==Counter(
        {k:2 for k in product(range(18),SPLITS,("C1","C2","C3","C4","C5"))})
    return data,ids,g,split,cams,hashes

def contrast(stats, terms):
    for key in stats[next(iter(terms))]:
        s = sum(v*stats[a][key] for a,v in terms.items())
        lo,hi = np.quantile(s[1:],[.025,.975])
        yield dict(metric=key,value=s[0],lo=lo,hi=hi,draws=len(s)-1)


def run(root, out):
    assert not out.exists()
    data,ids,g,batch,cam,hashes = source(root)
    weights = bootstrap(18,4000,42)
    controls, raw, scores = {},{},{}
    cases, main, ci = [],[],[]
    for arm in ARMS:
        group = [data[arm][pid] for pid in ids]
        ref = POLICY[arm]
        s,flags,limits = arm_stats(group,g,batch,cam,weights,controls.get(ref))
        if arm==ref:
            controls[arm] = limits
        assert ref in controls
        for k in OUTCOMES:
            assert np.array_equal(flags["batch_"+k], [int(z[k]) for z in group])
            x = flags["control_"+k]
            s["fixed_"+k] = weights@np.bincount(g,weights=x)/360
            assert abs(s["fixed_"+k][0]-s["control_"+k][0])<1e-10
        scores[arm],raw[arm] = s,flags
        for j,z in enumerate(group):
            cases.append(dict(arm=arm,control=ref,pair_id=ids[j],product=z["product"],
                         camera=cam[j],batch=batch[j],**{k:x[j] for k,x in flags.items()}))
        for label in ("all",*SPLITS):
            take = np.ones(360,dtype=bool) if label=="all" else batch==label
            m = dict(arm=arm,control=ref,batch=label,n=take.sum(),
                     q90N=np.quantile(flags["mN"][take],.9),medianV=np.median(flags["mV"][take]))
            for k,x in flags.items():
                if not k.startswith(("control_t","batch_t")):
                    m[k] = x[take].mean() if k in MARGINS else int(x[take].sum())
            main.append(m)
        ci.extend(dict(arm=arm,**row) for row in contrast(scores,{arm:1}))
    factorial = [dict(contrast=k,**row) for k,v in design().items() for row in contrast(scores,v)]
    with (root/"summary/few-joined/paired2.csv").open() as f:
        prior = {(z["arm"],z["reference"],z["metric"]):z for z in csv.DictReader(f)}
    for z in factorial:
        if z["contrast"]=="cc-c0" and z["metric"].startswith("control_"):
            target = "batch_"+z["metric"][8:]
            ref = prior["bank.all.r2","core12.pool.r2",target]
            np.testing.assert_allclose([z[k] for k in ("value","lo","hi")],
                      [float(ref[k]) for k in ("contrast","lo","hi")],rtol=0,atol=1e-12)
    out.mkdir()
    for name,rows in (("main",main),("decisions",cases),("ci",ci),("factor",factorial),
                      ("flips",list(transitions(raw,POLICY)))):
        table(out/(name+".csv"),rows)
    write_json(out/"audit.json",dict(module=digest(__file__),inputs=hashes,draws=4000,seed=42,n=len(ids),
            coefficients=design(),controls=POLICY,sha={f.name:digest(f) for f in out.glob("*.csv")},
            convention="First position is 16-pooled source, second is extra 576 KV source or 0. "
             "control_ fits only c0 and cc in each draw. fixed_ conditions on observed c0/cc thresholds. "
             "batch_ fits all arms separately by leave-product-out per batch. All analyses descriptive. "
             "First character minus second in factor prefix. bank prior verified against D6.7 R2."))
    print(len(main),len(cases),len(factorial))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(**vars(p.parse_args()))
