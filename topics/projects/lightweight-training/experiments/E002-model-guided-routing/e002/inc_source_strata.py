"""Stratify J5. The shifted donor map reverses once, at the batch boundary.

Reuse every model's own score scale, never compare raw margin magnitudes
between models. The product bootstrap is conditional on the preassigned
donor map, which is held fixed. Camera numbers need not align across products.
"""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import numpy as np

from .config import digest
from .inc_score import folds,auc
from .inc_account import table
from .inc_stats import bootstrap
from .runlog import write_json

CELLS = ("00","01","10","11","r1")


def run(folder,out):
    assert not out.exists()
    file = folder/"cases.csv"
    meta = folder/"audit.json"
    assert json.loads(meta.read_bytes())["sha"]["cases.csv"]==digest(file)
    data = defaultdict(dict)
    with file.open() as fin:
        for row in csv.DictReader(fin):
            a,i = row["arm"],row["pair_id"]
            assert i not in data[a]
            data[a][i] = row
    groups = defaultdict(list)
    ids = sorted(next(iter(data.values())))
    assert len(ids)==360
    for i in ids:
        z = data["ad.00"][i]
        for by in data.values():
            assert all(z[k]==by[i][k] for k in ("product","camera","bin","code","batch"))
        for k in ("batch","camera","product","bin"):
            groups[k,z[k]].append(i)
    assert len(groups)==27
    for rows in data.values():
        assert sorted(rows)==ids
        for b in ("expand_1","expand_2"):
            sample = [rows[i] for i in groups["batch",b]]
            assert Counter(Counter(z["donor"] for z in sample).values())=={2:90}
            v,n = (np.array([float(z[k]) for z in sample]) for k in ("v","n"))
            g = np.array([z["product"] for z in sample])
            hit,fp,cut = folds(v,n,g,.1)
            for j,z in enumerate(sample):
                z.update(batch_hit10=int(hit[j]),batch_fp10=int(fp[j]),
                         first_hit=int(z["V_binary_pred"]=="Yes"),first_fp=int(z["N_binary_pred"]=="Yes"))
    rows,contrasts,flips,units = [],[],[],[]
    def raw(a,key):
        return np.array([float(data[a][i][key]) for i in ids])
    for model in ("ad","qwen"):
        arms = [model+"."+c for c in CELLS]
        for a in arms:
            for (axis,label),items in groups.items():
                samples = [data[a][i] for i in items]
                v,n = (np.array([float(z[k]) for z in samples]) for k in ("v","n"))
                g = np.array([z["product"] for z in samples])
                same = np.mean([auc(v[g==k],n[g==k]) for k in sorted(set(g))])
                rows.append(dict(arm=a,axis=axis,label=label,n=len(items),m_v=v.mean(),m_n=n.mean(),
                           D=(v-n).mean(),C=(v+n).mean()/2,within_auc=same,wins=int((v>n).sum()),
                           **{k:sum(z[k] for z in samples) for k in ("first_hit","first_fp","batch_hit10","batch_fp10")}))
            if a==arms[0]:
                continue
            for metric in ("first_hit","first_fp","batch_hit10","batch_fp10"):
                x,y = raw(arms[0],metric),raw(a,metric)
                flips.append(dict(arm=a,reference=arms[0],metric=metric,n=len(ids),
                             yes=int(y.sum()),ref_yes=int(x.sum()),added=int((y>x).sum()),dropped=int((x>y).sum())))
        g = np.array([data[arms[0]][i]["product"] for i in ids])
        weights = bootstrap(18,4000,42)/18
        for key in ("D","C","v","n","rank","first_hit","first_fp","batch_hit10","batch_fp10"):
            a,b,c,d,e = (raw(z,key) for z in arms)
            values = {"same_camera_gain":a-b,"foreign_camera_gain":c-d,"interaction":a-b-c+d,
                      "alternate_gain":e-a,"excess_change":abs(a-b)-abs(e-a)}
            for name,x in values.items():
                rates = np.array([x[g==z].mean() for z in sorted(set(g))])
                assert np.isclose(rates.mean(),x.mean())
                delta = weights@rates
                low,high = np.quantile(delta[1:],[.025,.975])
                contrasts.append(dict(model=model,metric=key,contrast=name,n=len(x),value=delta[0],
                                 lo=low,hi=high,higher=int((rates>1e-10).sum()),lower=int((rates< -1e-10).sum())))
        for i in ids:
            sub = [data[z][i] for z in arms]
            units.append(dict(model=model,pair_id=i,product=sub[0]["product"],batch=sub[0]["batch"],
                 camera=sub[0]["camera"],bin=sub[0]["bin"],code=sub[0]["code"],
                 **{c+"_"+k:z[k] for z,c in zip(sub,CELLS) for k in
                    ("donor","v","n","first_hit","first_fp","batch_hit10","batch_fp10")}))
    out.mkdir()
    for k,results in (("strata",rows),("contrasts",contrasts),("changes",flips),("units",units)):
        table(out/(k+".csv"),results)
    write_json(out/"audit.json",dict(module=digest(__file__),inputs={str(f):digest(f) for f in (file,meta)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},draws=4000,seed=42,
        scope="Conditional on fixed donor map. Gates held fixed here. Use inc_factor for refitted gate intervals."))
    print(len(units),"donor records",len(rows),"strata",len(flips),"transition counts")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("folder","out"):
        p.add_argument("--"+s,type=Path,required=True)
    run(**vars(p.parse_args()))
