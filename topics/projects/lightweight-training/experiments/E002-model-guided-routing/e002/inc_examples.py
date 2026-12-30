"""Link the two original disagreement sets to physical interventions and new routes.

Read only signed-off primary and supplemental material. No new sampling, fit or
inference. Missing subpatch controls are blank, never zero-filled. The summary
intervals are descriptive, with whole-product resampling after selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .runlog import write_json

ARMS = ("q16.pool","q16.full","full.full","ad-paired","ad16","late24.pool",
        "late24.avg64","core12.pool","core12.avg64","randhalf.avg64")
MODELS = ("ad","qwen")
STAGES = ("adapt01","transport01")


def read(path):
    return json.loads(path.read_bytes())


def index(rows, keys):
    data = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        assert key not in data, key
        data[key] = row
    return data


def checked(path, hashes, field="sha"):
    audit = path.with_name("audit.json")
    hashes[str(audit)] = digest(audit)
    assert digest(path) == read(audit)[field][path.name]
    hashes[str(path)] = digest(path)
    with path.open() as f:
        return list(csv.DictReader(f))


def physical(r, model, stage, hashes):
    name = "equalpatch" if stage=="equal01" else "transport"
    folder = r/stage/"summary"
    report = folder/f"{name}-{model}.json"
    rows = folder/f"{name}-{model}-pairs.json"
    meta = read(report)
    assert meta["pairs_sha256"] == digest(rows)
    hashes.update({str(p):digest(p) for p in (report, rows)})
    items = read(rows)
    assert len(items) == meta["pairs"]
    return items


def estimate(items, key):
    valid = [x for x in items if key in x]
    out = dict(n=len(items), eligible=len(valid), missing=len(items)-len(valid))
    if not valid:
        return out
    value = np.asarray([x[key] for x in valid],dtype=float)
    prod,inv = np.unique([x["product"] for x in valid],return_inverse=True)
    counts = np.bincount(inv)
    sums = np.bincount(inv,weights=value)
    draws = np.random.default_rng(42).integers(0,len(prod),size=(4000,len(prod)))
    lo,hi = np.percentile(sums[draws].sum(1)/counts[draws].sum(1),[2.5,97.5])
    return dict(out, products=len(prod),positive=int((value>0).sum()),zero=int((value==0).sum()),
                median=float(np.median(value)),mean=float(value.mean()),mean_lo=float(lo),mean_hi=float(hi))


def summarize(rows, variables):
    for section, name in (("all","all"),("tag","ad_only14"),("tag","reverse"),("tag","all_miss"),
                          ("phase","confirm"),("batch","remaining"),("batch","pilot"),
                          ("batch","deep_1"),("batch","deep_2"),("bin","tiny"),("bin","larger")):
        xs = [x for x in rows if section=="all" or x[section]==name]
        for k in variables:
            yield dict(subset=name,contrast=k,**estimate(xs,k))


def evidence(r, hashes):
    path = r/"summary/parent_cases.csv"
    hashes[str(path)] = digest(path)
    with path.open() as stream:
        prior = index(csv.DictReader(stream), ("pair_id",))
    assert Counter(a["tag"] for a in prior.values()) == Counter(ad_only14=34,reverse=5,all_miss=15,other=126)
    native = index((x for x in checked(r/"summary/context/cases.csv",hashes) if x["arm"] in ARMS),
                   ("pair_id","arm"))
    assert len(native) == len(ARMS)*180
    source = {m:index(physical(r,m,"equal01",hashes), ("pair_id",)) for m in MODELS}
    transfers = {m:index((x for s in STAGES for x in physical(r,m,s,hashes)), ("pair_id",)) for m in MODELS}
    for d in (source,transfers):
        assert all(set(t)==set(prior) for t in d.values())
    variables = set()
    rows = []
    for pid, in sorted(prior):
        base = prior[pid,]
        pair = transfers["ad"][pid,]
        item = {k:base[k] for k in ("pair_id","product","camera","bin","code","tag","mask_cells",
                                     "global_hit","ad_hit","ref_hit","dense_hit","best_coverage","best_arm",
                                     "cov_q16-global","cov_ad16","offset_V","offset_N")}
        item.update(batch=pair["batch"],phase="confirm" if pair["batch"] in ("remaining","pilot") else "screen",
                    n_m3=len(pair["cells"]),n_transported=len(pair["common"]))
        for model in MODELS:
            a, b = source[model][pid,], transfers[model][pid,]
            assert a["cells"]==b["cells"]==pair["cells"] and b["common"]==pair["common"]
            assert b["h24"] == pair["h24"] and b["batch"] == pair["batch"]
            assert b["tag"]==a["tag"]==item["tag"] and a["product"]==item["product"]
            assert set(pair["cells"]) & set(pair["h24"]) == set(pair["common"])
            if a["cells"]:
                item["target_coverage"] = a["coverage"]["target"]
                for method in ("main","angle","linear"):
                    for ep in ("local","insert","remove"):
                        col = f"{model}_m3_{method}_{ep}"
                        item[col] = a["effects"][method][ep]
                        variables.add(col)
            if not b["common"]:
                assert not b.get("contrasts")
                continue
            for method in ("natural","angle"):
                for ep in ("local","insert","remove","common"):
                    for group in ("short_Q_at64","short_Q_at576","full_R_at24","interaction"):
                        col = f"{model}_transition_{method}_{ep}_{group}"
                        item[col] = b["contrasts"][method][ep][group]
                        variables.add(col)
        for arm in ARMS:
            row = native[pid,arm]
            for k in ("product","camera","bin","code"):
                assert item[k] == row[k]
            for k in ("V_binary","N_binary","D","C","coverage","hit10","fp10","V_type","V_location"):
                item[arm+"_"+k] = row.get(k,"")
        for arm,k in (("q16.pool","global_hit"),("q16.full","ref_hit"),("full.full","dense_hit"),("ad-paired","ad_hit")):
            assert item[arm+"_V_binary"] == base[k]
        rows.append(item)
    assert sum(x["n_m3"]>0 for x in rows)==176
    return rows, list(summarize(rows, sorted(variables)))


def changes(root, hashes):
    folder = root/"summary/coverage"
    rows = checked(folder/"cases.csv",hashes)
    locs = index(checked(folder/"locators.csv",hashes),
                 ("pair_id","arm","support","step","method","side","kind"))
    seen = set()
    output = []
    for x in rows:
        if x["arm"]!="global24.avg64":
            continue
        assert (x["pair_id"],x["support"]) not in seen
        seen.add((x["pair_id"],x["support"]))
        step = next((t for t in ("cross_up","cross_down") if x[t]=="1"),None)
        if not step:
            continue
        y = dict(x)
        for label,arm in (("before","late24.avg64"),("after",x["arm"])):
            k = (x["pair_id"],x["arm"],x["support"],step,arm,"v","binary")
            row = locs[k]
            path = Path(row["path"]).relative_to(root)
            assert str(path).startswith("work/") and str(path).endswith("/answers/native.jsonl")
            y[label+"_evidence"] = str(path)
        output.append(y)
    assert len(seen)==720 and set(y["support"] for y in output)=={"R1","R2"}
    return output

def summarize_primary(rows):
    for name in ("ad_only14","all_miss","reverse","all"):
        group = [x for x in rows if name=="all" or x["tag"]==name]
        for arm in ARMS:
            result = dict(tag=name,arm=arm,n=len(group))
            for metric in ("V_binary","N_binary","D","C","coverage","hit10","fp10","V_type","V_location"):
                values = [float(x[arm+"_"+metric]) for x in group if x[arm+"_"+metric]!=""]
                result[metric+"_n"] = len(values)
                if values:
                    result[metric] = float(np.mean(values)) if metric in ("D","C","coverage") else int(sum(values))
            yield result


def run(r,x,out):
    assert not out.exists()
    hashes = {}
    raw, contrasts = evidence(r,hashes)
    xs = changes(x,hashes)
    cases = []
    for z in raw:
        if z["tag"]=="other":
            continue
        # Only the fields needed for the compact disagreements. Full joined diagnostics stay on the host.
        item = {k:v for k,v in z.items() if k in ("pair_id","tag","product","camera","bin","code","mask_cells",
                "best_coverage","best_arm","cov_q16-global","cov_ad16","batch","n_m3","n_transported","target_coverage")
                or k.endswith(("_V_binary","_m3_angle_local","_m3_main_local","_angle_local_short_Q_at576"))}
        cases.append(item)
    assert len(cases)==54
    out.mkdir(parents=True)
    for key,rows in (("joined",raw),("original",cases),("summary",list(summarize_primary(raw))),
                     ("transport",contrasts),("coverage",xs)):
        table(out/(key+".csv"), rows)
    write_json(out/"audit.json",dict(inputs=hashes,module=digest(__file__),n=len(raw),disagreements=len(cases),
               transmitted=sum(bool(z["n_transported"]) for z in raw),coverage_changes=len(xs),
               sha={z.name:digest(z) for z in out.glob("*.csv")}))
    print(len(raw), "physical controls", len(cases), "disagreements", len(xs), "coverage changes")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("r","x","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(**vars(p.parse_args()))
