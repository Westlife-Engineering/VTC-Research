"""A3b. Rescore the pinned Global/wide deployment crossing on the original B4 panels."""
import argparse
from collections import Counter
import csv
import gzip
from itertools import product
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from .control_score import digest, read, stable
from .score import bootstrap
from .score_compare import auc_replicates
from .score_io import FIELDS, NONE, QUADS, check, load_manifest, load_predictions, unique_keys
from .specialization import slot
from .swap_brief import EXP, receipt

PARENT = "specialization-20261228T054332Z-gpu41-f28e0ea2-333e-494f-84e7-db0724a213ee"
LOCK = "c04c08da1b2e1c80a66c37ace7ce932e7cad1e1d2c9d5e13ee0e6cf3fe2bd1b5"
K = (16, 64)
ROUTES = ("global", "wide")
TRAIN = (*ROUTES, "mixed", "wideMix")
CELLS = list(product(TRAIN, ROUTES))
PANELS = ("dev1", "dev2")
SEED, DRAWS = 20261228, 2000
SUBSETS = ("visible", "normal", "invisible")


def observation(row, pred):
    """Independent direct read of the first symbol and strict non-null ranking."""
    out = {}
    for f in FIELDS[:3]:
        p, q = pred[f], row["questions"][f]
        ids = [q["option_ids"][a] for a in q["letters"]]
        check(p["option_order"] == ids and p["pred"] in q["letters"], "invalid answer or option order")
        check(p["logits"][q["letters"].index(p["pred"])] == max(p["logits"]), "first symbol below candidate max")
        null = "No" if f == "vis" else NONE
        out[f+"_alarm"] = q["option_ids"][p["pred"]] != null
        if f == "vis":
            out["vis_score"] = p["logits"][ids.index("Yes")] - p["logits"][ids.index("No")]
        if row["visibility"] == "visible" and f != "vis":
            out[f+"_hit"] = p["pred"] == q["answer"]
            y = q["target"]
            rivals = [v for j, v in enumerate(p["logits"]) if ids[j] != null and j != y]
            out[f+"_strict"] = p["logits"][y] > max(rivals)
    if row["visibility"] == "visible":
        out["joint_actual"] = out["type_hit"] and out["loc_hit"]
        out["joint_strict"] = out["type_strict"] and out["loc_strict"]
        out["singles"] = out["vis_alarm"] and out["joint_actual"]
        out["tie_pass"] = out["singles"] and not out["joint_strict"]
        out["strict_miss"] = out["joint_strict"] and not out["singles"]
        failed = [f for f in FIELDS[:3] if not out[f+"_alarm"]]
        for f in FIELDS[:3]:
            out["miss_"+f] = out["strict_miss"] and failed == [f]
        out["miss_multiple"] = out["strict_miss"] and len(failed) > 1
        check(not out["strict_miss"] or failed, "strict answer lost without a null")
    return out


def layouts(path):
    with gzip.open(path) as stream:
        for line in stream:
            yield json.loads(line, object_pairs_hook=unique_keys)


def audit_training(root, train_rows, parent):
    locks, trained, points = {}, {}, {}
    for a in parent["training"]:
        t, m = a["t"], a["train"]
        if m not in TRAIN:
            continue
        path = root/"runs"/a["run"]
        c, _, ev = receipt(path, "train")
        routes = {"mixed": ("global", "div", "pool"), "wideMix": ("wide", "div", "pool")}.get(m, (m,))
        check(all(a[key] == v for key, v in ev.items()) and c["routes"] == list(routes)
              and c["k"] == t and (t,m) not in trained, "training receipt")
        for file in ("step-00384.pt", "inputs.jsonl.gz", "result.json"):
            check(digest(path/file) == a["hashes"][file], "changed training inputs or weights")
        r = read(path/"result.json")
        check(r["step"] == 384 and r["model_hash"] == a["weights"] and r["training_routes"]
              == {n:3072//len(routes) for n in routes}, "training exposure")
        for i, (row, log) in enumerate(zip(train_rows, layouts(path/"inputs.jsonl.gz"), strict=True)):
            n = routes[i % len(routes)]
            check(log["i"] == i and log["step"] == i//8 and log["route"] == n and log["k"] == t
                  and log["view_id"] == row["view_id"] and log["supports"] == row["support_view_ids"]
                  and log["qids"] == [row["questions"][f]["question_id"] for f in FIELDS[:3]], "training order")
            ref, q = log["slots"]
            stable(locks, i, slot(ref, "pool", 16), "training support")
            token_hash, idx = slot(q, n, t)
            stable(locks, (i,t,n), token_hash, "same training feature")
            if n in ROUTES:
                stable(points, (i,t,n), idx, "same training layout")
        trained[t,m] = a
    check(set(trained) == set(product(K,TRAIN)), "missing training")
    return trained, points


def audit_dev(root, rows, questions, trained, parent):
    locks, arms, points, runs = {}, {}, {}, []
    for a in parent["evals"]:
        t, m, k = a["t"], a["train"], a["b"]
        if m not in TRAIN:
            continue
        path = root/"runs"/a["receipt"]["run"]
        c, _, ev = receipt(path, "eval")
        rec = a["record"]
        tr = trained[t,m]
        check(ev == a["receipt"] and rec["batches"] == [4] and c["micro_eval"] == 4
              and c["k"] == k and c["panels"] == list(PANELS) and c["fields"] == list(FIELDS)
              and c["init_sha256"] == tr["hashes"]["step-00384.pt"]
              and Path(c["init"]).parent.name == tr["run"] and rec["protocol"]["weights"] == tr["weights"],
              "A3 deployment receipt")
        files = []
        preds = load_predictions([path/"pred.jsonl"], questions, files)
        check(files[0]["sha256"] == rec["hashes"]["pred.jsonl"] and
              digest(path/"layouts.jsonl.gz") == rec["hashes"]["layouts.jsonl.gz"], "frozen evidence")
        runs.append(ev["run"])
        trace = layouts(path/"layouts.jsonl.gz")
        for lid, ((i, row), route) in enumerate(product(enumerate(rows), c["routes"])):
            line = next(trace)
            check((line["id"], line["view_id"], line["route"]) == (lid, row["view_id"], route), "layout order")
            if route not in ROUTES:
                continue
            ref, q = line["slots"]
            stable(locks, i, slot(ref, "pool", 16), "support")
            token_hash, idx = slot(q, route, k)
            stable(locks, (i,k,route), token_hash, "same deployment feature")
            stable(points, (i,k,route), idx, "same deployment layout")
            ps = {}
            for f in FIELDS:
                p = preds[a["adapter"],route][row["questions"][f]["question_id"]]
                check((p["run_id"], p["layout_id"], p["kq"], p["kr"], p["kextra"]) ==
                      (path.name, lid, k, [16], 0), "question mapping or budget")
                ps[f] = p
            arms.setdefault((t,k,m,route), []).append(observation(row, ps))
        check(next(trace, None) is None, "extra layout")
    check(set(arms) == set(product(K,K,TRAIN,ROUTES)) and all(len(v) == len(rows) for v in arms.values()),
          "incomplete crossing")
    return arms, points, runs


def geometry(row, g, w):
    g, w = set(g), set(w)
    check(len(g) == len(w) and len(g) > 0, "unequal budgets")
    def quadrant(i):
        return ("upper-" if i < 128 else "lower-") + ("left" if i % 16 < 8 else "right")
    out = dict(shared=len(g&w), union=len(g|w), each_only=len(w-g), same=g == w,
               jaccard=len(g&w)/len(g|w))
    if row["visibility"] == "visible":
        y = row["loc"]
        check(y in QUADS, "visible truth")
        for key, keep in (("shared_true",g&w), ("g_only_true",g-w), ("w_only_true",w-g)):
            out[key] = sum(quadrant(i) == y for i in keep)
        out["true_delta"] = out["w_only_true"] - out["g_only_true"]
    return out


def describe(rows, points, panels):
    stats, groups = [], {}
    for k in K:
        for i, r in enumerate(rows):
            groups[i,k] = geometry(r, *(points[i,k,n] for n in ROUTES))
        for panel, subset in product(panels, SUBSETS):
            vals = [groups[i,k] for i,r in enumerate(rows) if r["visibility"] == subset
                    and panel in ("pooled",r["panel"])]
            for metric in vals[0]:
                x = np.array([v[metric] for v in vals], float)
                stats.append(dict(panel=panel,k=k,subset=subset,n=len(x),metric=metric,mean=x.mean(),
                                  minimum=x.min(),median=np.median(x),maximum=x.max(),total=x.sum()))
    return stats, groups


def contrasts():
    """Training effect is G-W. Deployment effect is W-G, preserving this sign in the interaction."""
    out = {}
    for name, g, w in (("single","global","wide"), ("rotation","mixed","wideMix")):
        gg, gw, wg, ww = [CELLS.index((m,n)) for m,n in product((g,w), ROUTES)]
        out[name+"_train_at_w"] = (gw,ww)
        out[name+"_train_at_g"] = (gg,wg)
        out[name+"_deploy_after_g"] = (gw,gg)
        out[name+"_deploy_after_w"] = (ww,wg)
        out[name+"_interaction"] = (gw,ww,gg,wg)
    for g, m in zip(ROUTES, TRAIN[2:], strict=True):
        for route in ROUTES:
            out[g+"_over_mix_at_"+route] = (CELLS.index((g,route)), CELLS.index((m,route)))
    return out


def transitions(triples, strict, actual):
    """For each ordered pair, classify all gains and losses by strict attributes."""
    out = {}
    for name, a, b in (("gain",0,1), ("loss",1,0)):
        sel = triples[:,a] & ~triples[:,b]
        out[name] = int(sel.sum())
        for key, mask in (("both",strict.all(1)), ("winner_only",strict[:,a] & ~strict[:,b]),
                          ("loser_only",~strict[:,a] & strict[:,b]), ("neither",~strict.any(1)),
                          ("only_vis",actual.all(1))):
            out[name+"_"+key] = int(sum(mask & sel))
    return out


def strata(ids, geo, k, subset):
    yield "all", ids
    if subset == "visible":
        for sign, key in ((-1,"fewer_true"), (0,"equal_true"), (1,"more_true")):
            part = [i for i in ids if np.sign(geo[i,k]["true_delta"]) == sign]
            if part:
                yield key, part
    # Keep ties on the same side. The median is descriptive within each group.
    cut = np.median([geo[i,k]["each_only"] for i in ids])
    for high, name in ((True,"above_median_swap"), (False,"below_or_at_median_swap")):
        part = [i for i in ids if (geo[i,k]["each_only"] > cut) == high]
        if part:
            yield name, part


def rank(rows, arms, levels):
    result = []
    for panel, t, k, neg in product((*PANELS,"pooled"), K, K, SUBSETS[1:]):
        ids = [i for i,r in enumerate(rows) if panel in ("pooled",r["panel"])
               and r["visibility"] in ("visible",neg)]
        cats = [rows[i]["category"] for i in ids]
        pos = [rows[i]["visibility"] == "visible" for i in ids]
        scores = [[arms[t,k,m,n][i]["vis_score"] for m,n in CELLS] for i in ids]
        center, reps = auc_replicates(scores, pos, cats, DRAWS, SEED)
        for (m,n), value in zip(CELLS,center,strict=True):
            check(abs(value-levels[panel,neg,t,k,m,n,"auroc"]) < 1e-12, "A3 ranking")
        for name, pair in contrasts().items():
            coefs = [1,-1,-1,1][:len(pair)]
            lo, hi = np.percentile(reps[:,pair] @ coefs,[2.5,97.5])
            result.append(dict(panel=panel,t=t,k=k,negative=neg,effect=name,positive_n=sum(pos),
                               negative_n=len(pos)-sum(pos),products=len(set(cats)),
                               mean=center[list(pair)] @ coefs,lo=lo,hi=hi))
    return result


def analyze(rows, arms, geo, levels):
    tables = dict(levels=[], effects=[], transitions=[], direction=[])
    plan = contrasts()
    coef = np.zeros((len(CELLS), len(plan)))
    for j, pair in enumerate(plan.values()):
        coef[list(pair),j] = [1,-1,-1,1][:len(pair)]
    for panel, subset, t, k in product((*PANELS,"pooled"), SUBSETS, K, K):
        base = [i for i,r in enumerate(rows) if panel in ("pooled",r["panel"]) and r["visibility"] == subset]
        metrics = [f for f in arms[(t,k)+CELLS[0]][base[0]] if f != "vis_score"]
        for stratum, ids in strata(base, geo, k, subset):
            cats = [rows[i]["category"] for i in ids]
            swap = [geo[i,k]["each_only"] for i in ids]
            head = dict(panel=panel,subset=subset,t=t,k=k,stratum=stratum,n=len(ids),products=len(set(cats)),
                        swap_min=min(swap),swap_max=max(swap),swap_mean=np.mean(swap))
            x = np.array([[[arms[t,k,m,r][i][metric] for m,r in CELLS] for metric in metrics] for i in ids],float)
            delta = x @ coef
            reps = bootstrap(delta.reshape(len(ids),-1), cats, DRAWS, SEED)
            if reps is not None:
                bounds = np.percentile(reps, [2.5,97.5], axis=0).reshape(2,*delta.shape[1:])
            for z, metric in enumerate(metrics):
                for j, (m, route) in enumerate(CELLS):
                    count = int(x[:,z,j].sum())
                    if stratum == "all" and not metric.startswith(("tie_pass","strict_miss","miss_")):
                        expected = levels[panel,subset,t,k,m,route,metric]
                        check(abs(count/len(ids)-expected) < 1e-12, "A3 level mismatch")
                    tables["levels"].append(dict(**head,train=m,route=route,metric=metric,count=count))
                for j, name in enumerate(plan):
                    y = delta[:,z,j]
                    lo, hi = (None,None) if reps is None else bounds[:,z,j]
                    tables["effects"].append(dict(**head,effect=name,metric=metric,up=int(sum(y>0)),
                                                 down=int(sum(y<0)),net=int(y.sum()),mean=y.mean(),lo=lo,hi=hi))
            if subset == "visible":
                for name, pair in plan.items():
                    if len(pair) == 2:
                        change = transitions(*(x[:,metrics.index(f),pair].astype(bool)
                                               for f in ("singles","joint_strict","joint_actual")))
                        tables["transitions"].append(dict(**head,effect=name,**change))
        if subset == "visible":
            # Difference of means within each product having both signs, then equal product weight.
            for f in ("loc_strict", "loc_hit", "singles"):
                by_product = []
                for category in sorted({rows[i]["category"] for i in base}):
                    parts = [[i for i in base if rows[i]["category"] == category
                              and sign * geo[i,k]["true_delta"] > 0] for sign in (1,-1)]
                    if all(parts):
                        pos, neg = [np.array([[arms[t,k,m,n][i][f] for m,n in CELLS] for i in part],
                                             float).mean(0) for part in parts]
                        by_product.append((pos-neg) @ coef)
                if not by_product:
                    continue
                gap = np.array(by_product)
                reps = bootstrap(gap, range(len(gap)), DRAWS, SEED)
                for j, name in enumerate(plan):
                    if "_deploy_after_" not in name:
                        continue
                    lo, hi = (None,None) if reps is None else np.percentile(reps[:,j],[2.5,97.5])
                    tables["direction"].append(dict(panel=panel,t=t,k=k,metric=f,effect=name,products=len(gap),
                                                    mean=gap[:,j].mean(),lo=lo,hi=hi))
    return tables


def main():
    from .pixel_audit import save
    started = time.monotonic()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    out = cli.parse_args().out
    root = Path(os.environ["LT_ROOT"])
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.sched_getaffinity(0) <= set(range(24,28)), "CPU only")
    check(out.resolve().parent == root/"scores" and out.name.startswith("global-transfer-")
          and not out.exists(), "new score directory")
    src = root/"scores"/PARENT
    check(digest(src/"summary.json") == LOCK, "unexpected A3")
    parent = read(src/"summary.json")
    check(digest(src/"levels.csv") == parent["outputs"]["levels.csv"], "parent levels")
    with (src/"levels.csv").open() as stream:
        levels = {(v["panel"],v["subset"],int(v["train_k"]),int(v["deploy_k"]),v["train"],v["route"],v["metric"]):
                  float(v["value"]) for v in csv.DictReader(stream)}
    files, rows, questions = [], [], {}
    for name in ("a2_stratified_3072",*PANELS):
        data, qs, info = load_manifest(root/"manifests"/(name+".jsonl"), FIELDS, files, 1)
        check(files[-1] in parent["files"] and info["groups"] == len(data), "manifest drift")
        panel = name if name in PANELS else "training"
        for row in data:
            row["panel"] = panel
        if panel == "training":
            train_rows = data
        else:
            check(info["role"] == "design" and Counter(r["visibility"] for r in data) ==
                  dict(visible=96,normal=48,invisible=48) and questions.keys().isdisjoint(qs), "bad panel")
            rows.extend(data)
            questions.update(qs)
    check(len({r["group_id"] for r in train_rows+rows}) == 3456, "train/dev overlap")
    trained, train_points = audit_training(root, train_rows, parent)
    arms, dev_points, runs = audit_dev(root, rows, questions, trained, parent)
    train_stats, _ = describe(train_rows, train_points, ("training",))
    dev_stats, geo = describe(rows, dev_points, (*PANELS,"pooled"))
    tables = analyze(rows, arms, geo, levels)
    tables["geometry"] = train_stats + dev_stats
    tables["rank"] = rank(rows, arms, levels)
    sources = ("global_transfer","specialization","score","score_io","score_compare","control_score","swap_brief","pixel_audit")
    meta = dict(parent=str(src),sha256=LOCK,files=files,training=[a["run"] for a in trained.values()],
                evaluations=runs,bootstrap=DRAWS,seed=SEED,command=[sys.executable,"-m","lt.global_transfer",*sys.argv[1:]],
                modules={n:digest(EXP/"lt"/(n+".py")) for n in sources},numpy=np.__version__,python=sys.version,
                cpu=sorted(os.sched_getaffinity(0)),wall_to_save_s=time.monotonic()-started)
    save(out, tables, meta)
    print(out,digest(out/"summary.json"),{key:len(xs) for key,xs in tables.items()})


if __name__ == "__main__":
    main()
