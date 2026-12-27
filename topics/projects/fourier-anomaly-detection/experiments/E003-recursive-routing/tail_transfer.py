"""D85. Can a source library's normal CDF changes predict another library's H flips?"""
from __future__ import annotations
from collections import Counter, defaultdict
from fractions import Fraction
import os
from pathlib import Path
import sys

import impact
import one_side as side
import paired
from paired import check, label, write
from runio import product
import study as st
from tables import output
from transfer_cdf import Transfer, direct


PARENT = "c18_p_j"
PAIRS = {"S27": ["r27_zero"], "S46": ["r46_raw_only"], "S74": ["r74_random", "r74_vote"]}
CHILD = [a for names in PAIRS.values() for a in names]
ARMS = [PARENT, *CHILD]
PRED = ["R19", *["R"+k[1:] for k in PAIRS]]
METHODS = ("identity", "mean", "curve", "local_mean")
FILES = ["summary.json", "pooled.csv", "products.csv", "sources.csv", "scores.csv"]


def config():
    return dict(name="D85", kind="analysis", program="tail_transfer.py", decision="records/D85.md",
                samples=["A", "calibration"], pred=PRED, parents=PRED+list(PAIRS),
                outputs=FILES, reserve_bytes=100_000_000,
                code=["impact.py", "one_side.py", "paired.py", "tables.py", "transfer_cdf.py",
                      "test_transfer_cdf.py", "test_tail_transfer.py", "TRANSFER_CDF.md"])


def data(state):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and state["config"] == config(), "execution")
    samples = [st.manifest(k) for k in state["config"]["samples"]]
    check(state["samples"] == {p.stem: st.sha(p) for p in samples}, "manifests")
    ids = paired.manifests(*samples)
    parents, receipts, paths, scores = [], {}, [], {}
    for tag in state["config"]["parents"]:
        st.check_stop()
        root, f, status, files = st.info(tag)
        check(all(f["samples"][k] == v for k, v in state["samples"].items()), "sample lineage")
        parents.append(root.name)
        receipts[tag] = status["receipt"]
        if tag in PRED:
            chosen = [x for x in files if Path(x).name == "predictions.jsonl"]
            check(chosen, "missing predictions")
            paths.extend(chosen)
        else:
            check(all(f["receipts"][k] == receipts[k] for k in ("R19", "R"+tag[1:])), "score parents")
            scores[tag] = [st.get(st.path_for(tag, "out/"+m+".json")) for m in ("summary", "details")]
    check(parents == state["parents"] and receipts == state["receipts"], "source drift")
    obs = side.read(ids, paths, dict.fromkeys(ARMS, 192), ARMS)
    values = {k: o.value for k, o in obs.items()}
    cuts, checks = {}, {}
    products = {product(x) for x in ids.values()}
    for tag, children in PAIRS.items():
        summary, details = scores[tag]
        pairs = [(a, PARENT) for a in children]
        check(summary["split"] == "A" and len(products) == len(details["products"]) == 27 and
              {product(x) for x in details["products"]} == products, "score scope")
        for k, v in impact.thresholds(ids, details, values, [PARENT, *children]).items():
            check(cuts.setdefault(k, v) == v, "parent cutoff drift")
        pooled, groups = side.aggregate(ids, obs, pairs, cuts, "L")
        check_n = side.verify(pooled, summary, pairs)
        local = 0
        for row in details["products"]:
            table = {k:v for k,v in groups.items() if k[:2] == paired.product(row)}
            local += side.verify(table, row, pairs, (row["product"],))
        checks[tag] = dict(dataset_endpoints=check_n, product_endpoints=local)
    return ids, values, cuts, checks


def sources(cal, target):
    # Only nonempty products in the OTHER dataset. No target child is used here.
    keys = [p for p in sorted(cal) if p[0] != target]
    check(len({k[0] for k in keys}) == 1, "two libraries required")
    seen = [k for k in keys if cal[k][0]]
    check(seen, "empty source L")
    return Transfer([(cal[k][0], cal[k][1]) for k in seen]), seen, sorted(set(keys)-set(seen))


def forecast(transfer, a, h, s):
    """A fixed parent case. The target child is deliberately absent."""
    parent = direct(a, h, s)
    mean = transfer.shift_alarm(a, h, s)
    if not a:
        return dict(identity=parent, mean=mean, curve=None), {"status":"no_L"}
    q = transfer.predict(a, h, s)
    check(parent == (q["left_l"] + q["left_h"] >= q["cut"]), "parent strict rank")
    curve = {"high":True, "low":False, "unknown":None}[q["status"]]
    return dict(identity=parent, mean=mean, curve=curve), q


def contribution(old, truth, prediction, n=1):
    check(type(old) is type(truth) is bool and (prediction is None or type(prediction) is bool), "state")
    result = Counter(n=n, parent=n*old, child=n*truth, up=n*(truth and not old),
                     down=n*(old and not truth), stable=n*(truth == old), correct=0, error=0,
                     unknown=0, caught_up=0, caught_down=0, missed_up=0, missed_down=0,
                     unknown_up=0, unknown_down=0, unknown_stable=0, false_up=0, false_down=0,
                     predicted_up=0, predicted_down=0, correct_stable=0)
    if prediction is None:
        result["unknown"] += n
        result["unknown_stable" if old == truth else ("unknown_up" if truth else "unknown_down")] += n
    else:
        result["correct" if prediction == truth else "error"] += n
        if prediction != old:
            result["predicted_up" if prediction else "predicted_down"] += n
            result[("caught_" if prediction == truth else "false_")+("up" if prediction else "down")] += n
        elif truth != old:
            result["missed_up" if truth else "missed_down"] += n
        else:
            result["correct_stable"] += n
    return result


def report(c):
    check(c["n"] == c["correct"]+c["error"]+c["unknown"] == c["stable"]+c["up"]+c["down"]
          and c["child"]-c["parent"] == c["up"]-c["down"]
          and c["stable"] == c["correct_stable"]+c["unknown_stable"]+c["false_up"]+c["false_down"],
          "total decomposition")
    for side_ in ("up", "down"):
        check(c[side_] == sum(c[k+"_"+side_] for k in ("caught", "missed", "unknown")) and
              c["predicted_"+side_] == c["caught_"+side_]+c["false_"+side_], "flip decomposition")
    return dict(**c, flips=c["up"]+c["down"], caught=c["caught_up"]+c["caught_down"],
                false_flips=c["false_up"]+c["false_down"], unknown_flips=c["unknown_up"]+c["unknown_down"])


def pool_rows(table):
    for (d,p,a,kind,method), c in sorted(table.items()):
        yield dict(dataset=d, product=p, arm=a, size=kind, method=method, **report(c))


def analyze(ids, obs, cuts):
    groups = paired.bucket(ids.values(), paired.product)
    table, origins, scores = defaultdict(Counter), [], []
    expected = Counter((x["dataset"], label(x)) for i,x in ids.items()
                       if x["role"] == "A" and obs[i,PARENT].branch == "H")
    for arm in CHILD:
        cal, query = {}, {}
        for key, rows in sorted(groups.items()):
            low, high, evaluation = [], [], Counter()
            for r in rows:
                i = r["id"]
                y, x = obs[i,PARENT], obs[i,arm]
                check(x.branch == y.branch and (x.branch == "L" or x.score == y.score), "fixed H")
                if r["role"] == "calibration":
                    if y.branch == "L":
                        low.append((y.score, x.score))
                    else:
                        high.append(y.score)
                elif y.branch == "H":
                    evaluation[(y.score, label(r))] += 1
            cal[key] = ([u for u,v in low], [v for u,v in low], high)
            query[key] = evaluation
        for target in sorted({d for d,p in groups}):
            transfer, seen, excluded = sources(cal, target)
            for (d,p), (a,b,h) in sorted(cal.items()):
                if d != target:
                    continue
                st.check_stop()
                local = Transfer([(a,b)]) if a else None
                origins.append(dict(arm=arm, dataset=d, product=p, low_n=len(a), high_n=len(h),
                                    source=seen[0][0], source_products=len(seen),
                                    excluded=[q for _,q in excluded], source_shift=float(transfer.shift),
                                    local_shift=float(local.shift) if local else None,
                                    source_exact=str(transfer.shift), local_exact=str(local.shift) if local else None))
                parent_cut, child_cut = (cuts[d+"/"+p,j] for j in (PARENT,arm))
                for (s,kind), n in sorted(query[d,p].items()):
                    pred, detail = forecast(transfer, a, h, s)
                    # Target normal children only enter the same-product reference and verification.
                    truth = direct(b, h, s)
                    old = pred["identity"]
                    check(truth == (s > child_cut) and old == (s > parent_cut), "direct alarm")
                    pred["local_mean"] = local.shift_alarm(a,h,s) if local else old
                    check(list(pred) == list(METHODS), "arms")
                    detail = {k: str(v) if isinstance(v, Fraction) else v for k,v in detail.items()}
                    scores.append(dict(dataset=d, product=p, arm=arm, size=kind, score=repr(s),
                                       n=n, truth=truth, **pred, **detail))
                    for method, answer in pred.items():
                        c = contribution(old, truth, answer, n)
                        for product_ in (p, "*"):
                            for size in (kind, "all"):
                                table[d,product_,arm,size,method].update(c)
            for (ds,kind), n in expected.items():
                if ds == target:
                    for m in METHODS:
                        check(table[ds,"*",arm,kind,m]["n"] == n, "H population")
    return list(pool_rows(table)), origins, scores


def main(path):
    state = st.get(path)
    ids, obs, cuts, checks = data(state)
    reports, origins, scores = analyze(ids, obs, cuts)
    out = path.parent/"out"
    out.mkdir()
    output(out,"pooled",(r for r in reports if r["product"] == "*"))
    output(out,"products",(r for r in reports if r["product"] != "*"))
    output(out,"sources",origins)
    output(out,"scores",scores)
    write(out/"summary.json", dict(parent=PARENT, arms=CHILD, methods=METHODS, sources=state["receipts"],
          samples=state["samples"], checked=checks, rows=len(obs), score_groups=len(scores),
          outputs={k:st.sha(out/k) for k in FILES[1:]}))
    print("validated", len(obs), "rows,", len(scores), "directional checks", checks, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
