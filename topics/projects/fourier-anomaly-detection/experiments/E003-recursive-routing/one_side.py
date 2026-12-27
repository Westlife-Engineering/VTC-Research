"""Paired diagnostics when one branch changes and the alarm cutoff is shared."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import os
from pathlib import Path
import struct
import sys

import impact
from paired import check, label, manifests, records, write
from runio import product
import study as st
from tables import output


OUTPUTS = ["summary.json", "branches.csv", "products.csv", "thresholds.csv"]
SIZES = ("normal", "tiny", "other", "calibration")
ENDPOINTS = {"tiny_recall": ("tiny",), "recall": ("tiny","other"), "fpr": ("normal",)}
BRANCHES = ("L", "H")


def config(score, tag, pairs, changed):
    base = st.get(st.E/"configs"/(score+".json"))
    check(base["name"] == score and base["program"] == "paired.py"
          and base["samples"] == ["A","calibration"] and changed in BRANCHES, "score configuration")
    pairs = [list(pair) for pair in pairs]
    check(pairs and all(len(p) == 2 and p[0] != p[1] for p in pairs)
          and len(set(map(tuple,pairs))) == len(pairs), "one-side pairs")
    return dict(name=tag, kind="analysis", program="one_side.py", decision=base["decision"],
                score=score, parents=[score,*base["pred"]], pred=base["pred"], samples=base["samples"],
                pairs=pairs, changed=changed, outputs=OUTPUTS, reserve_bytes=100_000_000,
                code=["impact.py","tables.py","paired.py","test_one_side.py","ONE_SIDE.md"])


def registry(state):
    cfg = state["config"]
    tag, pred = cfg["score"], cfg["pred"]
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and cfg["kind"] == "analysis"
          and cfg["changed"] in BRANCHES and cfg["parents"] == [tag,*pred]
          and cfg["samples"] == ["A","calibration"], "wrong diagnostic")
    paths = [st.manifest(s) for s in cfg["samples"]]
    check(state["samples"] == {p.stem:st.sha(p) for p in paths}, "manifest drift")
    ids = manifests(*paths)
    root, score, status, _ = st.info(tag)
    check(score["config"]["program"] == "paired.py" and score["config"]["pred"] == pred
          and score["samples"] == state["samples"], "score source drift")
    parents, receipts, sources = [root.name], {tag:status["receipt"]}, []
    for name in pred:
        st.check_stop()
        run, frozen, accepted, files = st.info(name)
        check(accepted["receipt"] == score["receipts"][name] and run.name in score["parents"]
              and all(frozen["samples"][k] == v for k,v in state["samples"].items()), "prediction lineage")
        selected = [p for p in files if Path(p).name == "predictions.jsonl"]
        check(selected, "missing predictions")
        parents.append(run.name)
        receipts[name] = accepted["receipt"]
        sources.extend(selected)
    check(parents == state["parents"] and receipts == state["receipts"], "receipt drift")
    summary = st.get(st.path_for(tag,"out/summary.json"))
    design = summary["design"]
    check(summary["split"] == "A" and all(p in design["pairs"] for p in cfg["pairs"]), "missing scored pair")
    return ids, sources, summary, st.get(st.path_for(tag,"out/details.json"))


@dataclass(slots=True)
class Observation:
    value: impact.Value
    gate: tuple
    logits: tuple
    coverage: float | None


def parse(r, item, budget):
    check((r["role"], r["id"], r["sha256"]) == (item["role"], item["id"], item["sha256"])
          and all(r[k] == item[k] for k in ("label","tiny","group_id","dataset","product") if k in r),
          "sample identity")
    order = r["order"]
    check(r["k"] == budget == len(order) == len(r["selected"]) and budget in (72,192)
          and all(type(i) is int and 0 <= i < 576 for i in order)
          and r["selected"] == sorted(set(order)), "selection budget")
    check(r["branch"] in BRANCHES and r["signals"] and all(math.isfinite(v) for v in r["signals"].values())
          and r["score"] == r["yes"] - r["no"] and math.isfinite(r["score"]), "gate or score")
    value = impact.Value.parse(r)
    # Keep the entire ordered list losslessly. The selected set is an exact 576-bit integer.
    value.order = struct.pack(f"<{budget}H", *order)
    if item["label"]:
        ids, areas = item["target"]
        hits = [j for j,i in enumerate(ids) if value.selection & (1 << i)]
        check(value.defect == len(ids) > 0 and value.hit == len(hits)
              and r["coverage"] == sum(areas[j] for j in hits)/sum(areas), "mask mismatch")
    else:
        check(value.hit is value.defect is r["coverage"] is None, "normal mask")
    return Observation(value, (r["maps_sha"], sorted(r["signals"].items())),
                       (r["yes"],r["no"]), r["coverage"])


def read(ids, files, budgets, arms):
    signatures, obs = {}, {}
    for i,r in enumerate(records(files)):
        if i % 10000 == 0:
            st.check_stop()
        sid, arm = r["id"], r["arm"]
        check(sid in ids, "foreign sample")
        if arm not in arms:
            continue
        signature = tuple(r[k] for k in ("visual_hash","ids_hash","mask_hash","position_hash_full",
                                          "grid","n","text_rows"))
        check(signatures.setdefault(sid, signature) == signature and (sid,arm) not in obs, "query or duplicate")
        obs[sid,arm] = parse(r, ids[sid], budgets[arm])
    check(len(obs) == len(ids)*len(arms), "missing sample or arm")
    return obs


def compare(item, candidate, reference, cut, parent_cut, changed):
    x, y = candidate.value, reference.value
    check(x.branch == y.branch and candidate.gate == reference.gate
          and x.visual == y.visual and x.defect == y.defect and len(x.order) == len(y.order), "gate drift")
    same_set = x.selection == y.selection
    fixed, actual, parent = x.score > parent_cut, x.score > cut, y.score > parent_cut
    if x.branch != changed:
        check(x.order == y.order and same_set and fixed == parent, "untouched branch changed")
    if same_set:
        check(x.score == y.score and candidate.logits == reference.logits and x.position == y.position
              and x.hit == y.hit and candidate.coverage == reference.coverage, "identical LM input drift")
    anomaly = bool(item["label"])
    c = impact.attributes(x,y,cut,parent_cut,anomaly)
    c.update(fixed_alarm=fixed, fixed_rescued=fixed != parent and fixed == anomaly,
             fixed_lost=fixed != parent and fixed != anomaly,
             threshold_rescued=actual != fixed and actual == anomaly,
             threshold_lost=actual != fixed and actual != anomaly,
             ref_equal=y.score == parent_cut, fixed_equal=x.score == parent_cut, equal=x.score == cut,
             same_score_flip=x.score == y.score and parent != actual,
             same_score_rescued=x.score == y.score and c["rescued"],
             same_score_lost=x.score == y.score and c["lost"],
             tie_flip=(parent != actual and (y.score == parent_cut or x.score == cut)),
             ref_all=anomaly and y.hit == y.defect, all_hit=anomaly and x.hit == x.defect,
             ref_any=bool(y.hit), any_hit=bool(x.hit), hit_count_change=x.hit != y.hit,
             coverage_change=candidate.coverage != reference.coverage)
    mask = sum(1 << j for j in item["target"][0]) if anomaly else 0
    c.update(mask_change=bool((x.selection ^ y.selection) & mask),
             mask_added=(x.selection & ~y.selection & mask).bit_count(),
             mask_removed=(y.selection & ~x.selection & mask).bit_count())
    return c


def aggregate(ids, obs, pairs, cuts, changed):
    pooled, by_product = defaultdict(Counter), defaultdict(Counter)
    for sid, item in ids.items():
        size = "calibration" if item["role"] == "calibration" else label(item)
        ds, p = item["dataset"], item["product"]
        key = product(item)
        for a,b in pairs:
            x, y = obs[sid,a], obs[sid,b]
            diff = compare(item, x, y, cuts[key,a], cuts[key,b], changed)
            pooled[ds,a,b,x.value.branch,size].update(diff)
            by_product[ds,p,a,b,x.value.branch,size].update(diff)
    return pooled, by_product


def verify(table, summary, pairs, prefix=()):
    """Match strict cutoff point effects and both directions, including empty products."""
    expected = {(*key[:len(prefix)+1],a,b) for key in table for a,b in pairs}
    checked = 0
    for row in summary["pairs"]:
        ds, a, b = row["dataset"], row["candidate"], row["reference"]
        if ds == "equal" or (a,b) not in pairs:
            continue
        group = (ds, *prefix, a, b)
        check(group in expected, "unexpected or repeated comparison")
        expected.remove(group)
        for endpoint, sizes in ENDPOINTS.items():
            c = Counter()
            for branch in BRANCHES:
                for size in sizes:
                    c.update(table.get((*group,branch,size), {}))
            n = c["images"]
            check(row["transitions"][endpoint] == dict(n=n, rescued=c["rescued"], lost=c["lost"]),
                  "Sxx transitions")
            for alarm, label_key, result in (("alarm","",row), ("fixed_alarm","fixed_",row["fixed_threshold"])):
                delta = c[alarm] - c["ref_alarm"]
                sign = -1 if endpoint == "fpr" else 1
                check(delta == sign*(c[label_key+"rescued"] - c[label_key+"lost"]), "alarm accounting")
                point = result[endpoint]["point"]
                check((not n and point is None) or (n and abs(100*delta/n-point) < 1e-10), "Sxx point")
            checked += 1
    check(not expected, "missing scored pairs")
    return checked


def tails(products, table, pairs, cuts):
    for rec in products:
        ds, p, n = rec["dataset"], rec["product"], rec["calibration"]
        tag = ds+"/"+p
        for a,b in pairs:
            x, y = cuts[tag,a], cuts[tag,b]
            row = dict(dataset=ds, product=p, candidate=a, reference=b, n=n, rank=n-n//20,
                       nominal_tail=n//20, ref_cut=y, cut=x, cut_delta=x-y)
            total = Counter()
            for branch in BRANCHES:
                c = table.get((ds,p,a,b,branch,"calibration"), Counter())
                total.update(c)
                for k in ("images","ref_alarm","fixed_alarm","alarm","ref_equal","fixed_equal","equal",
                          "fixed_rescued","fixed_lost","rescued","lost","same_score_flip"):
                    row[branch+"_"+k] = int(c[k])
            check(total["images"] == n, "calibration coverage")
            for pre in ("ref_", ""):
                gt, eq = total[pre+"alarm"], total[pre+"equal"]
                check(gt <= n//20 < gt+eq, "invalid strict calibration tail")
                row[pre+"slack"] = n//20-gt
            yield row


def export(table, pairs, changed, *, products=False):
    names = ("dataset","product") if products else ("dataset",)
    fields = set().union(*(c.keys() for c in table.values()))
    for prefix in sorted({k[:len(names)] for k in table}):
        for a,b in pairs:
            for branch in BRANCHES:
                for size in SIZES:
                    c = table.get((*prefix,a,b,branch,size), Counter())
                    n = c["images"]
                    r = dict(zip(names,prefix), candidate=a, reference=b, branch=branch, size=size,
                             intervened=int(branch == changed), images=n)
                    for field in sorted(fields - {"images"}):
                        if field in ("score_delta","abs_delta","displaced","risk_delta"):
                            r["mean_"+field] = c[field]/n if n else None
                        else:
                            r[field] = int(c[field])
                    yield r


def main(path):
    state = st.get(path)
    cfg = state["config"]
    ids, sources, summary, details = registry(state)
    pairs = [tuple(p) for p in cfg["pairs"]]
    arms = sorted({a for p in pairs for a in p})
    obs = read(ids, sources, summary["design"]["budgets"], arms)
    products = details["products"]
    check(len(products) == len({product(r) for r in products})
          and {product(r) for r in products} == {product(r) for r in ids.values()}, "Sxx products")
    cuts = impact.thresholds(ids, details, {k:r.value for k,r in obs.items()}, arms)
    pooled, by_product = aggregate(ids, obs, pairs, cuts, cfg["changed"])
    checked = verify(pooled, summary, pairs)
    local = 0
    for rec in products:
        sub = {k:v for k,v in by_product.items() if k[:2] == (rec["dataset"],rec["product"])}
        local += verify(sub, rec, pairs, (rec["product"],))
    threshold_rows = list(tails(products, by_product, pairs, cuts))
    out = path.parent/"out"
    out.mkdir()
    output(out,"branches",export(pooled,pairs,cfg["changed"]))
    output(out,"products",export(by_product,pairs,cfg["changed"],products=True))
    # Preserve exact distinctions when adjacent cutoff values round to the same display precision.
    output(out,"thresholds",({k:repr(v) if isinstance(v,float) else v for k,v in r.items()}
                             for r in threshold_rows))
    write(out/"summary.json", dict(score=cfg["score"], changed=cfg["changed"], pairs=pairs, images=len(ids),
          samples=state["samples"], inputs=state["receipts"], verified_thresholds=len(cuts),
          verified_endpoints=checked, product_endpoints=local, thresholds=threshold_rows,
          outputs={k:st.sha(out/k) for k in OUTPUTS[1:]}))
    print("validated", len(obs), "rows and", checked, "dataset endpoints", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
