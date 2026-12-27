"""D139j. Recheck S139 and inspect where the handoff changes scores and decisions."""
from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path
import sys
from typing import NamedTuple

import numpy as np

import depth_plan as d
import packed_drift as drift
import paired as p
from paired import check


TABLES = ("pairs", "retention", "ordering", "cuts", "effects")
ROUTE = d.LAYOUTS["R"]
PARENT = {d.arm(l, m): b for l, b in d.LAYOUTS.items() for m in d.modes(l)}
PLANS = {d.arm(l, m): d.schedule(l, m) for l in d.LAYOUTS for m in d.modes(l)}
MATCH = {d.arm(l, f"stop{k}"): d.arm(l, f"thin{k}") for l in ("R", "A") for k in d.DEPTHS}
FOCUS = [*PARENT.items(), *MATCH.items()]
METRICS = dict(tiny="tiny_recall", all="recall", normal="fpr")
AUC = "macro_auroc"


def config(name="D139j", job="R139", score="S139"):
    parents = [*d.PARENTS, "R105", job, score]
    check(len(set(parents+[name])) == len(parents)+1, parents)
    return dict(name=name, kind="analysis", program="depth_effects.py", decision="DEPTH_EFFECTS.md",
                code=["test_depth_effects.py", "depth_plan.py", "stage_depth.py", d.DOC, "packed_drift.py",
                      "paired.py", "STATS.md", "reference_tables.py", "tables.py"],
                parents=parents, pred=parents[:-1], samples=["A", "calibration"],
                pairs=[list(pair) for pair in FOCUS],
                outputs=["summary.json", *(k+".csv" for k in TABLES)], reserve_bytes=100_000_000)


class Value(NamedTuple):
    score: float
    branch: str


class Obs(NamedTuple):
    product: str
    size: str
    branch: str      # original R69 on this image, including for A and F
    old: float
    new: float
    calls: tuple     # score/cut: ref/ref, new/ref, ref/new, new/new


def collect(ids, streams, job="R139", stop=lambda: None):
    allowed = {"R01": {"P61-160510"}, "R105": {d.REPLAY}, job: set(d.ARMS)}
    for layout, a in d.LAYOUTS.items():
        allowed.setdefault(d.SOURCE[layout], set()).add(a)
    check(set(allowed) == set(streams), "source set")
    values = {a: {} for a in d.NAMES}
    ignored = Counter()
    for tag, stream in streams.items():
        for j, r in enumerate(stream):
            if j % 4096 == 0:
                stop()
            i, a = r["id"], r["arm"]
            key = (tag, i, a)
            check(i in ids, key)
            if a not in allowed[tag]:
                check(tag != job and a not in values, key)
                ignored[a] += 1
                continue
            check(i not in values[a] and all(ids[i][k] == r[k] for k in ("role", "sha256")), key)
            s, y, n, b = (r[k] for k in ("score", "yes", "no", "branch"))
            check(all(type(v) in (float, int) and math.isfinite(v) for v in (s, y, n))
                  and max(y, n) <= 0 and s == y-n and isinstance(b, str) and b, key)
            if tag == job:
                check(r["selected"] == [] and r["hit"] is r["defect"] is r["coverage"] is None, key)
                check(r["schedule"] == PLANS[a] and len(r["initial_cells"]) == PLANS[a]["visual"], key)
            values[a][i] = Value(s, b)
    check(all(rows.keys() == ids.keys() for rows in values.values()), "incomplete prediction")
    for i in ids:
        check(values[ROUTE][i].branch in ("H", "L") and values[d.REPLAY][i].branch == "none"
              and all(values[d.LAYOUTS[l]][i].branch == "single" for l in ("F", "A")), i)
        check(all(values[a][i].branch == values[b][i].branch for a, b in PARENT.items()), (i, "branch"))
    return values, ignored


def _mean(xs):
    return math.fsum(xs)/len(xs) if xs else None


def _rho(rows):
    # Pearson correlation of midranks. Exact raw ties are never broken by ID.
    def centered(x):
        _, inv, n = np.unique(x, return_inverse=True, return_counts=True)
        return (2*n.cumsum()-n-len(x))[inv].astype(float)
    x = centered([v.old for v in rows])
    y = centered([v.new for v in rows])
    den = math.sqrt(float(x @ x)*float(y @ y))
    return float(x @ y)/den if den else None


def _selected(rows, size):
    return [v for v in rows if v.size == size or (size == "all" and v.size != "normal")]


def retention(rows, size, product=False):
    vals = _selected(rows, size)
    delta = [v.new-v.old for v in vals]
    blocks = p.bucket(vals, lambda v: v.product)
    rs = [r for g in blocks.values() if (r := _rho(g)) is not None]
    return dict(**drift.alarms(vals, size), products=len(blocks), rho_products=len(rs),
                rho=_mean(rs), ref_mean=_mean([v.old for v in vals]) if product else None,
                mean=_mean([v.new for v in vals]) if product else None,
                delta=_mean(delta), mae=_mean(list(map(abs, delta))),
                equal=sum(x == 0 for x in delta), up=sum(x > 0 for x in delta))


def ordering(rows, size, pos="*", neg="*"):
    """Within-product two-image ordering. Rows are matched images across the two arms."""
    counts = np.zeros((3, 3), np.int64)   # loss/tie/win, reference by candidate
    before, after, rs = [], [], []
    for block in p.bucket(rows, lambda v: v.product).values():
        a = [v for v in _selected(block, size) if pos == "*" or v.branch == pos]
        b = [v for v in block if v.size == "normal" and (neg == "*" or v.branch == neg)]
        if not a or not b:
            continue

        def wins(field):
            x = np.asarray([getattr(v, field) for v in a])[:, None]
            y = np.asarray([getattr(v, field) for v in b])[None, :]
            return (x > y).astype(np.int8)*2 + (x == y)

        old, new = wins("old"), wins("new")
        before.append(50*old.mean())
        after.append(50*new.mean())
        counts += np.bincount((3*old+new).ravel(), minlength=9).reshape(3, 3)
        rho = _rho(a+b)
        if rho is not None:
            rs.append(rho)
    c = counts.tolist()
    pairs = int(counts.sum())
    gain = c[0][2]+(c[0][1]+c[1][2])/2
    loss = c[2][0]+(c[1][0]+c[2][1])/2
    return dict(size=size, positive_branch=pos, normal_branch=neg, products=len(before), pairs=pairs,
                rho_products=len(rs), rho=_mean(rs), ref_auc=_mean(before), auc=_mean(after),
                macro_pp=_mean([y-x for x, y in zip(before, after)]),
                ref_ties=sum(c[1]), ties=sum(row[1] for row in c), gain=gain, loss=loss,
                pair_pp=100*(gain-loss)/pairs if pairs else None)


def _interval(v, point):
    drift._point(v["point"], point)
    check(0 <= v["valid"] <= p.REPS and
          (v["lo"] <= v["hi"] if v["valid"] else v["lo"] is v["hi"] is None), v)
    return {k: v[k] for k in ("point", "lo", "hi", "valid")}


def _shape(a):
    if a in PLANS:
        return PLANS[a]
    k = 576 if a == "Full" else 192
    return dict(visual=k, cut=28, projected=k+37, visual_layer_rows=k*28,
                lm_layer_rows=(k+37)*28, lm_dense_pairs=(k+37)**2*28)


def _rule(metric, parent, delta):
    if delta is None:
        return None
    if metric == "tiny_recall" and not parent:
        return delta > 0
    return delta <= 1+1e-10 if metric == "fpr" else delta >= -2-1e-10


def _proof(tables, ds, a, b, rows, evidence, leave):
    meta = dict(dataset=ds, candidate=a, reference=b)
    item = drift._one(evidence["pairs"], **meta)
    counts = {z: drift.alarms(rows, z) for z in METRICS}
    drift._check_score(evidence, ds, a, b, counts)
    rank = ordering(rows, "all")
    for arm, key in ((a, "auc"), (b, "ref_auc")):
        q = drift._one(evidence["quality"], dataset=ds, arm=arm)
        check(q["denominator"][AUC] == rank["products"], (a, b, ds))
        drift._point(q[AUC]["point"], rank[key])
    drift._point(item[AUC]["point"], rank["macro_pp"])
    if (a, b) not in FOCUS:
        return
    parent = b == PARENT[a]
    if not parent:
        check(MATCH[a] == b and PLANS[a]["visual_layer_rows"] == PLANS[b]["visual_layer_rows"], a)
    check(Counter(v["removed"] for v in leave) == Counter(set(v.product for v in rows)), meta)
    blocks = p.bucket(rows, lambda v: v.product)
    for z, metric in METRICS.items():
        v = counts[z]
        fixed = _interval(item["fixed_threshold"][metric], v["fixed_pp"])
        own = _interval(item[metric], v["own_pp"])
        endpoint = own["hi" if metric == "fpr" else "lo"]
        point_ok = _rule(metric, parent, v["own_pp"])
        omits = []
        for r in leave:
            removed = drift.alarms(blocks[r["removed"]], z)
            n = v["images"] - removed["images"]
            net = v["own_alarm"] - v["ref_alarm"] - removed["own_alarm"] + removed["ref_alarm"]
            drift._point(r[metric], 100*net/n if n else None)
            if n:
                omits.append(100*net/n)
        tables["pairs"].append(dict(**meta, metric=metric,
            contrast="parent" if parent else "stop_thin", **PLANS[a],
            **{"ref_"+k: t for k, t in _shape(b).items()},
            **own, **{"fixed_"+k: t for k, t in fixed.items()},
            **{k: v[k] for k in ("images", "ref_alarm", "own_alarm", "fixed_alarm", "own_rescued",
                                  "own_lost", "fixed_rescued", "fixed_lost")},
            point_ok=point_ok, bound_ok=_rule(metric, parent, endpoint),
            omit_valid=len(omits), omit_min=min(omits, default=None), omit_max=max(omits, default=None),
            omit_flip=sum(_rule(metric, parent, x) != point_ok for x in omits),
            omit_sign_flip=sum(x*v["own_pp"] < 0 for x in omits),
            flags="|".join(item["guard"][metric]["flags"])))
    for size in ("tiny", "other", "all"):
        for pos, neg in (("*", "*"), ("L", "L"), ("H", "H"), ("L", "H"), ("H", "L")):
            v = ordering(rows, size, pos, neg)
            ci = _interval(item[AUC], v["macro_pp"]) if size == "all" and pos == "*" else {}
            tables["ordering"].append(dict(**meta, **v, **{k: ci.get(k) for k in ("lo", "hi", "valid")}))


def _effects(ds, evidence):
    for factor, arms in d.FACTORS.items():
        q = [drift._one(evidence["quality"], dataset=ds, arm=a) for a in arms]
        for metric in (*METRICS.values(), AUC):
            u, v, x, y = (r[metric]["point"] for r in q)
            diffs = {"first": ((v-u)+(y-x))/2, "second": ((x-u)+(y-v))/2,
                     "interaction": (y-x)-(v-u)}
            for effect, diff in diffs.items():
                obs = drift._one(evidence["effects"], dataset=ds, factorial=factor, effect=effect)
                yield dict(dataset=ds, factorial=factor, effect=effect, metric=metric,
                           **_interval(obs[metric], diff))


def analyze(ids, values, summary, details, stop=lambda: None):
    tables = {k: [] for k in TABLES}
    design = summary["design"]
    p.design(design)
    check(design["arms"] == d.NAMES and design["pairs"] == list(map(list, d.PAIRS))
          and design["factorials"] == d.FACTORS and set(FOCUS) <= set(d.PAIRS), "S139 design")
    check((summary["split"], summary["resamples"], summary["seed"]) == ("A", 2000, 42), "S139")
    groups = p.bucket(ids.values(), p.product)
    leave = p.bucket(details["leave_product"], lambda v: (v["dataset"], v["candidate"], v["reference"]))
    check(Counter(map(p.product, details["products"])) == Counter(groups.keys()), "products")
    for ds in sorted({k[0] for k in groups}):
        samples, cuts = {}, {}
        for dataset, prod in sorted(groups):
            if dataset != ds:
                continue
            stop()
            proof = drift._one(details["products"], dataset=ds, product=prod)
            group = groups[ds, prod]
            cal = [v["id"] for v in group if v["role"] == "calibration"]
            samples[prod] = [v for v in group if v["role"] == "A"]
            check(samples[prod] and len(cal) == proof["calibration"] > 0, (ds, prod))
            for arm in d.NAMES:
                x = [values[arm][i] for i in cal]
                cut = cuts[prod, arm] = drift._cut(x)
                check(cut == proof["thresholds"][arm]["point"], (ds, prod, arm, cut))
                tables["cuts"].append(dict(dataset=ds, product=prod, arm=arm, calibration=len(x),
                    cut=cut, tied=sum(z.score == cut for z in x), above=sum(z.score > cut for z in x),
                    mean=_mean([z.score for z in x])))
        for a, b in d.PAIRS:
            stop()
            rows = []
            focus = (a, b) in FOCUS
            meta = dict(dataset=ds, candidate=a, reference=b)
            for prod, sample in samples.items():
                t, u = cuts[prod, b], cuts[prod, a]
                block = []
                for v in sample:
                    i = v["id"]
                    old, new = values[b][i].score, values[a][i].score
                    block.append(Obs(prod, p.label(v), values[ROUTE][i].branch, old, new,
                                     (old > t, new > t, old > u, new > u)))
                rows.extend(block)
                if focus:
                    for size in (*METRICS, "other"):
                        tables["retention"].append(dict(**meta, product=prod, branch="*",
                                                        **retention(block, size, True)))
            _proof(tables, ds, a, b, rows, summary, leave[ds, a, b])
            if focus:
                for branch in ("*", "L", "H"):
                    part = [v for v in rows if branch == "*" or v.branch == branch]
                    for size in (*METRICS, "other"):
                        tables["retention"].append(dict(**meta, product="ALL", branch=branch,
                                                        **retention(part, size)))
        tables["effects"].extend(_effects(ds, summary))
    return tables


def main(path):
    import study as st
    path = Path(path)
    state = st.get(path)
    cfg = state["config"]
    job, score = cfg["parents"][-2:]
    check(cfg == config(state["name"], job, score), "study configuration")
    manifests = [st.manifest(k) for k in cfg["samples"]]
    check({k: st.sha(st.manifest(k)) for k in cfg["samples"]} == state["samples"], "manifest drift")
    ids = p.manifests(*manifests)
    check(Counter((s["dataset"], s["role"]) for s in ids.values()) ==
          {("MVTec", "A"): 865, ("MVTec", "calibration"): 2908,
           ("VisA", "A"): 1516, ("VisA", "calibration"): 6932}, "not complete A + calibration")
    sources, paths = {}, []
    for tag, run in zip(cfg["parents"], state["parents"], strict=True):
        root, frozen, status, files = st.info(tag)
        check(root.name == run and status["receipt"] == state["receipts"][tag]
              and frozen["samples"] == state["samples"], tag)
        if tag == score:
            s = frozen["config"]
            check(s["program"] == "paired.py" and s["parents"] == s["pred"] == cfg["pred"]
                  and frozen["parents"] == state["parents"][:-1]
                  and frozen["code"]["paired.py"] == state["code"]["paired.py"]
                  and all(frozen["receipts"][k] == state["receipts"][k] for k in cfg["pred"]), score)
        else:
            if tag == job:
                c = frozen["config"]
                check(c["stage"] == d.STAGE and c["level"] == "complete" and c["schedule"] == PLANS
                      and set(c["arms"]) == set(d.ARMS), tag)
            check(files and all(Path(f).name == "predictions.jsonl" for f in files), tag)
            paths.extend(files)
            sources[tag] = p.records(files)
    audit, summary, details = (st.get(st.path_for(score, "out/"+k+".json"))
                               for k in ("audit", "summary", "details"))
    check(audit["scorer"]["sha256"] == state["code"]["paired.py"] and
          [r["path"] for r in audit["inputs"][1:]] == [str(Path(v).resolve()) for v in [*manifests, *paths]],
          "paired sources")
    values, ignored = collect(ids, sources, job, st.check_stop)
    check(ignored == summary["ignored_prediction_rows"], "ignored arms")
    result = analyze(ids, values, summary, details, st.check_stop)
    out = path.parent/"out"
    out.mkdir()
    for key, rows in result.items():
        with (out/(key+".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    st.put(out/"summary.json", dict(receipts=state["receipts"], samples=state["samples"],
           pairs=cfg["pairs"], verified=len(d.PAIRS), images=len(ids), score=score, split="A",
           rows={k: len(v) for k, v in result.items()}), new=True)


def export(tag):
    from reference_tables import Export
    ex = Export(tag)
    check(ex.source(tag, "summary.json")["pairs"] == [list(pair) for pair in FOCUS], tag)
    for k in TABLES:
        ex.add(k, ex.source(tag, k+".csv"))
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(sys.argv[2])
    else:
        main(sys.argv[1])
