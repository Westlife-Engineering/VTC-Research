"""D144j. A-only paired distances conditional on the two fixed draws and S138 cuts."""
from collections import Counter
import csv
import math
from pathlib import Path
import sys

import numpy as np

import paired as p
from paired import check

BASE = {"R": "r94_11", "A": "ag_random_16"}
CONDITIONS = ("OO", "OP", "PO", "PP", "OC1", "OU1", "OC2", "OU2")
ARMS = {f"w144_{a}_{c}": (b, c) for a, b in BASE.items() for c in CONDITIONS}
TABLES = ("effects", "leave_one", "alarms")
PRIMARY = ("S-F", "C-N", "U-C")


def config(name="D144j", job="R144", index="D144i", score="S138"):
    check(len({name, job, index, score}) == 4, "repeated study")
    return dict(name=name, kind="analysis", program="packed_swap_effects.py",
                decision="records/R144.md", parents=[index, score, job], pred=[job], samples=["A"],
                code=["test_packed_swap_effects.py", "packed_swap.py", "stage_packed_swap.py",
                      "paired.py", "STATS.md", "tables.py", "reference_tables.py"],
                outputs=["summary.json", *(t+".csv" for t in TABLES)], reserve_bytes=300_000_000)


def _mask(sel):
    check(type(sel) is list and len(sel) == 192 and
          all(type(i) is int and 0 <= i < 576 for i in sel) and sel == sorted(set(sel)), "not 192 sorted cells")
    return sum(1 << i for i in sel)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _check_set(r, src, key):
    """Masks are 576-bit sets. C and U share the replacement set within a draw."""
    check(set(r) == set(CONDITIONS), (key, "missing arm"))
    sel = {c: v[0] for c, v in r.items()}
    o, q = sel["OO"], sel["PP"]
    m = (o & ~q).bit_count()
    check(sel["PO"] == o and sel["OP"] == q and all(v[1] == m for v in r.values()), (key, "design"))
    for i in ("1", "2"):
        c, u = sel["OC"+i], sel["OU"+i]
        extra = c & ~o
        check(c & o == o & q and not extra & q and u & ~o == extra and extra.bit_count() == m,
              (key, i, "swap geometry"))
    for k in ("O", "P"):
        check(_mask(src[k]["selected"]) == sel[k+k] and _finite(src[k]["score"])
              and src[k]["score"] == r[k+k][2], (key, k, "index"))
    seen = {}
    for c, (cells, _, score) in r.items():
        check(seen.setdefault((c[0], cells), score) == score, (key, c, "same input changed score"))
    return (m, *(r[c][2] for c in CONDITIONS))


def collect(ids, records, index, stop=lambda: None):
    check(index["trigger"] is True and ids.keys() == index["rows"].keys(), "D144i scope")
    gathered = {(sid, b): {} for sid in ids for b in BASE.values()}
    for j, r in enumerate(records):
        if not j % 2048:
            stop()
        sid, arm = r["id"], r["arm"]
        check(sid in ids and arm in ARMS, (sid, arm))
        b, c = ARMS[arm]
        a = gathered[sid, b]
        check(r["base"] == b and r["condition"] == c and c not in a and type(r["k"]) is int and r["k"] == 192
              and r["sha256"] == ids[sid]["sha256"] == index["rows"][sid]["sha256"]
              and r["role"] == ids[sid]["role"] == "A" and type(r["m"]) is int and _finite(r["score"]),
              (sid, arm, "identity/duplicate/budget/score"))
        a[c] = _mask(r["selected"]), r["m"], r["score"]
    return {(sid, b): _check_set(a, index["rows"][sid]["arms"][b], (sid, b))
            for (sid, b), a in gathered.items()}


def distances(z):
    # N uses the packed selection at fixed original features. Seed labels
    # are fixed pairs of interventions, never replicated as independent images.
    oo, op, po, pp, oc1, ou1, oc2, ou2 = z.T
    so, sp = abs(op-oo), abs(pp-po)
    fo, fp = abs(po-oo), abs(pp-op)
    s, f = (so+sp)/2, (fo+fp)/2
    c1, u1, c2, u2 = abs(oc1-oo), abs(ou1-oo), abs(oc2-oo), abs(ou2-oo)
    c, u = (c1+c2)/2, (u1+u2)/2
    return {"S-F": s-f, "C-N": c-so, "U-C": u-c, "S": s, "F": f, "total": abs(pp-oo),
            "S_O": so, "S_P": sp, "F_O": fo, "F_P": fp, "S_O-F_O": so-fo, "S_P-F_P": sp-fp,
            "N": so, "C": c, "U": u, "C1": c1, "C2": c2, "U1": u1, "U2": u2,
            "C1-N": c1-so, "C2-N": c2-so, "U1-C1": u1-c1, "U2-C2": u2-c2}


def _effects(out, meta, rows, w, keep, m, measures):
    cols = list(measures)
    x = np.column_stack(list(measures.values()))[keep]
    ww = w[:, keep]
    counts = ww.sum(1)
    v = p.divide(ww @ x, counts[:, None])
    n = int(counts[0])
    selected = [r for r, flag in zip(rows, keep) if flag]
    prod = np.array([r["product"] for r in selected], dtype=object)
    changed = int(np.count_nonzero(m[keep]))
    support = dict(n=n, groups=len({r["group_id"] for r in selected}), products=len(set(prod)),
                   changed=changed, changed_pct=100*changed/n if n else None,
                   mean_m=float(m[keep].mean()) if n else None,
                   swapped_pct=100*float(m[keep].sum())/(192*n) if n else None)
    for j, metric in enumerate(cols):
        out["effects"].append(dict(**meta, **support, measure=metric, **p.interval(v[:, j]),
                                   positive=int((x[:, j] > 0).sum()), negative=int((x[:, j] < 0).sum()),
                                   tied=int((x[:, j] == 0).sum())))
    if meta["group"] in ("all", "changed"):
        for name in sorted({r["product"] for r in rows}):
            part = x[prod != name]
            row = dict(**meta, omitted=name, n=len(part), removed=n-len(part))
            for j, k in enumerate(cols):
                value = math.fsum(part[:, j])/len(part) if len(part) else None
                row[k] = value
                if k in PRIMARY:
                    row[k+"_reversed"] = int(value*v[0, j] < 0) if len(part) else None
            out["leave_one"].append(row)


def _alarms(out, meta, w, keep, labels, calls):
    for metric, mask in zip(p.LIMIT, (labels == "tiny", labels != "normal", labels == "normal"), strict=True):
        flag = keep & mask
        base = calls[flag, 0]
        rest = calls[flag, 1:]
        up = (rest & ~base[:, None]).sum(0)
        down = (~rest & base[:, None]).sum(0)
        ww = w[:, flag]
        delta = rest.astype(float)-base[:, None]
        pp = 100*p.divide(ww @ delta, ww.sum(1)[:, None])
        for j, cond in enumerate(CONDITIONS[1:]):
            a, b = int(up[j]), int(down[j])
            good, bad = (b, a) if metric == "fpr" else (a, b)
            ci = p.interval(pp[:, j])
            out["alarms"].append(dict(**meta, condition=cond, metric=metric, n=len(base),
                                      ref_alarm=int(base.sum()), alarm=int(rest[:, j].sum()),
                                      up=a, down=b, rescued=good, lost=bad, alarm_pp=ci.pop("point"), **ci))


def _check_score(row, base, samples, values, cut):
    # Compare only S138 points. S138 resamples calibration, this study never does.
    quality, = [r for r in row["quality"] if r["arm"] == base]
    pair, = [r for r in row["pairs"] if (r["candidate"], r["reference"]) == ("packed__"+base, base)]
    for metric, sizes in zip(p.LIMIT, ({"tiny"}, {"tiny", "other"}, {"normal"}), strict=True):
        selected = [values[r["id"], base] for r in samples if p.label(r) in sizes]
        n = len(selected)
        # values starts with m, then the eight scores in CONDITIONS order.
        ref = sum(v[1+CONDITIONS.index("OO")] > cut for v in selected)
        alt = sum(v[1+CONDITIONS.index("PP")] > cut for v in selected)
        point = pair["fixed_threshold"][metric]["point"]
        check((ref, n) == (quality["numerator"][metric], quality["denominator"][metric])
              and (math.isclose(point, 100*(alt-ref)/n, abs_tol=1e-10, rel_tol=0)
                   if n else point is None), (base, p.product(row), metric, "S138 fixed alarms"))


def analyze(samples, records, index, details, stop=lambda: None):
    ids, groups = {}, {}
    for r in samples:
        p.identifiers(r)
        check(r["role"] == "A" and r["id"] not in ids and
              groups.setdefault(r["group_id"], p.product(r)) == p.product(r), "A group/identity")
        ids[r["id"]] = r
    values = collect(ids, records, index, stop)
    cuts = {p.product(r): {b: r["thresholds"][b]["point"] for b in BASE.values()} for r in details["products"]}
    parts = p.bucket(sorted(ids.values(), key=lambda r: r["id"]), p.product)
    check(parts and cuts.keys() == parts.keys() and len(cuts) == len(details["products"])
          and all(_finite(t) for c in cuts.values() for t in c.values()), "S138 products/cuts")
    for row in details["products"]:
        for b, cut in cuts[p.product(row)].items():
            _check_score(row, b, parts[p.product(row)], values, cut)
    out = {t: [] for t in TABLES}
    rng = np.random.default_rng(np.random.SeedSequence(p.SEED).spawn(2)[0])
    for ds in sorted({d for d, _ in parts}):
        products = [parts[k] for k in sorted(parts) if k[0] == ds]
        rows = [r for prod in products for r in prod]
        w = np.hstack([p.weights(prod, rng)[0][:p.BASE] for prod in products]).astype(float)
        labels = np.array([p.label(r) for r in rows])
        for b in BASE.values():
            raw = np.array([values[r["id"], b] for r in rows], dtype=float)
            m, z = raw[:, 0], raw[:, 1:]
            effects = distances(z)
            calls = z > np.array([cuts[p.product(r)][b] for r in rows])[:, None]
            subsets = {"all": m >= 0, "changed": m > 0, **{s: labels == s for s in ("normal", "tiny", "other")}}
            for g, keep in subsets.items():
                stop()
                meta = dict(dataset=ds, base=b, group=g)
                _effects(out, meta, rows, w, keep, m, effects)
                if g in ("all", "changed"):
                    _alarms(out, meta, w, keep, labels, calls)
    return out


def main(path):
    import study as st
    import runio
    import packed_swap as plan

    path = Path(path)
    state = st.get(path)
    cfg = state["config"]
    index, score, job = cfg["parents"]
    check(cfg == config(state["name"], job, index, score) and
          state["samples"] == {"A": st.sha(st.manifest("A"))}, "configuration or manifest drift")
    check((BASE, CONDITIONS, list(ARMS)) == (plan.BASE, plan.COND, plan.ARMS), "arm plan")
    assignment = st.path_for(index, "out/index.json")
    for tag, run in zip(cfg["parents"], state["parents"], strict=True):
        root, frozen, status, files = st.info(tag)
        check(root.name == run and status["receipt"] == state["receipts"][tag]
              and frozen["samples"]["A"] == state["samples"]["A"], tag)
        if tag == index:
            check(frozen["config"]["program"] == "packed_swap.py"
                  and frozen["code"]["packed_swap.py"] == state["code"]["packed_swap.py"], index)
            parents = frozen["receipts"]
        if tag == score:
            check(frozen["config"]["program"] == "paired.py" and
                  frozen["code"]["paired.py"] == state["code"]["paired.py"]
                  and parents.items() <= frozen["receipts"].items(), score)
        if tag == job:
            c = frozen["config"]
            check(frozen["samples"] == state["samples"] and files and
                  c["stage"] == plan.STAGE and c["level"] == "complete" and c["arms"] == list(ARMS)
                  and c["cpu_parents"] == [index] and c["seeds"] == list(plan.SEEDS)
                  and st.R/c["assignment"] == assignment and frozen["assets"][str(assignment)] == st.sha(assignment) and
                  all(Path(x).name == "predictions.jsonl" for x in files), job)
            predictions = p.records(files)
    samples = runio.rows(["A"])
    check(Counter(r["dataset"] for r in samples) == {"VisA": 1516, "MVTec": 865}, "not complete A")
    source = st.get(assignment)
    check(source["receipts"] == parents and source["samples"] == state["samples"]
          and (source["trigger"], source["summary"]) == plan.trigger(source["rows"]), "D144i trigger")
    details = st.get(st.path_for(score, "out/details.json"))
    tables = analyze(samples, predictions, source, details, st.check_stop)
    out = path.parent/"out"
    out.mkdir()
    for name, rows in tables.items():
        with (out/(name+".csv")).open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    st.put(out/"summary.json", dict(split="A", images=len(samples), products=len(details["products"]),
           bases=BASE, conditions=CONDITIONS, arms=list(ARMS), primary=PRIMARY, resamples=p.REPS, seed=p.SEED,
           intervention_seeds=list(plan.SEEDS),
           fixed_original_cuts=score, index=index, job=job, receipts=state["receipts"], samples=state["samples"],
           rows={k: len(v) for k, v in tables.items()}), new=True)


def export(tag):
    from reference_tables import Export

    ex = Export(tag)
    summary = ex.source(tag, "summary.json")
    check(summary["split"] == "A" and summary["bases"] == BASE and summary["arms"] == list(ARMS), tag)
    for key in TABLES:
        rows = ex.source(tag, key+".csv")
        check(len(rows) == summary["rows"][key], key)
        ex.add(key, rows)
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing", shared=True):
            export(sys.argv[2])
    else:
        main(sys.argv[1])
