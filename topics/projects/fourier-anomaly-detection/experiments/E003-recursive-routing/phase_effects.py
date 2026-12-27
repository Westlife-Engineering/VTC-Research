"""D140j. Equal phase averages on joint product-stratified paired draws."""
from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path
import sys

import numpy as np

import paired as p
import phase_plan as plan
from paired import check


TABLES = ("contrasts", "families", "omit", "contact", "net")
SETS = {f: plan.fields(f) for f in plan.FAMILIES}
SETS["DM"] = SETS["D"] + SETS["M"]
SETS["HV"] = SETS["H"] + SETS["V"]
PAIRS = [("DM", "HV"), ("D", "H"), ("D", "V"), ("M", "H"), ("M", "V")]
METRICS = tuple(p.LIMIT)
SIZE = ("tiny", "all", "normal")
IX = {k: [plan.NAMES.index(a) for a in arms] for k, arms in SETS.items()}


def config(name="D140j", job="R140", score="S140"):
    parents = [*plan.PARENTS, job, score]
    check(len(set(parents+[name])) == len(parents)+1, parents)
    return dict(name=name, kind="analysis", program="phase_effects.py", decision="PHASE_EFFECTS.md",
                code=["test_phase_effects.py", "phase_plan.py", "stage_phase.py", plan.DOC, "paired.py", "STATS.md",
                      "reference_tables.py", "tables.py"],
                parents=parents, pred=parents[:-1], samples=["A", "calibration"],
                pairs=[list(pair) for pair in PAIRS], outputs=["summary.json", *(k+".csv" for k in TABLES)],
                reserve_bytes=100_000_000)


def _near(x, y):
    check((x is y is None) or (x is not None and y is not None and
          math.isclose(x, y, rel_tol=0, abs_tol=1e-10)), (x, y))


def _verify(v, expected):
    actual = p.interval(v)
    for k in ("point", "lo", "hi", "valid"):
        _near(actual[k], expected[k])


def layouts():
    """Independent phase equations, counting H1 exactly once."""
    check(plan.NATIVE == plan.arm("H", 1) and len(plan.POSITIONS) == 12, "H1")
    for j in range(3):
        for f in plan.FAMILIES:
            ids = [24*y+x for y in range(24) for x in range(24)
                   if {"H": y, "V": x, "D": x-y, "M": x+y}[f] % 3 == j]
            check(len(ids) == 192 and plan.POSITIONS[plan.arm(f, j)] == ids, (f, j))
    for f in plan.FAMILIES:
        check(sorted(i for a in SETS[f] for i in plan.POSITIONS[a]) == list(range(576)), f)
    return {a: set(v) for a, v in plan.POSITIONS.items()}


def collect(ids, sources, job="R140", stop=lambda: None):
    allowed = {"R01": {plan.NATIVE, "Full", "P61-160510"}, "R03": {plan.SIMPLE},
               "R69": {plan.PARENT}, job: set(plan.ARMS)}
    check(set(sources) == set(allowed), "sources")
    patterns = layouts()
    pred = {a: {} for a in plan.NAMES}
    ignored = Counter()
    area = {a: {} for a in patterns}
    for tag, stream in sources.items():
        for j, r in enumerate(stream):
            if j % 4096 == 0:
                stop()
            a, i = r["arm"], r["id"]
            key = (tag, a, i)
            check(i in ids, key)
            if a not in allowed[tag]:
                check(tag != job and a not in pred, key)
                ignored[a] += 1
                continue
            s = ids[i]
            check(i not in pred[a] and all(s[k] == r[k] for k in ("role", "sha256")), key)
            x, y, n, b = (r[k] for k in ("score", "yes", "no", "branch"))
            check(all(type(v) in (float, int) and math.isfinite(v) for v in (x, y, n))
                  and max(y,n) <= 0 and x == y-n and isinstance(b,str) and b, key)
            h, t = r["hit"], r["defect"]
            if a in patterns:
                check(b == "single" and r["selected"] == plan.POSITIONS[a]
                      and all(type(k) is int for k in r["selected"]), key)
                z = r["coverage"]
                if not s["label"]:
                    check(h is t is z is None, key)
                else:
                    cells, weights = s["target"]
                    check(len(set(cells)) == len(cells) == len(weights) > 0 and
                          all(type(q) is int and 0 <= q < 576 for q in cells) and
                          all(math.isfinite(w) and w >= 0 for w in weights) and sum(weights) > 0, key)
                    covered = [w for q,w in zip(cells, weights) if q in patterns[a]]
                    check(type(t) is type(h) is int and (h,t) == (len(covered),len(cells))
                          and z == sum(covered)/sum(weights), key)
                    area[a][i] = z
            # No per-case selection-change analysis. Masks are checked above against the grid.
            pred[a][i] = x if s["role"] == "calibration" else (x,b,h,t,None)
    check(all(v.keys() == ids.keys() for v in pred.values()), "incomplete predictors")
    for i, s in ids.items():
        if s["label"]:
            for f, arms in SETS.items():
                check(sum(pred[a][i][2] for a in arms) == len(s["target"][0])*(len(arms)//3), (i, f))
                _near(math.fsum(area[a][i] for a in arms)/len(arms), 1/3)
    return pred, ignored


def _pair_averages(n, den):
    """All arms have identical image denominators for each replicate and endpoint."""
    check(np.all(den == den[..., :1, :]), "unequal endpoint denominators")
    counts = {f: n[..., cols, :].sum(axis=-2) for f, cols in IX.items()}
    d = den[..., 0, :]
    rates = {f: 100*p.divide(c, len(IX[f])*d) for f,c in counts.items()}
    diffs = {(a,b): 100*p.divide(counts[a]-counts[b], len(IX[a])*d) for a,b in PAIRS}
    return counts, rates, diffs


def _crosscheck(ds, n, den, summary):
    values = 100*p.divide(n, den)
    idx = {a:i for i,a in enumerate(plan.NAMES)}
    seen = set()
    for r in summary["quality"]:
        if r["dataset"] != ds:
            continue
        a = r["arm"]
        check(a not in seen, a)
        seen.add(a)
        for k,m in enumerate(METRICS):
            check((r["numerator"][m], r["denominator"][m]) == (n[0,idx[a],k], den[0,idx[a],k]), (ds,a,m))
            _verify(values[:,idx[a],k], r[m])
    check(seen == set(idx), ds)
    seen = set()
    for r in summary["pairs"]:
        if r["dataset"] != ds:
            continue
        a,b = r["candidate"], r["reference"]
        check((a,b) not in seen, (a,b))
        seen.add((a,b))
        for k,m in enumerate(METRICS):
            _verify(values[:,idx[a],k] - values[:,idx[b],k], r[m])
    check(seen == set(plan.PAIRS), ds)


def _strata(rows):
    tiny = np.array([r["tiny"] for r in rows], bool)
    positive = np.array([r["label"] for r in rows], bool)
    return dict(tiny=tiny, all=positive, normal=~positive, other=positive & ~tiny)


def _descriptive(tabs, ds, rows, calls, hits, diffs):
    masks = _strata(rows)
    alarms = {f: calls[:,ix].sum(axis=1) for f,ix in IX.items()}
    contact = {f: hits[:,ix].sum(axis=1) for f,ix in IX.items()}
    for f in plan.FAMILIES:
        both = (calls[:,IX[f]] & hits[:,IX[f]]).sum(axis=1)
        for size, mask in masks.items():
            if size == "normal":
                continue
            for h in range(4):
                for k in range(4):
                    sel = mask & (contact[f] == h) & (alarms[f] == k)
                    touched = int(both[sel].sum())
                    images = int(sel.sum())
                    tabs["contact"].append(dict(dataset=ds, family=f, size=size, n=int(mask.sum()),
                        contact=h, alarms=k, images=images, alarm_with_hit=touched,
                        alarm_no_hit=k*images-touched))

    for a,b in PAIRS:
        m = len(IX[a])
        change = alarms[a]-alarms[b]
        gap = contact[a]-contact[b]
        for size, mask in masks.items():
            strata = {"all": mask}
            if size != "normal":
                strata.update(more=mask & (gap>0), same=mask & (gap==0), fewer=mask & (gap<0))
            for key, sel in strata.items():
                delta = change[sel]
                images = len(delta)
                total = int(mask.sum())
                up = int(delta[delta>0].sum())
                down = -int(delta[delta<0].sum())
                point = 100*(up-down)/(images*m) if images else None
                if key == "all" and size in SIZE:
                    v = diffs[a,b][0,SIZE.index(size)]
                    _near(point, float(v) if np.isfinite(v) else None)
                tabs["net"].append(dict(dataset=ds, candidate=a, reference=b, size=size,
                    contact_change=key, images=images, total=total, phases=m,
                    ref_hits=int(contact[b][sel].sum()) if size != "normal" else None,
                    hits=int(contact[a][sel].sum()) if size != "normal" else None,
                    ref_alarms=int(alarms[b][sel].sum()),
                    alarms=int(alarms[a][sel].sum()), up=int((delta>0).sum()), down=int((delta<0).sum()),
                    same=int((delta==0).sum()), add=up, remove=down, pp=point,
                    contribution_pp=100*(up-down)/(total*m) if total else None))


def _report(tabs, ds, parts, summary):
    n = sum(v[0] for v in parts.values())
    den = sum(v[1] for v in parts.values())
    _crosscheck(ds, n, den, summary)
    counts, rates, diffs = _pair_averages(n, den)
    leave = {}
    for product, (c, t, *_) in parts.items():
        _, _, leave[product] = _pair_averages(n[0]-c[0], den[0]-t[0])
    rows = [r for v in parts.values() for r in v[2]]
    calls = np.concatenate([v[3] for v in parts.values()])
    hits = np.concatenate([v[4] for v in parts.values()])
    _descriptive(tabs, ds, rows, calls, hits, diffs)
    masks = _strata(rows)
    for k,m in enumerate(METRICS):
        mask = masks[SIZE[k]]
        images = int(den[0,0,k])
        check(images == int(mask.sum()), (ds,m))
        for f,arms in SETS.items():
            phase_calls, phase_hits = calls[mask][:,IX[f]], hits[mask][:,IX[f]]
            check(counts[f][0,k] == phase_calls.sum(), (ds,f,m))
            abnormal = m != "fpr"
            tabs["families"].append(dict(dataset=ds, family=f, metric=m, images=images,
                phases=len(arms), alarms=int(phase_calls.sum()), **p.interval(rates[f][:,k]),
                mean_area=1/3 if abnormal and images else None,
                hit=int(phase_hits.sum()) if abnormal else None,
                alarm_with_hit=int((phase_calls & phase_hits).sum()) if abnormal else None,
                alarm_no_hit=int((phase_calls & ~phase_hits).sum()) if abnormal else None))
        for a,b in PAIRS:
            pair = (a,b)
            meta = dict(dataset=ds, candidate=a, reference=b, metric=m)
            hit_net = int(hits[mask][:,IX[a]].sum()) - int(hits[mask][:,IX[b]].sum())
            omitted = []
            for product, values in leave.items():
                v = values[pair][k]
                point = float(v) if np.isfinite(v) else None
                if point is not None:
                    omitted.append(point)
                tabs["omit"].append(dict(**meta, removed=product, point=point))
            ci = p.interval(diffs[pair][:,k])
            tabs["contrasts"].append(dict(**meta, images=images, phases=len(IX[a]),
                candidate_rate=float(rates[a][0,k]) if images else None,
                reference_rate=float(rates[b][0,k]) if images else None, **ci,
                hit_pp=100*hit_net/(images*len(IX[a])) if images and m != "fpr" else None,
                omit_valid=len(omitted), omit_min=min(omitted, default=None), omit_max=max(omitted, default=None),
                omit_opposite=sum(x*ci["point"] < 0 for x in omitted)))


def analyze(ids, pred, summary, details, stop=lambda: None):
    design = summary["design"]
    p.design(design)
    check(design["arms"] == list(pred) == plan.NAMES and design["pairs"] == list(map(list,plan.PAIRS))
          and not design.get("factorials"), "S140 design")
    check((summary["split"],summary["seed"],summary["resamples"]) == ("A",p.SEED,p.REPS)
          and (p.SEED,p.REPS) == (42,2000), "S140 sampling")
    products = p.bucket(sorted(ids.values(), key=lambda r:r["id"]), p.product)
    proof = {p.product(v): v for v in details["products"]}
    check(len(proof) == len(details["products"]) and proof.keys() == products.keys(), "products")
    rng = [np.random.default_rng(s) for s in np.random.SeedSequence(p.SEED).spawn(2)]
    tabs = {k: [] for k in TABLES}
    for ds in sorted({k[0] for k in products}):
        parts = {}
        for key in sorted(products):
            if key[0] != ds:
                continue
            stop()
            rows = [r for r in products[key] if r["role"] == "A"]
            cal = [r for r in products[key] if r["role"] == "calibration"]
            check(rows and len(cal) == proof[key]["calibration"] > 0, key)
            part = p.per_product(rows, cal, pred, [], *rng)
            for a in pred:
                _verify(part["thresholds"][a], proof[key]["thresholds"][a])
            calls = np.column_stack([part["alarms"][a,a] for a in pred])
            hits = np.column_stack([part["hit"][a][0] > 0 for a in pred])
            parts[key[1]] = (part["counts"][:p.BASE,:,:3].copy(), part["den"][:p.BASE,:,:3].copy(),
                             rows, calls, hits)
            del part
        _report(tabs, ds, parts, summary)
    return tabs


def main(path):
    import study as st
    path = Path(path)
    state = st.get(path)
    cfg = state["config"]
    job, score = cfg["parents"][-2:]
    check(cfg == config(state["name"],job,score), "study configuration")
    manifests = [st.manifest(k) for k in cfg["samples"]]
    check({k: st.sha(st.manifest(k)) for k in cfg["samples"]} == state["samples"], "manifest drift")
    ids = p.manifests(*manifests)
    check(Counter((s["dataset"],s["role"]) for s in ids.values()) ==
          {("MVTec","A"):865, ("MVTec","calibration"):2908,
           ("VisA","A"):1516, ("VisA","calibration"):6932}, "not complete A + calibration")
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
                check(c["stage"] == plan.STAGE and c["level"] == "complete"
                      and c["positions"] == plan.POSITIONS and c["arms"] == plan.ARMS, tag)
            check(files and all(Path(f).name == "predictions.jsonl" for f in files), tag)
            paths.extend(files)
            sources[tag] = p.records(files)
    audit, summary, details = (st.get(st.path_for(score,"out/"+k+".json"))
                               for k in ("audit","summary","details"))
    check(audit["scorer"]["sha256"] == state["code"]["paired.py"] and
          [r["path"] for r in audit["inputs"][1:]] == [str(Path(v).resolve()) for v in [*manifests,*paths]],
          "paired sources")
    pred, ignored = collect(ids, sources, job, st.check_stop)
    check(ignored == summary["ignored_prediction_rows"], "ignored arms")
    result = analyze(ids, pred, summary, details, st.check_stop)
    out = path.parent/"out"
    out.mkdir()
    for key, rows in result.items():
        with (out/(key+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    st.put(out/"summary.json", dict(receipts=state["receipts"], samples=state["samples"],
           pairs=cfg["pairs"], verified=len(plan.PAIRS), images=len(ids), score=score, split="A",
           checked_positive=sum(s["label"] for s in ids.values()),
           rows={k:len(v) for k,v in result.items()}), new=True)


def export(tag):
    from reference_tables import Export
    ex = Export(tag)
    check(ex.source(tag,"summary.json")["pairs"] == [list(pair) for pair in PAIRS], tag)
    for k in TABLES:
        ex.add(k, ex.source(tag,k+".csv"))
    ex.end()


if __name__ == "__main__":
    if sys.argv[1] == "export":
        from control import lock
        with lock("timing",shared=True):
            export(sys.argv[2])
    else:
        main(sys.argv[1])
