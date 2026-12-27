"""D138j. Paired drift after packing local attention, with no additional resampling."""
from __future__ import annotations

from collections import Counter
import csv
import math
from pathlib import Path
import re
import sys
from typing import NamedTuple

import paired as p
from paired import check


FULL, AG, ROUTE = "Full", "ag_random_16", "r94_11"
BASE = {"R01": FULL, "R03": AG, "R94": ROUTE}
PAIRS = [["packed__" + a, a] for a in BASE.values()]
TABLES = ("drift", "cuts", "alarms")
GRID = (1 << 576) - 1


def config(name="D138j", job="R138", score="S138"):
    parents = [*BASE, job, score]
    check(len(set(parents + [name])) == 6, "repeated study")
    return dict(name=name, kind="analysis", program="packed_drift.py", decision="PACKED_DRIFT.md",
                code=["paired.py", "test_packed_drift.py", "tables.py", "reference_tables.py", "STATS.md",
                      "records/R138.md", "packed_plan.py", "stage_packed.py"],
                parents=parents, pred=parents[:-1], samples=["A", "calibration"], pairs=PAIRS,
                outputs=["summary.json", *(k + ".csv" for k in TABLES)], reserve_bytes=200_000_000)


class Reading(NamedTuple):
    visual: str
    position: str
    prompt: tuple
    selected: int
    branch: str
    action: str
    signal: float | None
    gate: float | None
    yes: float
    no: float
    score: float


def _finite(*v):
    return all(type(x) in (int, float) and math.isfinite(x) for x in v)


def reading(r, sample):
    arm = r["arm"].removeprefix("packed__")
    key = (r["id"], r["arm"])
    check(all(r[k] == sample[k] for k in ("id", "role", "sha256"))
          and r["grid"] == [24, 24] and r["n"] == 576 and r["text_rows"] == 37, key)
    prompt = tuple(r[k] for k in ("ids_hash", "mask_hash", "position_hash_full"))
    check(all(re.fullmatch("[0-9a-f]{64}", value) for value in
              (*prompt, r["visual_hash"], r["position_hash"], r["sha256"])), key)
    yes, no, score = r["yes"], r["no"], r["score"]
    check(_finite(yes, no, score) and max(yes, no) <= 0 and score == yes-no, key)
    sel = r["selected"]
    check(type(sel) is list and len(sel) == (0 if arm == FULL else 192)
          and all(type(i) is int and 0 <= i < 576 for i in sel) and sorted(set(sel)) == sel, key)
    mask = sum(1 << i for i in sel) if sel else GRID
    check(r["k"] == mask.bit_count() and (r["position_hash"] == prompt[-1]) == (arm == FULL), key)
    if r["arm"] != arm:
        check(re.fullmatch("[0-9a-f]{64}", r["active_sha"])
              and (r["active_sha"] == r["visual_hash"]) == (arm == FULL), key)
    defect = hit = None
    if sample["label"]:
        target = sample["target"][0]
        defect = len(target)
        hit = sum((mask >> i) & 1 for i in target)
    check((r["defect"], r["hit"]) == (defect, hit), key)
    signal = gate = None
    if arm == ROUTE:
        signal, gate = r["signals"]["pool"], r["signals"]["cut"]
        check(_finite(signal, gate) and 0 <= signal <= 128, key)
        expected = ("H", "X_OO_8_FO") if signal >= gate else ("L", "X_RO_2_FO")
    elif arm == AG:
        signal = r["r"]
        check(_finite(signal) and 0 <= signal <= 1 and signal == r["original_r"], key)
        expected = "single", "ag"
    else:
        check(arm == FULL, key)
        expected = "single", FULL
    check((r["branch"], r["action"]) == expected, key)
    return Reading(r["visual_hash"], r["position_hash"], prompt, mask, *expected, signal, gate, yes, no, score)


def collect(ids, sources, stop=lambda: None):
    """One pass per signed source. Keep six short records per sample, no full trajectories."""
    values = {a: {} for pair in PAIRS for a in pair}
    check(set(sources) == {*BASE, "packed"}, "wrong sources")
    for tag, stream in sources.items():
        allowed = {a for a, _ in PAIRS} if tag == "packed" else {BASE[tag]}
        for i, r in enumerate(stream):
            if i % 4096 == 0:
                stop()
            a, sid = r["arm"], r["id"]
            if a not in allowed:
                check(tag != "packed" and a not in values, (tag, a))
                continue
            check(sid in ids and sid not in values[a], (tag, a, sid))
            values[a][sid] = reading(r, ids[sid])
    check(all(v.keys() == ids.keys() for v in values.values()), "missing prediction")
    for sid in ids:
        check(len({v[sid].prompt for v in values.values()}) == 1, (sid, "prompt"))
        for j in (0, 1):
            check(len({values[pair[j]][sid].visual for pair in PAIRS}) == 1, (sid, "visual"))
        for a, b in PAIRS:
            old, new = values[b][sid], values[a][sid]
            check((old.selected == new.selected) == (old.position == new.position), (sid, "position", a))
    return values


class Change(NamedTuple):
    size: str
    old: Reading
    new: Reading
    calls: tuple   # old/old, new/old, old/new, new/new (score first)


def _cut(vals):
    return sorted(v.score for v in vals)[len(vals) - len(vals)//20 - 1]


def _change(size, old, new, t, u):
    return Change(size, old, new, (old.score > t, new.score > t, old.score > u, new.score > u))


def _strata(rows, ref, pooled):
    yield "all", rows
    if pooled and ref != FULL:
        for flag, prefix in ((False, "same"), (True, "changed")):
            yield prefix + "_set", [v for v in rows if (v.old.selected != v.new.selected) == flag]
            if ref == ROUTE:
                yield prefix + "_branch", [v for v in rows if (v.old.branch != v.new.branch) == flag]
        if ref == ROUTE:
            yield "same_branch_changed_set", [v for v in rows if v.old.branch == v.new.branch
                                               and v.old.selected != v.new.selected]


def drift(rows):
    n = len(rows)
    pairs = [(v.old, v.new) for v in rows]
    displaced = [(x.selected & ~y.selected).bit_count() for x, y in pairs]
    delta = [y.score - x.score for x, y in pairs]
    signal = [abs(y.signal-x.signal) for x, y in pairs if x.signal is not None]
    mean = lambda a: math.fsum(a)/len(a) if a else None
    changes = {k+"_changed": sum(getattr(x, k) != getattr(y, k) for x, y in pairs)
               for k in ("visual", "signal", "branch", "action", "position", "yes", "no", "score")}
    return dict(images=n, **changes, signal_mae=mean(signal),
                ref_high=sum(x.branch == "H" for x, y in pairs),
                high=sum(y.branch == "H" for x, y in pairs),
                high_to_low=sum(x.branch == "H" and y.branch == "L" for x, y in pairs),
                low_to_high=sum(x.branch == "L" and y.branch == "H" for x, y in pairs),
                set_changed=sum(d > 0 for d in displaced), displaced=sum(displaced),
                mean_displaced=mean(displaced), max_displaced=max(displaced, default=None),
                score_up=sum(d > 0 for d in delta), score_delta=mean(delta),
                score_mae=mean([abs(d) for d in delta]), score_max_abs=max(map(abs, delta), default=None),
                score_sum_abs=math.fsum(map(abs, delta)),
                fixed_flips=sum(v.calls[1] != v.calls[0] for v in rows),
                own_flips=sum(v.calls[3] != v.calls[0] for v in rows),
                same_input_readout_change=sum(x.visual == y.visual and x.selected == y.selected and
                                              (x.yes, x.no) != (y.yes, y.no) for x, y in pairs))


def alarms(rows, size):
    calls = [v.calls for v in rows if v.size == size or (size == "all" and v.size != "normal")]
    n = len(calls)
    out = dict(size=size, images=n, ref_alarm=sum(c[0] for c in calls))
    for j, stem in enumerate(("fixed", "cut_only", "own"), start=1):
        up = sum(not c[0] and c[j] for c in calls)
        down = sum(c[0] and not c[j] for c in calls)
        good, bad = (down, up) if size == "normal" else (up, down)
        out[stem+"_alarm"] = sum(c[j] for c in calls)
        out[stem+"_rescued"], out[stem+"_lost"] = good, bad
        out[stem+"_pp"] = 100*(up-down)/n if n else None
    out["fixed_canceled"] = sum(b != a and d == a for a, b, _, d in calls)
    out["cut_after_score"] = sum(b == a and d != a for a, b, _, d in calls)
    out["interaction"] = sum(d-b-c+a for a, b, c, d in calls)
    return out


def _one(items, **match):
    result, = [r for r in items if all(r[k] == v for k, v in match.items())]
    return result


def _point(x, y):
    check((x is y is None) or (x is not None and y is not None and
          math.isclose(x, y, rel_tol=0, abs_tol=1e-10)), (x, y))


def _check_score(table, dataset, a, b, counts):
    proof = _one(table["pairs"], dataset=dataset, candidate=a, reference=b)
    for size, metric in (("tiny", "tiny_recall"), ("all", "recall"), ("normal", "fpr")):
        v = counts[size]
        n = v["images"]
        for arm, num in ((a, v["own_alarm"]), (b, v["ref_alarm"])):
            q = _one(table["quality"], dataset=dataset, arm=arm)
            check((q["numerator"][metric], q["denominator"][metric]) == (num, n), (arm, metric))
            _point(q[metric]["point"], 100*num/n if n else None)
        check(proof["transitions"][metric] == dict(n=n, rescued=v["own_rescued"], lost=v["own_lost"]),
              (a, metric, "transitions"))
        _point(proof[metric]["point"], v["own_pp"])
        _point(proof["fixed_threshold"][metric]["point"], v["fixed_pp"])


def _check_branches(table, a, b, rows):
    actual = Counter()
    for v in rows:
        actual[v.size, v.old.branch, v.new.branch] += 1
    matched = [r for r in table["branches"] if (r["candidate"], r["reference"]) == (a, b)]
    reported = {(r["size"], r["ref_branch"], r["branch"]): r["images"] for r in matched}
    check(len(matched) == len(reported) and actual == reported, (a, "branch table"))
    check(sum(r.get("displaced", 0) for r in matched) ==
          sum((v.old.selected & ~v.new.selected).bit_count() for v in rows), (a, "displaced"))


def analyze(ids, values, summary, details, stop=lambda: None):
    tables = {key: [] for key in TABLES}
    products = p.bucket(ids.values(), p.product)
    check(Counter(map(p.product, details["products"])) == Counter(products.keys()), "S138 products")
    for a, b in PAIRS:
        pooled = {}
        for (ds, prod), samples in sorted(products.items()):
            stop()
            evidence = _one(details["products"], dataset=ds, product=prod)
            cal = [s["id"] for s in samples if s["role"] == "calibration"]
            check(len(cal) == evidence["calibration"] > 0, (ds, prod))
            t, u = (_cut([values[arm][i] for i in cal]) for arm in (b, a))
            check((t, u) == tuple(evidence["thresholds"][arm]["point"] for arm in (b, a)), (ds, prod, b))
            check(len({values[arm][s["id"]].gate for s in samples for arm in (b, a)}) == 1,
                  ("gate changed", ds, prod, b))
            meta = dict(dataset=ds, product=prod, candidate=a, reference=b)
            by_role = {}
            for s in samples:
                i = s["id"]
                v = _change(p.label(s), values[b][i], values[a][i], t, u)
                by_role.setdefault(s["role"], []).append(v)
                pooled.setdefault(ds, {}).setdefault(s["role"], []).append(v)
            c = by_role["calibration"]
            _check_branches(evidence, a, b, by_role["A"])
            tables["cuts"].append(dict(**meta, calibration=len(c), ref_cut=t, cut=u, delta=u-t,
                                       ref_tied=sum(v.old.score == t for v in c),
                                       tied=sum(v.new.score == u for v in c),
                                       ref_above=sum(v.calls[0] for v in c), above=sum(v.calls[3] for v in c)))
            _report(tables, meta, by_role, evidence)
        for ds, by_role in sorted(pooled.items()):
            _report(tables, dict(dataset=ds, product="ALL", candidate=a, reference=b), by_role, summary)
    return tables


def _report(tables, meta, by_role, evidence):
    for role in ("calibration", "A"):
        for group, rows in _strata(by_role[role], meta["reference"], meta["product"] == "ALL"):
            tables["drift"].append(dict(**meta, role=role, group=group, **drift(rows)))
            if role != "A":
                continue
            counts = {z: alarms(rows, z) for z in ("tiny", "all", "other", "normal")}
            if group == "all":
                _check_score(evidence, meta["dataset"], meta["candidate"], meta["reference"], counts)
            tables["alarms"].extend(dict(**meta, group=group, **row) for row in counts.values())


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
                review = st.get(root/"review.json")["details"]
                check(c["stage"] == "packed_query" and c["level"] == "complete"
                      and c["quality"] == {v:k for k, v in BASE.items()}
                      and set(c["arms"]) == {a for a, b in PAIRS}, tag)
            check(files and all(Path(f).name == "predictions.jsonl" for f in files), tag)
            paths.extend(files)
            sources[tag if tag in BASE else "packed"] = p.records(files)
    audit, summary, details = (st.get(st.path_for(score, "out/"+k+".json"))
                               for k in ("audit", "summary", "details"))
    check(audit["scorer"]["sha256"] == state["code"]["paired.py"] and
          [r["path"] for r in audit["inputs"][1:]] == [str(Path(v).resolve()) for v in [*manifests, *paths]],
          "paired sources")
    check(summary["split"] == "A" and (summary["resamples"], summary["seed"]) == (2000, 42)
          and all(pair in summary["design"]["pairs"] for pair in PAIRS), score)
    result = analyze(ids, collect(ids, sources, st.check_stop), summary, details, st.check_stop)
    changes = {b: sum(r["visual_changed"] for r in result["drift"] if
                     r["reference"] == b and r["product"] == "ALL" and r["group"] == "all")
               for b in BASE.values()}
    check(review["images"] == len(ids) and changes == review["visual_changed"], "R138 visual hashes")
    out = path.parent/"out"
    out.mkdir()
    for name, rows in result.items():
        with (out/(name+".csv")).open("x", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    st.put(out/"summary.json", dict(receipts=state["receipts"], samples=state["samples"],
           pairs=PAIRS, images=len(ids), score=score, split="A", visual_changed=changes,
           rows={k: len(v) for k, v in result.items()}), new=True)


def export(tag):
    from reference_tables import Export
    ex = Export(tag)
    check(ex.source(tag, "summary.json")["pairs"] == PAIRS, tag)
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
