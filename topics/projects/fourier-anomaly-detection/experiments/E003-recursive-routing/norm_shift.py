"""D44/D72. Does a shift of the low-side normal scores explain high-side errors?"""
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np

import paired as p
from paired import check
import residual_effects as r


PARENT = "c18_p_j"
ARMS = {"R27": ("r27_full1", "r27_small10", "r27_small1", "r27_mean", "r27_shift", "r27_zero"),
        "R36": ("r36_image", "r36_product", "r36_offset")}
ACTION = {"L": "X_RO_2_FO", "H": "j12_joint"}
TABLES = ("effects", "products", "flows")


def series(name):
    if name == "D44":
        return ARMS
    check(name in ("D72", "D72a"), "unknown shift series")
    return {"R27": ("r27_zero",),
            "R46": ("r46_no_cover", "r46_no_both", "r46_rank_only", "r46_raw_only",
                    "r46_plain_only", "r46_raw_fixed", "r46_raw_off")}


def config(name="D44"):
    if name == "D72a":
        cfg = config("D72")
        return dict(cfg, name=name, decision="records/D72a.md", code=cfg["code"]+["records/D72.md"],
                    retry_of="20261226T150048Z-gpu41-0af8f95aeb714feeb1f06eef6424f216")
    arms_by_run = series(name)
    pred = ["R19", *arms_by_run]
    return dict(name=name, kind="analysis", program="norm_shift.py", decision=f"records/{name}.md",
                parents=[*pred, *(prefix+tag[1:] for tag in arms_by_run for prefix in ("S","I"))], pred=pred, samples=["A", "calibration"],
                pairs=[[a, PARENT] for arms in arms_by_run.values() for a in arms], seed=42, resamples=2000,
                outputs=["summary.json", "audit.json", *(t+".csv" for t in TABLES)],
                code=["paired.py", "offsets.py", "residual_effects.py", "one_side.py", "impact.py",
                      "tables.py", "test_norm_shift.py", "NORM_SHIFT.md"], reserve_bytes=100_000_000)


def registry(st, state):
    name = state["name"]
    cfg, arms_by_run = config(name), series(name)
    check(state["config"] == cfg and (p.SEED, p.REPS) == (42, 2000)
          and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "unexpected diagnostic")
    paths = [st.manifest(k) for k in cfg["samples"]]
    check(state["samples"] == {q.stem: st.sha(q) for q in paths}, "split drift")
    roots, receipts, sources, truth = {}, {}, {}, {}
    for tag in cfg["parents"]:
        st.check_stop()
        root, meta, s, files = st.info(tag)
        roots[tag], receipts[tag] = root.name, s["receipt"]
        check(all(meta["samples"][k] == v for k, v in state["samples"].items()), "source split")
        if tag in cfg["pred"]:
            sources[tag] = [q for q in files if Path(q).name == "predictions.jsonl"]
            check(sources[tag] and (tag == "R19" or roots["R19"] in meta["parent_run_ids"]), "quality lineage")
            continue
        run, score = "R"+tag[1:], "S"+tag[1:]
        src = ["R19", "R27"] + ([] if run == "R27" else [run])
        spec = meta["config"]
        check(spec["pred"] == ["R01", "G06", *src] and
              all(meta["receipts"][k] == receipts[k] and roots[k] in meta["parents"]
                  for k in src + ([] if tag == score else [score])), "score lineage")
        if tag == score:
            summary = st.get(st.path_for(tag, "out/summary.json"))
            check(spec["program"] == "paired.py" and summary["split"] == "A"
                  and (summary["seed"], summary["resamples"]) == (42, 2000)
                  and all([a, PARENT] in summary["design"]["pairs"] for a in arms_by_run[run]), "score design")
            products = st.get(st.path_for(tag, "out/details.json"))["products"]
            truth[run] = dict(summary=summary, cuts={p.product(q): q for q in products})
        else:
            check(spec["program"] == "impact.py" and spec["score"] == score, "flow source")
            with st.path_for(tag, "out/flow.csv").open(newline="") as f:
                truth[run]["flow"] = list(csv.DictReader(f))
    check(state["parents"] == list(roots.values()) and state["receipts"] == receipts, "receipt drift")
    return p.manifests(*paths), sources, truth


def read(ids, sources, stop, name="D44"):
    from one_side import parse
    obs = {a: {} for a, _ in config(name)["pairs"]}
    obs[PARENT] = {}
    for tag, paths in sources.items():
        allowed = (PARENT,) if tag == "R19" else series(name)[tag]
        for j, row in enumerate(p.records(paths)):
            if j % 10000 == 0:
                stop()
            sid, a = row["id"], row["arm"]
            check(sid in ids, "foreign ID")
            if a not in obs:
                continue
            check(a in allowed and sid not in obs[a], "duplicate or wrong arm source")
            parsed = parse(row, ids[sid], 192)
            v = parsed.value
            check(v.action == ACTION[v.branch] and row["gate_arm"] == "e17_p_no_mean"
                  and row["steps"] == 192 and row["x"] is None, "different gate or action")
            if tag == "R46":
                validate46(a, row, v.branch)
            elif a != PARENT and v.branch == "L":
                check(row["source"] == ("off" if a == "r27_zero" else a), "low source")
            key = tuple(row[k] for k in ("visual_hash", "ids_hash", "position_hash_full", "mask_hash",
                                         "grid", "n", "text_rows", "merger_sha", "gram_sha"))
            value = r.Reading(v.branch, (key, parsed.gate), v.order, v.selection,
                              (v.score, parsed.logits, v.position, v.hit, v.defect, parsed.coverage))
            if a != PARENT:
                r.aligned(value, obs[PARENT][sid], "L")
            obs[a][sid] = value
        check(all(len(obs[a]) == len(ids) for a in allowed), "missing rows")
    return obs


def validate46(a, row, branch):
    mode = "raw" if a.startswith("r46_raw") else (
        "mapped" if a in ("r46_rank_only", "r46_no_cover") else "plain")
    expected = (mode, 0. if a.endswith("_only") else 2., "fixed" if a == "r46_raw_fixed" else "off")
    if branch == "H":
        expected = ("joint", None, "off")
    check(a in series("D72")["R46"] and branch in ACTION and
          (row["distance_mode"],row["weight"],row["schedule"]) == expected, "R46 setting mismatch")


def batch(rows, obs, arm):
    y, z = ([obs[a][q["id"]] for q in rows] for a in (PARENT, arm))
    return r.Batch(np.array([q["group_id"] for q in rows]),
                   np.array(["calibration" if q["role"] == "calibration" else p.label(q) for q in rows]),
                   np.array([t.action for t in y]), np.array([t.score for t in y], float),
                   np.array([t.score for t in z], float), np.array([t.selected == u.selected for t, u in zip(y,z)]),
                   np.array([t.order != u.order for t, u in zip(y,z)]))


def product(head, x, c, w, wc, tables, expected=None):
    """Fit and cut once per product, THEN split evaluation counts by the original branch."""
    mu, scores, cuts = r.infer(x, c, "L", wc)
    if expected is not None:
        check(expected["calibration"] == len(c.size) and
              all(p.interval(cuts[k]) == expected["thresholds"][head[a]]
                  for k, a in (("parent", "reference"), ("actual", "candidate"))), "cutoff drift")
    row = r.product_row(head, x, c, "L", wc, mu, cuts)
    for name, base in (("shift", "parent"), ("centered", "parent"), ("actual", "shift")):
        row.update(r.interval_fields(name+"_minus_"+base, cuts[name]-cuts[base]))
    tables["products"].append(row)
    for d in (x, c):
        for rec in r.flows(head, d, "L", cuts):
            rec["branch"] = rec.pop("action")
            tables["flows"].append(rec)
    for branch in ACTION:
        mask = x.action == branch
        sub = r.Batch(*(getattr(x, k)[mask] for k in r.Batch.__dataclass_fields__))
        values = {k: s[:, mask] for k, s in scores.items()}
        den, series, points = r.counts(sub, w[:, mask], values, cuts, "L")
        yield branch, (row["identified"], den, series, points, sub.size, sub.groups)


def effects(head, parts):
    for branch in ("all", "L", "H"):
        entries = [entry for b, entry in parts if branch in ("all", b)]
        groups = np.concatenate([v[5] for v in entries])
        sizes = np.concatenate([v[4] for v in entries])
        for row in r.effects(dict(**head, branch=branch), entries):
            # 'all' pools two count matrices per product using exactly the same draws.
            row["products"] = len(parts)//2
            mask = np.isin(sizes, r.SIZES[row["endpoint"]])
            alarm = {cell: np.concatenate([v[3][row["policy"], cell] for v in entries])[mask]
                     for cell in ("parent", "actual", "shift", "centered")}
            change = alarm["actual"] != alarm["parent"]
            row.update(groups=len(set(groups[mask])), changed_groups=len(set(groups[mask][change])))
            correct = int(row["endpoint"] != "fpr")
            for key in ("shift", "centered"):
                v = alarm[key]
                ok = bool(np.all(v >= 0))
                row[key+"_rescued"] = int(((v != alarm["parent"]) & (v == correct)).sum()) if ok else None
                row[key+"_lost"] = int(((v != alarm["parent"]) & (v != correct)).sum()) if ok else None
            if branch == "H" and row["policy"] == "fixed":
                check(not change.any() and all(np.array_equal(v, alarm["parent"]) for v in alarm.values()),
                      "fixed-cut high-side change")
            yield row


def analyze(ids, obs, truth, stop=lambda: None, name="D44"):
    arms_by_run = series(name)
    buckets = p.bucket(sorted(ids.values(), key=lambda q: q["id"]), lambda q: (*p.product(q), q["role"]))
    tables = {t: [] for t in TABLES}
    for run, arms in arms_by_run.items():
        for arm in arms:
            # Reset to the paired.py streams. Hold only one comparison and dataset in memory.
            re, rc = map(np.random.default_rng, np.random.SeedSequence(p.SEED).spawn(2))
            for ds in sorted({ds for ds, _, role in buckets if role == "A"}):
                head = dict(dataset=ds, candidate=arm, reference=PARENT, target="L")
                parts = []
                for dataset, name, role in sorted(buckets):
                    if dataset != ds or role != "A":
                        continue
                    stop()
                    rows, cal = buckets[ds, name, role], buckets[ds, name, "calibration"]
                    w, wc = p.weights(rows, re)[0][:p.BASE], p.weights(cal, rc)[0][:p.BASE]
                    parts.extend(product(dict(**head, product=name), batch(rows, obs, arm),
                                         batch(cal, obs, arm), w, wc, tables, truth[run]["cuts"][ds, name]))
                tables["effects"].extend(effects(dict(**head, scope="all"), parts))
                usable = [q for q in parts if q[1][0]]
                if 0 < len(usable) < len(parts):
                    tables["effects"].extend(effects(dict(**head, scope="identified"), usable))
    return tables

def verify(tables, truth, name="D44"):
    arms_by_run = series(name)
    counts = Counter()
    fields = ("images", "order_change", "set_change", "score_change", "alarm", "ref_alarm", "rescued",
              "lost", "same_set_rescued", "same_set_lost", "fixed_alarm_flip", "threshold_effect",
              "threshold_only_flip", "threshold_canceled")
    for run, arms in arms_by_run.items():
        src = truth[run]
        quality = {(q["dataset"], q["arm"]): q for q in src["summary"]["quality"]}
        pairs = {(q["dataset"], q["candidate"]): q for q in src["summary"]["pairs"] if q["reference"] == PARENT}
        for q in tables["effects"]:
            ds, a, m = q["dataset"], q["candidate"], q["endpoint"]
            if a not in arms or q["scope"] != "all" or q["branch"] != "all":
                continue
            own = q["policy"] == "own"
            pair = pairs[ds, a]
            delta = (pair if own else pair["fixed_threshold"])[m]
            check(all(q["actual_"+k] == v for k, v in delta.items()), "paired interval drift")
            counts["paired_intervals"] += 1
            if own:
                check(all(q[k] == v for k, v in pair["transitions"][m].items()), "transition drift")
                for key, arm in (("parent", PARENT), ("actual", a)):
                    ref = quality[ds, arm]
                    check(q[key+"_calls"] == ref["numerator"][m] and q["n"] == ref["denominator"][m]
                          and all(q[key+"_rate_"+k] == v for k, v in ref[m].items()), "diagonal drift")
                    counts["diagonals"] += 1

        def key(q):
            return q["dataset"], q["candidate"], q["size"]

        flow = defaultdict(Counter)
        for q in tables["flows"]:
            if q["candidate"] in arms:
                flow[key(q)].update({k: q[k] for k in fields})
        expected = {key(q): {k: int(q[k]) for k in fields} for q in src["flow"]
                    if q["candidate"] in arms and q["reference"] == PARENT}
        check(flow and flow == expected, "impact mismatch")
        counts["flow_rows"] += len(flow)
    check(counts["diagonals"] == counts["paired_intervals"] == len(config(name)["pairs"])*2*3*2,
          "incomplete two-dataset audit")
    return dict(counts, threshold_intervals=2*len(tables["products"]))


def main(path):
    import study as st
    state = st.get(path)
    ids, sources, truth = registry(st, state)
    name = state["name"]
    tables = analyze(ids, read(ids, sources, st.check_stop, name), truth, st.check_stop, name)
    audit = verify(tables, truth, name)
    out = path.parent/"out"
    out.mkdir()
    for table, rows in tables.items():
        with (out/(table+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for q in rows for k in q)),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    p.write(out/"summary.json", dict(split="A", mechanism_only=True, seed=p.SEED, resamples=p.REPS,
            rows={k: len(v) for k, v in tables.items()}, **audit,
            unidentified=sorted({q["dataset"]+"/"+q["product"] for q in tables["products"] if not q["identified"]})))
    p.write(out/"audit.json", dict(samples=state["samples"], parents=state["parents"], receipts=state["receipts"],
            config_hash=state["config_hash"], outputs=[p.digest(out/n) for n in state["config"]["outputs"] if n != "audit.json"]))
    print(name, "matched", audit, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

