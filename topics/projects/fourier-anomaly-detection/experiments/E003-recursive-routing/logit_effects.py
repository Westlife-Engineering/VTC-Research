"""D91p. Compare protocol, D86 snap, and directly observed BF16 logit differences."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import os
from pathlib import Path
import sys
from typing import NamedTuple

import paired
from paired import check, label, product
import score_precision as d86
from tables import render


MODES = ("original", "snap", "raw")
PARENT = "c18_p_j"
HIGH = tuple(a for key in ("S27", "S46", "S74", "S79") for a in d86.ARMSETS[key])
TABLES = ("thresholds", "pooled", "products", "paired", "paired_products", "gates", "high", "cases")
STEP = 1/d86.SCALE


def config():
    return dict(name="D91p", kind="analysis", program="logit_effects.py",
                decision="records/R91.md", parents=["R91", "D91", "D86"], pred=[],
                samples=["A", "calibration"], arms=d86.ARMS, modes=list(MODES),
                code=["raw_verify.py", "raw_logits.py", "exact_inputs.py", "reuse.py",
                      "score_precision.py", "paired.py", "tables.py",
                      "test_logit_effects.py", "LOGIT_EFFECTS.md"],
                outputs=["summary.json", "audit.json", *(t+".csv" for t in TABLES)],
                reserve_bytes=100_000_000)


class Reading(NamedTuple):
    original: float
    raw: float
    branch: str
    raw_yes: float
    raw_no: float
    location: tuple[int, int, int]  # shard, line, group

    def scores(self):
        return self.original, d86.snap(self.original), self.raw


def load(st, job):
    import raw_verify as rv
    from exact_inputs import Reader
    check(__debug__ and job["config"] == config() and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
          "unexpected study or assertions disabled")
    paths = [st.manifest(k) for k in config()["samples"]]
    check(job["samples"] == {p.stem: st.sha(p) for p in paths}, "manifest drift")
    ids = paired.manifests(*paths)
    parent = {}
    for j, tag in enumerate(config()["parents"]):
        root, frozen, status, _ = st.info(tag)
        check(root.name == job["parents"][j] and status["receipt"] == job["receipts"][tag]
              and frozen["samples"] == job["samples"], "parent scope or receipt")
        parent[tag] = root, frozen
    root, f = parent["R91"]
    cfg = f["config"]
    prev = st.get(st.path_for("D86", "out/summary.json"))
    summary = st.get(st.path_for("D91", "out/summary.json"))
    index = st.path_for("D91", "out/index.json")
    inputs = st.path_for("D91", "out/inputs.jsonl")
    check(cfg["name"] == "R91" and cfg["stage"] == "readout_audit" and not cfg["audit"]
          and cfg["samples"] == config()["samples"] and cfg["k"] == 192
          and cfg["arms"] == d86.ARMS == summary["arms"] and len(d86.ARMS) == 28
          and cfg["prompt_source"] == summary["source_run"]
          and summary["run"] == parent["D91"][0].name and summary["run"] in f["parent_run_ids"]
          and cfg["index_sha"] == summary["index_sha"] == st.sha(index)
          and index == st.R/cfg["input_index"] and inputs == index.with_name("inputs.jsonl")
          and st.sha(inputs) == summary["sha256"], "D91/R91 lineage")
    for tag, files in (("R91", ("raw_verify.py", "raw_logits.py", "exact_inputs.py")),
                       ("D91", ("exact_inputs.py", "reuse.py")),
                       ("D86", ("score_precision.py", "tables.py", "paired.py"))):
        check(all(parent[tag][1]["code"][k] == job["code"][k] for k in files), "program drift")
    check(parent["D86"][1]["config"] == d86.config() and summary["inputs"] == prev["inputs"]
          and summary["receipts"]["D86"] == job["receipts"]["D86"]
          and prev["receipts"] == parent["D86"][1]["receipts"]
          and summary["samples"] == prev["samples"] == job["samples"]
          and prev["scale"] == d86.SCALE and prev["rows"] == summary["predictions"] == 342188,
          "D86 provenance")
    review = st.get(root/"review.json")["details"]
    audit = st.get(root/"audit_files.json")
    done_files = {str(root/k): v for k, v in audit.items() if k.endswith("/done.json")}
    shards, seen, obs = {}, set(), {}
    counts = Counter()
    with Reader(index, cfg["index_sha"], source_run=cfg["prompt_source"]) as reader:
        check(set(reader.ids) == ids.keys() and all(summary[k] == v for k, v in reader.meta.items()),
              "reader metadata")
        for done, path in rv.blocks(root):
            st.check_stop()
            completed = path.parent/"done.json"
            shard = done["shard"]
            check(done_files.pop(str(completed)) == st.sha(completed) and done["run_id"] == root.name
                  and done["arms"] == d86.ARMS and shard not in shards, "unregistered shard")
            shards[shard] = dict(path=str(path.relative_to(root)), sha256=done["files"][str(path)]["sha256"])
            sample_ids, unique = [], 0
            for line, row in enumerate(rv.readlines(path), 1):
                if line % 250 == 0:
                    st.check_stop()
                sid = row["id"]
                check(sid in ids and sid not in seen, "duplicate or foreign R91 image")
                seen.add(sid)
                sample_ids.append(sid)
                original = reader[sid]
                rv.check_record(row, original, ids[sid], d86.ARMS)
                for group, entry in enumerate(row["groups"], 1):
                    unique += 1
                    counts["nonexact_inputs"] += int(entry["raw"] != entry["score"])
                    counts["grid_disagreements"] += int(entry["raw"] != d86.snap(entry["score"]))
                    loc = (shard, line, group)
                    for a in entry["arms"]:
                        obs[sid, a] = Reading(entry["score"], entry["raw"], original["branches"][a],
                                              entry["raw_yes"], entry["raw_no"], loc)
            check(len(sample_ids) == done["images"] and st.digest(sample_ids) == done["id_hash"]
                  and unique == done["primary_forwards"] == done["rows"], "shard totals")
            counts["primary_forwards"] += unique
    counts.update(images=len(seen), arm_rows=len(obs))
    check(not done_files and len(shards) == review["shards"] and seen == ids.keys()
          and counts["primary_forwards"] == summary["unique"] and counts["arm_rows"] == prev["rows"]
          and all(review[k] == v for k, v in counts.items()), "R91 review totals")
    return ids, obs, prev, dict(run=root.name, shards=shards, unique_counts=dict(counts))


def csv_hash(rows, *, empty_header=None):
    """Reproduce D86's exact tables.output representation in memory."""
    data = io.StringIO(newline="")
    fields = list(dict.fromkeys(k for r in rows for k in r)) or empty_header
    check(bool(fields), "missing D86 columns")
    writer = csv.DictWriter(data, fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: render(v) for k, v in row.items()})
    return hashlib.sha256(data.getvalue().encode()).hexdigest()


def original_tables(st, ids, obs, prev):
    original = {k: (v.original, v.branch) for k, v in obs.items()}
    table, cuts, thresholds, cases = d86.summarize(ids, original, d86.ARMS)
    rows = [dict(dataset=d, product=p, arm=a, branch=b, size=k, **c)
            for (d, p, a, b, k), c in sorted(table.items())]
    pairs = list(d86.pairs(table, cuts))
    hashes = {"pooled.csv": csv_hash([r for r in rows if r["product"] == "*"]),
              "products.csv": csv_hash([r for r in rows if r["product"] != "*"]),
              "paired.csv": csv_hash(pairs), "thresholds.csv": csv_hash(thresholds),
              "cases.csv": csv_hash(cases, empty_header="dataset product id arm branch size score cut delta dropped".split())}
    expected = sum((len(d86.COMMON)+len(a)+int(k != "S87"))*29*len(d86.METRICS)
                   for k, a in d86.ARMSETS.items())
    check(prev["verified"] == expected and prev["outputs"] == hashes and len(cases) == prev["cases"]
          and all(st.sha(st.path_for("D86", "out/"+name)) == sha for name, sha in hashes.items()),
          "D86 original table reconstruction")
    return table, cuts, pairs


def fit(values):
    """Independent noninterpolated cutoffs, including a nonmonotone raw-score alternative."""
    n = len(values)
    check(n > 0, "empty calibration")
    rank = (19*n+19)//20
    cuts = tuple(sorted(col)[rank-1] for col in zip(*values, strict=True))
    check(len(cuts) == 3 and cuts[1] == d86.snap(cuts[0]), "snap threshold mismatch")
    out = dict(calibration=n, rank=rank)
    for i, mode in enumerate(MODES):
        ties = sum(x[i] == cuts[i] for x in values)
        above = sum(x[i] > cuts[i] for x in values)
        check(above <= n-rank < above+ties, "threshold tie accounting")
        out.update({mode+"_cut": cuts[i], mode+"_ties": ties, mode+"_above": above})
    out.update(raw_ne_snap=int(cuts[2] != cuts[1]), raw_ne_original=int(cuts[2] != cuts[0]))
    return cuts, out


def compare(scores, cuts):
    calls = tuple(int(x > c) for x, c in zip(scores, cuts, strict=True))
    c = dict(n=1, raw_ne_snap=int(scores[1] != scores[2]), raw_ne_original=int(scores[0] != scores[2]),
             snap_ne_original=int(scores[0] != scores[1]),
             raw_error_over_step=int(abs(scores[2]-scores[0]) > STEP))
    for mode, score, cut, alarm in zip(MODES, scores, cuts, calls, strict=True):
        c.update({mode+"_alarm": alarm, mode+"_equal": int(score == cut),
                  mode+"_near": int(0 < score-cut <= STEP), mode+"_below": int(0 < cut-score <= STEP)})
    for i, j in ((0, 1), (0, 2), (1, 2)):
        name = MODES[i]+"_to_"+MODES[j]
        c[name+"_up"] = int(calls[i] < calls[j])
        c[name+"_down"] = int(calls[i] > calls[j])
    check(not c["original_to_snap_up"], "snap created alarm")
    return calls, c


CASE = "shard line group id role dataset product size arm branch score snap raw raw_yes raw_no calls".split()


def evaluate(ids, obs, arms, write_case, stop):
    tables, totals = defaultdict(Counter), defaultdict(Counter)
    cases, thresholds, calls = 0, [], {}
    for (ds, prod), samples in sorted(paired.bucket(ids.values(), product).items()):
        stop()
        for arm in arms:
            cal = [obs[r["id"], arm].scores() for r in samples if r["role"] == "calibration"]
            cuts, fields = fit(cal)
            thresholds.append(dict(dataset=ds, product=prod, arm=arm, **fields))
            for r in samples:
                role, sid = r["role"], r["id"]
                size = label(r) if role == "A" else "calibration"
                v = obs[sid, arm]
                scores = v.scores()
                flags, metrics = compare(scores, cuts)
                calls[sid, arm] = flags
                totals[role].update(metrics)
                for q in (prod, "*"):
                    for b in (v.branch, "*"):
                        for k in ((size, "all") if role == "A" else ("all",)):
                            tables[ds, q, role, arm, b, k].update(metrics)
                if metrics["raw_ne_snap"] or len(set(flags)) > 1 or (role == "A" and metrics["original_near"]):
                    write_case((*v.location, sid, role, ds, prod, size, arm, v.branch, *scores,
                                v.raw_yes, v.raw_no, "".join(map(str, flags))))
                    cases += 1
    return tables, thresholds, calls, dict(cases=cases, arm_rows=dict(totals))


def crosscheck(tables, thresholds, old, cuts):
    mapping = {"n":"n", "alarm":"original_alarm", "coarsened":"snap_alarm",
               "collapsed":"original_to_snap_down", "strict_near":"original_near",
               "equal":"original_equal", "equal_new":"snap_equal",
               "score_changed":"snap_ne_original", "below_near":"original_below"}
    keys = set()
    for (ds, prod, role, arm, branch, size), values in tables.items():
        if role != "A":
            continue
        key = (ds, prod, arm, branch, size)
        keys.add(key)
        check(key in old and all(values[j] == old[key][i] for i, j in mapping.items()), "D86 alarm cells")
    check(keys == set(old) and len(thresholds) == len(cuts), "D86 cell coverage")
    for r in thresholds:
        check(r["original_cut"] == cuts[r["dataset"], r["product"], r["arm"]], "D86 cutoff")


def difference(current, prior, anomaly):
    """Return signed correctness changes (+1 rescue, -1 loss) under each readout."""
    result = {}
    signs = []
    for name, x, y in zip(MODES, current, prior, strict=True):
        change = (x-y)*(1 if anomaly else -1)
        signs.append(change)
        result.update({name+"_alarm": x, name+"_ref_alarm": y, name+"_rescued": int(change > 0),
                       name+"_lost": int(change < 0)})
    for j, name in enumerate(MODES[1:], 1):
        for sign, event in ((1, "rescued"), (-1, "lost")):
            result[name+"_kept_"+event] = int(signs[0] == sign == signs[j])
            result[name+"_new_"+event] = int(signs[0] != sign == signs[j])
    return dict(n=1, **result)


def contrasts(ids, obs, calls, arms, high, base=d86.BASE):
    pairs, fixed = defaultdict(Counter), defaultdict(Counter)
    for sid, item in ids.items():
        role = item["role"]
        ds, prod = product(item)
        metrics = [k for k, sizes in d86.METRICS.items() if label(item) in sizes]
        for a in arms:
            if a == base:
                continue
            if role == "A":
                diff = difference(calls[sid,a], calls[sid,base], item["label"])
                for metric in metrics:
                    for q in (prod, "*"):
                        pairs[ds, q, a, metric].update(diff)
            if a in high:
                x, y = obs[sid,a], obs[sid,PARENT]
                check(x.branch == y.branch and y.branch in ("L", "H"), "c18 gate drift")
                if y.branch == "H":
                    check(x.location == y.location and x.scores() == y.scores(), "H input changed")
                    delta = difference(calls[sid,a], calls[sid,PARENT], item["label"])
                    for q in (prod, "*"):
                        for metric in metrics:
                            fixed[ds, q, role, a, metric].update(delta)
    return pairs, fixed


def guard(c, mode):
    n = c["n"]
    check(n > 0, "missing endpoint")
    delta = c[mode+"_alarm"]-c[mode+"_ref_alarm"]
    return delta, 100*delta/n


def comparisons(pairs, original):
    report, status = [], defaultdict(lambda: {m: [] for m in MODES})
    seen = set()
    for old in original:
        ds, arm, metric = old["dataset"], old["arm"], old["metric"]
        key = (ds, "*", arm, metric)
        c = pairs[key]
        check(c["n"] == old["n"] and key not in seen, "paired support")
        seen.add(key)
        row = dict(dataset=ds, arm=arm, reference=d86.BASE, metric=metric, **c)
        # D86 omits every product, including those contributing zero of this size.
        products = sorted({p for d, p, a, m in pairs if d == ds and p != "*"})
        def passes(n, change):
            check(n > 0, "undefined omission")
            return 100*change <= n if metric == "fpr" else 100*change >= -2*n
        for j, mode in enumerate(MODES):
            delta, pp = guard(c, mode)
            ok = passes(c["n"], delta)
            omit = []
            for prod in products:
                sub = pairs.get((ds, prod, arm, metric), Counter())
                if not passes(c["n"]-sub["n"], delta-sub[mode+"_alarm"]+sub[mode+"_ref_alarm"]):
                    omit.append(prod)
            if j != 2:
                diff, test, deleted = (("diff", "passed", "raw_failures") if j == 0 else
                                       ("diff_new", "passed_new", "new_failures"))
                check((delta, ok, omit) == (old[diff], old[test], old[deleted]), "D86 paired guard")
            check(delta == (c[mode+"_rescued"]-c[mode+"_lost"])*(-1 if metric == "fpr" else 1),
                  "paired transition balance")
            row.update({mode+"_diff": delta, mode+"_pp": pp, mode+"_passed": int(ok),
                        mode+"_omission_failures": "|".join(omit)})
            status[arm][mode].append((ds+"/"+metric, ok, not omit))
        report.append(row)
    check(seen == {k for k in pairs if k[1] == "*"}, "missing paired comparison")
    gates = []
    for arm, by_mode in sorted(status.items()):
        row = dict(arm=arm, reference=d86.BASE)
        for mode, flags in by_mode.items():
            check(len(flags) == 6, "six endpoints required")
            row.update({mode+"_passed": int(all(v for _, v, _ in flags)),
                        mode+"_failures": "|".join(k for k, v, _ in flags if not v),
                        mode+"_omission_stable": int(all(v and z for _, v, z in flags))})
        gates.append(row)
    return report, gates


def save(path, rows):
    data = iter(rows)
    first = next(data)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(first), lineterminator="\n")
        w.writeheader()
        w.writerow(first)
        w.writerows(data)


def main(path):
    import study as st
    job = st.get(path)
    ids, obs, prev, evidence = load(st, job)
    old, cuts, original = original_tables(st, ids, obs, prev)
    out = path.parent/"out"
    out.mkdir()
    with (out/"cases.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CASE)
        tables, thresholds, calls, stats = evaluate(ids, obs, d86.ARMS, writer.writerow, st.check_stop)
    crosscheck(tables, thresholds, old, cuts)
    pairs, high = contrasts(ids, obs, calls, d86.ARMS, HIGH)
    paired_rows, gates = comparisons(pairs, original)
    save(out/"thresholds.csv", thresholds)
    for name, pooled in (("pooled", True), ("products", False)):
        save(out/(name+".csv"), (dict(dataset=d, product=prod, role=role, arm=a, branch=b, size=k, **c)
             for (d,prod,role,a,b,k), c in sorted(tables.items()) if (prod == "*") == pooled))
    save(out/"paired.csv", paired_rows)
    save(out/"paired_products.csv", (dict(dataset=d, product=q, arm=a, reference=d86.BASE, metric=m, **v)
                                     for (d,q,a,m), v in sorted(pairs.items()) if q != "*"))
    save(out/"gates.csv", gates)
    save(out/"high.csv", (dict(dataset=d, product=q, role=r, arm=a, reference=PARENT, metric=m, **v)
                           for (d,q,r,a,m), v in sorted(high.items())))
    stats.update(arms=d86.ARMS, images=len(ids), verified_d86_tables=prev["outputs"],
                 raw_cut_ne_snap=sum(t["raw_ne_snap"] for t in thresholds),
                 raw_snap_arm_mismatches=sum(c["raw_ne_snap"] for c in stats["arm_rows"].values()),
                 raw_snap_alarm_flips=sum(c["snap_to_raw_down"]+c["snap_to_raw_up"]
                                          for c in stats["arm_rows"].values()),
                 raw_snap_guard_flips=sum(r["snap_passed"] != r["raw_passed"] for r in paired_rows),
                 raw_snap_six_flips=sum(r["snap_passed"] != r["raw_passed"] for r in gates),
                 guard_changes={mode: sum(r[mode+"_passed"] != r["original_passed"] for r in paired_rows)
                                for mode in MODES[1:]},
                 six_changes={mode: sum(r[mode+"_passed"] != r["original_passed"] for r in gates)
                              for mode in MODES[1:]}, unique_counts=evidence["unique_counts"])
    paired.write(out/"summary.json", stats)
    paired.write(out/"audit.json", dict(parents=job["parents"], receipts=job["receipts"],
                                        samples=job["samples"], logits=evidence,
                                        outputs={p.name: st.sha(p) for p in sorted(out.iterdir())}))
    print(stats, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
