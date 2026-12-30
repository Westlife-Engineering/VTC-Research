"""T6 offline replay using only the accepted summaries and pre-registered sensitivity.

Run after exit, short, diagnosis and cascade-outcomes have passed their audits.
The label-free controls allocate a fixed budget within product × camera, jointly
over V and N. Only the post-hoc scoring stage uses labels or question availability.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import io
import json
import math
import os
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_guard_band_stats as stats
from .config import digest
from .inc_account import table
from .inc_fuse import read, require, sha, TARGETS
from .inc_fuse_stats import SUPPORTS
from .runlog import now, write_json

LOCK = "a2b4650272b3a37b28762087683964cdd9edfe164a9e3f61c502cd0a02ac9731"
X_HASHES = {
    "audit.json": "00293687b0a2070e5f1be014725203f433aabac7b4b1a2182840a4ccf0c1fb81",
    "inputs.csv": "8b28b5d4112a4da367b8d9ef660d1fbe91d4a00d9937581bfb2120f7757f3699",
}
Y_MANIFEST = "96d3b6ce16b3d6d14abe6a884008ba90c7c933a8858450f8743e37283d3a3f7c"
BASE = {"all28": ("core12.pool", "m+g16"), "all20": ("late4.pool", "m+g16"),
        "g16": ("geometry", "g16")}
CONTROLS = (*BASE, "fixed28")
ROLES = ("V", "N")
ARMS = ("guard", "fixed28", "all28", "or_local", "all20", "g16",
        "mix", "append", "high_h", "mix_draw", "append_draw")


def input_tables(root, lock, hashes):
    lock_bytes = read(lock, hashes)
    require(hashes[str(lock)] == LOCK, "wrong T6 lock")
    plan = json.loads(lock_bytes)
    folder = root/"summary"
    names = ("exit", "short", "diagnosis", "cascade-outcomes")
    audits = {n: json.loads(read(folder/n/"audit.json", hashes)) for n in names}
    x = audits["exit"]
    require(x["schema"] == "e002-T4-v1" and Path(x["root"]) == root, "unexpected exit source")
    for name, value in X_HASHES.items():
        require(x["inputs"][str(Path(x["frozen"])/name)] == value, "X donor fingerprint changed")
    pool = {Y_MANIFEST: "Y", plan["W"]: "W"}[x["manifest"]]
    require(all(a["manifest"] == x["manifest"] for a in audits.values()), "mixed manifests")
    size = {"Y": 720, "W": 1080}[pool]
    require(x["pairs"] == audits["short"]["n"] == audits["diagnosis"]["pairs"] == size,
            "unexpected cohort size")
    require(all(Path(audits[n]["source"]) == root/"dataset" for n in ("short", "diagnosis")),
            "cross-run sources")

    def rows(name, file="cases.csv"):
        path = folder/name/file
        raw = read(path, hashes)
        require(audits[name]["sha"][file] == hashes[str(path)], f"{path} failed digest")
        return csv.DictReader(io.StringIO(raw.decode()))

    folds = index((z for z in rows("exit", "folds.csv") if z["policy"] == "frozen"),
                  lambda z: (z["support"], z["batch"], z["product"]))
    exits = index((z for z in rows("exit") if z["policy"] == "frozen" and z["arm"] in CONTROLS),
                  lambda z: (z["support"], z["pair_id"], z["role"], z["arm"]))
    short = index((z for z in rows("short") if z["arm"].removesuffix(".r2") in
                   ("core12.pool", "late4.pool")), lambda z: (
                       "R2" if z["arm"].endswith(".r2") else "R1", z["pair_id"],
                       z["arm"].removesuffix(".r2")))
    diag = index((z for z in rows("diagnosis") if z["policy"] == "frozen" and
                  (z["arm"], z["method"]) in BASE.values()), lambda z: (
                      z["support"], z["pair_id"], z["arm"], z["method"], int(z["target"])))
    ref = index((z for z in rows("cascade-outcomes") if z["arm"] in CONTROLS),
                lambda z: (z["support"], z["pair_id"], z["arm"]))
    for source, upstream in (("cascade-outcomes", "diagnosis"), ("cascade-outcomes", "short"),
                             ("diagnosis", "short")):
        for file in ("audit.json", "cases.csv"):
            path = str(folder/upstream/file)
            require(audits[source]["inputs"][path] == hashes[path], "source hash disagreement")
    if pool == "Y":
        require(all(hashes[k] == v for k, v in plan["Y"].items()), "Y exposure sources changed")
    ids = sorted({k[1] for k in exits})
    require(len(ids) == size and len(exits) == size*16 and len(short) == size*4 and
            len(diag) == size*12 and len(ref) == size*8, "unmatched controls")
    products = x["products"]
    require(len(products) == 18 and len(folds) == 36*len(x["batches"]), "fold count")
    require(len({r["fit_sha"] for r in folds.values()}) == 18, "unexpected donor folds")
    for s in SUPPORTS:
        for p in products:
            donor = [folds[s, b, p] for b in x["batches"]]
            require(all(int(r["n_fit"]) == 340 and int(r["n_held"]) == 10 for r in donor)
                    and len({tuple(v for k,v in r.items() if k != "batch") for r in donor}) == 1,
                    "expected identical frozen X columns across batches")
            for key in ("g16_sd", "m_sd"):
                require(0 < float(donor[0][key]) < math.inf, "invalid normal donor sd")
    require(Counter(exits["R1", i, "V", "all28"]["batch"] for i in ids) == x["batches"],
            "batch count")
    for s in SUPPORTS:
        sizes = Counter((exits[s,i,"V","all28"]["batch"], exits[s,i,"V","all28"]["product"])
                        for i in ids)
        require(sizes == {(b,p):10 for b in x["batches"] for p in products}, "unbalanced batches")
    for pid in ids:
        for role in ROLES:
            a, b = [exits[s,pid,role,"all28"] for s in SUPPORTS]
            require(a["view_id"] == b["view_id"] and a["support_view"] != b["support_view"],
                    "query changed or reused support")
    return pool, x, ids, folds, exits, short, diag, ref


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f"duplicate row {k}")
        result[k] = row
    return result


def score28(m, g, fold):
    return ((m - float(fold["m_mean"])) / float(fold["m_sd"]) +
            (g - float(fold["g16_mean"])) / float(fold["g16_sd"]))


def features(ids, s, folds, exits, short):
    """Verify m + g16, pure geometry, fixed28 and all20 before routing."""
    samples = {}
    for pid in ids:
        for role in ROLES:
            key = s, pid, role
            old = exits[key+("all28",)]
            fold = folds[s, old["batch"], old["product"]]
            g, h = float(old["g16"]), float(old["h16"])
            raw = short[s, pid, "core12.pool"]
            z = score28(float(raw[role.lower()]), g, fold)
            require(all(math.isfinite(v) for v in (z, g, h)), "nonfinite input")
            gm, hm = float(fold["g16_median"]), float(fold["h16_median"])
            for arm in CONTROLS:
                v = exits[key+(arm,)]
                require(all(v[k] == old[k] for k in ("product", "camera", "batch", "view_id",
                          "support_view", "code", "bin", "g16", "h16")), "misaligned exit arms")
                require(int(v["call"]) == (g >= gm if arm == "fixed28" else arm != "g16"),
                        "exit call disagreement")
                for t in TARGETS:
                    bit = int(v[f"base{t}"])
                    if arm == "g16":
                        require(bit == (g > float(fold[f"g16_t{t}"])), "geometry mismatch")
                    elif arm != "all20":
                        require(bit == (z > float(fold[f"original_t{t}"])), "m+g16 mismatch")
                    require(bit in (0,1) and int(v[f"hit{t}"]) ==
                            bit * int(arm != "fixed28" or g >= gm), "exit flag disagreement")
            # Blinded tie-break/A-B draw keys do not encode the role or any view path.
            token = sha(f"T6|{s}|{pid}|{g.hex()}|{h.hex()}".encode())
            samples[pid, role] = dict(product=old["product"], camera=old["camera"], token=token,
                g=g, h=h, gm=gm, hm=hm, cut=gm-.25*float(fold["g16_sd"]), score=z)
    return samples


def allocate(samples):
    """Design-based expectations plus one deterministic uniform hash draw per budget."""
    strata = defaultdict(list)
    calls = {}
    for key, r in samples.items():
        strata[r["product"], r["camera"]].append(key)
        before = r["g"] >= r["gm"]
        calls[key] = dict(fixed28=int(before), guard=int(r["g"] >= r["cut"]),
                          or_local=int(before or r["h"] >= r["hm"]), all20=1, all28=1, g16=0)
        require(calls[key]["guard"] >= before, "new exit stricter than old")
    budgets = []
    for (p, c), keys in sorted(strata.items()):
        require(len({samples[k]["token"] for k in keys}) == len(keys), "nonunique blind token")
        n = len(keys)
        skipped = [k for k in keys if not calls[k]["fixed28"]]
        total = sum(calls[k]["guard"] for k in keys)
        extra = total - (n-len(skipped))
        require(0 <= extra <= len(skipped), "invalid add-back count")

        def draw(eligible, count, salt):
            return set(sorted(eligible, key=lambda k: sha((salt+samples[k]["token"]).encode()))[:count])

        mix = draw(keys, total, "mix")
        append = draw(skipped, extra, "append")
        high = set(sorted(skipped, key=lambda k: (-samples[k]["h"], samples[k]["token"]))[:extra])
        for k in keys:
            prior = calls[k]["fixed28"]
            calls[k].update(mix=total/n, mix_draw=int(k in mix),
                            append=1. if prior else extra/len(skipped),
                            append_draw=prior+int(k in append), high_h=prior+int(k in high))
        totals = {a:sum(calls[k][a] for k in keys) for a in
                  ("mix", "append", "high_h", "mix_draw", "append_draw")}
        for a, count in totals.items():
            require(math.isclose(count, total, abs_tol=1e-10, rel_tol=0),
                    f"unmatched camera budget {a}")
        budgets.append(dict(product=p, camera=c, n=n, skipped=len(skipped), added=extra, calls=total, **totals))
    return calls, budgets


def evaluate(call, arm, decision, geo, grade):
    """Labels enter only after the call action has been finalized. Return paired costs."""
    mixed = arm in ("mix", "mix_draw", "g16")
    rows = 20 if arm == "all20" else 28
    result = {}
    for role, event in zip(ROLES, ("hit", "fp")):
        field = "alarm" if role == "V" else "fp"
        p = call[role]
        alternate = (1-p)*int(geo[field]) if mixed else 0
        alarm = p*int(decision[field]) + alternate
        result[event] = alarm
        has_type = bool(grade[role+"_type_truth"])
        t = alarm * int(has_type)
        result[role+"_binary"] = p
        result[role+"_type"] = t
        result[role+"_visual"] = rows*(p+t)
        # On a geometry-only alert, the four votes and possible follow-up need the late tower.
        result[role+"_blocks"] = 16+16*(p+alternate)
        if role == "V":
            available = bool(grade["V_location_truth"])
            require(available == bool(decision["located"]) == bool(geo["located"]),
                    "location eligibility disagreement")
            located = p*int(decision["located"] or 0)
            if mixed:
                located += (1-p)*int(geo["located"] or 0)
            result.update(V_no_type=alarm-t, located=located if available else None,
                          type_correct=t*int(grade["V_type"]) if has_type else None,
                          joint=located*int(grade["V_type"]) if available and has_type else None)
        else:
            require(has_type, "missing normal type")
            result["n_type_wrong"] = alarm*(1-int(grade["N_type"]))
            result["n_position"] = alarm
    return result


def verify_pair(s, pid, t, exits, short, diag):
    """Cross-check shared IDs, endpoints, missing questions and four-vote outcomes."""
    old = exits[s, pid, "V", "all28"]
    normal = exits[s, pid, "N", "all28"]
    meta = {k: old[k] for k in ("product", "camera", "batch", "code", "bin")}
    require(all(old[k] == normal[k] for k in ("product", "camera", "batch", "support_view")),
            "support or pair disagreement")
    truth = short["R1", pid, "core12.pool"]
    for arm, (name, method) in BASE.items():
        row = diag[s, pid, name, method, t]
        require((row["product"], row["batch"]) == (meta["product"], meta["batch"]),
                "diagnosis source disagreement")
        for role, k in zip(ROLES, ("alarm", "fp")):
            require(row[k] == exits[s, pid, role, arm][f"hit{t}"], "diagnosis flag disagreement")
        require(row["fp_position"] == row["fp"], "missed false position")
        if arm == "g16":
            continue
        raw = short[s, pid, name]
        require(all(raw[k] == meta[k] for k in ("product","camera","code","bin")), "short identity")
        for role in ROLES:
            for kind in ("type", "location"):
                key = role+"_"+kind
                expected = raw[key+"_truth"]
                require(expected == truth[key+"_truth"] and bool(expected) == bool(raw[key]),
                        "truth or eligibility changed")
                if expected:
                    require(int(raw[key]) == (raw[key+"_pred"] == expected), "answer mismatch")
        scored = evaluate(dict(V=1, N=1), arm, row, row, raw)
        for k, d in (("type_correct", "type_correct"), ("joint", "located_joint")):
            require(scored[k] == (int(row[d]) if row[d] else None), "type or joint discrepancy")
    return meta


def replay(ids, folds, exits, short, diag, ref):
    data = defaultdict(list)
    budgets = []
    for s in SUPPORTS:
        samples = features(ids, s, folds, exits, short)
        calls, records = allocate(samples)
        budgets.extend(dict(support=s, **r) for r in records)
        for pid in ids:
            for t in TARGETS:
                meta = verify_pair(s, pid, t, exits, short, diag)
                geo = diag[s, pid, "geometry", "g16", t]
                for a in ARMS:
                    raw = "all20" if a == "all20" else "all28"
                    name, method = BASE[raw]
                    decision = diag[s, pid, name, method, t]
                    outcomes = evaluate({r: calls[pid, r][a] for r in ROLES}, a, decision, geo,
                                        short[s, pid, name])
                    rec = dict(target=t, support=s, arm=a, pair_id=pid, **meta, **outcomes)
                    if t == 10 and a in CONTROLS:
                        previous = ref[s, pid, a]
                        require(all(str(rec[k] if rec[k] is not None else "") == v
                                    for k, v in previous.items()), f"cascade mismatch {s} {pid} {a}")
                    for role in ROLES:
                        x = samples[pid, role]
                        for k in ("g", "h", "gm", "hm", "cut", "score"):
                            rec[f"{role}_{k}"] = x[k]
                    data[t, s, a].append(rec)
    return data, budgets


def cross_check(root, tables, hashes):
    """Reproduce pre-existing control totals and intervals, including the original screen."""
    folder = root/"summary/cascade-outcomes"
    audit = json.loads(read(folder/"audit.json", hashes))
    counts = {}
    for name, columns, n in (("main", ("support","arm"), 12), ("cost", ("support","arm"), 8),
             ("ci", ("support","arm","reference","metric"), 18), ("screen", ("support","metric"), 8)):
        path = folder/(name+".csv")
        raw = read(path, hashes)
        require(sha(raw) == audit["sha"][path.name], "changed cascade summary")
        key = lambda z:tuple(z[k] for k in columns)
        prior = index(csv.DictReader(io.StringIO(raw.decode())), key)
        matched = fields = 0
        for z in tables[name]:
            if z.get("target", 10) != 10 or z["arm"] not in CONTROLS or key(z) not in prior:
                continue
            matched += 1
            for k, expected in prior[key(z)].items():
                require(expected == str(z[k]) or math.isclose(float(expected), float(z[k]),
                        rel_tol=1e-12, abs_tol=1e-12), f"control mismatch {name} {key(z)} {k}")
                fields += 1
        require(matched == n, f"missing controls in {name}")
        counts[name] = dict(rows=matched, fields=fields)
    return counts


def run(root, lock, out):
    started = now()
    require(not out.exists(), "use a fresh output directory")
    hashes = {}
    pool, prior, ids, folds, exits, short, diag, ref = input_tables(root, lock, hashes)
    data, budgets = replay(ids, folds, exits, short, diag, ref)
    tables, checks = stats.summarize(data, ARMS, prior)
    controls = cross_check(root, tables, hashes)
    tables.update(budgets=budgets, cases=[r for rows in data.values() for r in rows])
    source_dir = Path(__file__).parent
    source = {name: digest(source_dir/name) for name in (
        "inc_guard_band.py", "inc_guard_band_stats.py", "inc_fuse.py", "inc_fuse_stats.py",
        "config.py", "runlog.py", "inc_account.py", "../tests/test_inc_guard_band.py")}
    require(all(digest(k) == v for k,v in hashes.items()), "input changed during replay")
    out.mkdir(exist_ok=False, parents=True)
    sha_out = {}
    for k, rows in tables.items():
        path = out/(k+".csv")
        table(path, rows)
        sha_out[path.name] = digest(path)
    write_json(out/"audit.json", dict(
        schema="e002-T6-v1", root=str(root), pool=pool, manifest=prior["manifest"],
        started=started, finished=now(), command=shlex.join(sys.orig_argv), cwd=str(Path.cwd()),
        source=source, module=source["inc_guard_band.py"], python=sys.version, numpy=np.__version__,
        pairs=len(ids), lock=str(lock), lock_sha=LOCK, inputs=hashes, sha=sha_out, arms=ARMS,
        source_dir=str(source_dir), environment={k:os.environ.get(k) for k in (
            "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
        primary="frozen/guard/10", strata_reference="all28", products=prior["products"],
        batches=prior["batches"], records={k:len(v) for k,v in tables.items()}, frozen=prior["frozen"], frozen_sha=X_HASHES,
        control_check=controls, cascade_checked=len(ref), diagnosis_checked=len(diag), exit_checked=len(exits),
        seed=42, draws=4000, weights_sha=prior["weights_sha"], checks=checks,
        scope="Offline only. Y explored, W rule specified before scoring. No timing or pixel-level T6 run. "
              "X other 17 products, 340 normals. g16 >= X median - 0.25 population sd. Original strict "
              "m+g16 10% gates, 5% sensitivity, no refitting. all20 decisions use verified exit and "
              "diagnosis flags. All m+g16 for 28 rows recomputed from short margins and fold parameters. "
              "Per-pair *_score always denotes the 28-row full-call margin after fusion. "
              "Question eligibility never determines an alarm. Every false alarm emits a location. "
              "Normal wrong type includes invalid. Blocks count per-query tower depth. A geometry-only "
              "alarm requires late features and is charged 32 blocks. "
              "Types cost one call per alarm with an available question, four-vote location costs no LLM. "
              "Visual rows exclude creating or looking up the reference, no speedup estimate.",
        random="Within each product-camera, V and N pooled over batches. mix assigns k of n to all28, "
               "remainder to geometry with core12 type follow-up. append and high_h keep fixed28 calls "
               "and add k-k0 among skips uniformly or by descending h16. mix and append give exact "
               "expected outcomes under uniform sampling without replacement, independent by support. "
               "*_draw is a single matched deterministic hash assignment. Bootstrap intervals for the "
               "expectation do not include random draw variation. All matched budgets are offline.",
        metrics="Paired product bootstrap with calibration held fixed. V intersection, N union across "
                "supports. Costs per single support. Fractions, not percentage points. Binary event "
                "gains/losses are counts. For costs, gains/losses are positive/negative amounts. "
                "The saved_binary denominator uses paired average savings over V and N. The unit of "
                "resampling is product. The product count is 18. QS keeps all binary cases regardless "
                "of missing type questions. Intervals are exploratory. The 10% screen uses both limits, "
                "sum of QS recoveries and no FP excess vs always-28."))
    print(pool, out, checks, {k: len(v) for k, v in tables.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "lock", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.lock.resolve(), args.out.resolve())
