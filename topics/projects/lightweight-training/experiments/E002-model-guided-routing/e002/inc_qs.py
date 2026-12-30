"""Qwen type scores only. Keep the generated answer and its none/invalid gate.

QS denotes missing parts and YW denotes foreign objects. A large QS minus YW
may favor missing parts even if an unrelated defect currently wins. This is
a one-sided, exploratory reranker. A gain with few YW examples can be just
a class-prior effect. Compare equal weight substitutions, a symmetric rule,
a fixed unit bonus and a single constant matching unlabeled parent switches.
Only the constant control uses a parent-calibrated scalar at inference.

Run with --parent P --increment R --out NEW for parent rows. Add --target X
for an expansion with dataset/data and work/<wave>/<shard>/answers/native.jsonl.
Override --waves for new expansion stages. Missing arms and menu combinations
are counted in coverage.csv. menus.csv uses intersections only. cases.csv keeps
'actual' for the original generated semantic and 'answer' for the score readout.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

from .config import digest
from .questions import DEFECT_LABELS, NONE, reordered
from .scoring import parse

ARMS = {"late24.avg64": (64, 24), "k24.avg64": (64, 24), "q16.pool": (16, 72)}
CODES = tuple(DEFECT_LABELS)
METHODS = ("raw", "minus_YW", "plus_1", "parent_constant", "symmetric", "minus_mean",
           *("minus_" + c for c in CODES if c not in ("QS", "YW")))
WAVES = ("fresh01a", "fresh01b", "fresh02a", "fresh02b", "fresh03b")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def choose(scores, old, method, constant=0.0):
    """Only use the current eight semantic logits and its existing concrete choice.

    sum of the gap to the winner and the signed QS contrast must be strictly
    positive. Keep an existing QS answer, including exact ties. In the symmetric
    stress test the same rule also promotes YW when the contrast is negative.
    """
    if old not in CODES or method == "raw":
        return old
    q, y = scores["QS"], scores["YW"]
    peak = max(scores.values())
    if method == "symmetric" and y > q:
        return "YW" if y - peak > -(y - q) else old
    if method == "plus_1":
        bonus = 1.
    elif method == "parent_constant":
        bonus = constant
    elif method == "minus_mean":
        bonus = q - sum(scores.values()) / len(CODES)
    elif method == "symmetric":
        bonus = q - y
    else:
        check(method in METHODS, "unknown method")
        bonus = q - scores[method.removeprefix("minus_")]
    return "QS" if q - peak > -bonus else old


def match_switches(inputs):
    """One parent constant per budget, using BOTH roles pooled without labels.

    Find the attainable switch count nearest the target. Never split identical
    margins. Prefer fewer changes in a tie. Keep the same value for both menus,
    both supports and all products. The parent result itself is descriptive.
    """
    gaps = Counter()
    target = 0
    for s, old in inputs:
        if old in CODES and old != "QS":
            gaps[max(s.values()) - s["QS"]] += 1
            target += choose(s, old, "minus_YW") != old
    opts = [(0, 0.)]
    seen = 0
    for g, count in sorted(gaps.items()):
        seen += count
        opts.append((seen, math.nextafter(g, math.inf)))
    achieved, bonus = min(opts, key=lambda t: (abs(t[0]-target), t[0]))
    return dict(eligible=sum(gaps.values()), target=target, achieved=achieved, bonus=bonus)


def parse_row(z, base, pair, arm):
    q = reordered(base) if z["variant"] == "shift" else base
    expected = "r2" if z["support"] == "R2" else "base"
    check(z["variant"] in (expected, "shift") and z["asked_id"] == q["question_id"], "wrong prompt")
    check(all(z[k] == q[k] for k in ("truth_letter", "truth_semantic", "pair_id", "role",
                                      "product", "camera", "view_id", "kind")), "metadata mismatch")
    check(z["body_sha256"] == hashlib.sha256(q["body"].encode()).hexdigest(), "wrong menu")
    check(z["support"] in ("R1", "R2") and z["status"] == "passed", "bad status")
    check((z["input"]["rows_ref"], z["input"]["rows_query"]) == ARMS[arm], "wrong budget")
    check(z["key"] == [z["arm"], z["variant"], base["question_id"]], "wrong key")
    menu = q["menu"]
    check(set(menu.values()) == {*CODES, NONE} and len(menu) == 9 and
          menu[q["truth_letter"]] == q["truth_semantic"], "wrong semantics")
    check(set(z["scores"]) == set(menu) and all(math.isfinite(x) for x in z["scores"].values()),
          "invalid scores")
    answer = z["answer"]
    check(answer["decode_ok"] and answer["ids"][0] == answer["first_token"], "bad decode")
    old = menu.get(parse("type", answer["text"], menu), "invalid")
    # Match scoring.rank_of_truth's alphabetic first-letter rule, even for a rotated menu.
    s = {menu[a]: z["scores"][a] for a in sorted(menu) if menu[a] != NONE}
    best = max(s, key=s.get)
    return dict(question_id=base["question_id"], product=q["product"], pair_id=q["pair_id"],
                camera=q["camera"], batch=pair.get("batch", "parent"), role=q["role"],
                truth=q["truth_semantic"], actual=old, best=best, scores=s,
                tie=int(answer["bf16_tie"]), forced_tie=int(list(s.values()).count(s[best]) > 1),
                library_changed=int(answer["first_token"] != answer["library_token"]))


def lines(path):
    with path.open() as f:
        yield from map(json.loads, f)


def load(source, shards, hashes, parent=False):
    folder = source / "data"
    manifest = folder / "MANIFEST.sha256"
    hashes[str(manifest)] = digest(manifest)
    expected = {n: h for h, n in (s.split(maxsplit=1) for s in manifest.read_text().splitlines())}
    for name in ("questions.jsonl", "pairs.jsonl"):
        path = folder / name
        hashes[str(path)] = digest(path)
        check(hashes[str(path)] == expected[name], "manifest mismatch")
    qs = {}
    for q in lines(folder / "questions.jsonl"):
        if q["kind"] == "type":
            check(q["question_id"] not in qs, "duplicate question")
            qs[q["question_id"]] = q
    pairs = {p["pair_id"]: p for p in lines(folder / "pairs.jsonl")}
    check(Counter((q["pair_id"], q["role"]) for q in qs.values()) ==
          Counter((p, r) for p in pairs for r in ("normal", "visible")), "incomplete type pair")
    by = defaultdict(dict)
    files = [(source / "answers/main.jsonl", None)] if parent else []
    for shard in sorted(shards):
        meta = shard / "provenance/native.json"
        if not meta.exists():
            continue
        m = json.loads(meta.read_bytes())
        if "type" not in m["kinds"] or not set(m["arms"]).intersection(ARMS):
            continue
        receipt = shard / "logs/latest.json"
        check(json.loads(receipt.read_bytes())["passed"], f"failed shard {shard}")
        check(Path(m["source"]).resolve() == source and m["manifest"] == hashes[str(manifest)],
              f"wrong source {shard}")
        check(m["pairs_sha"] == digest(shard / "pairs.json"), "shard pairs mismatch")
        m["shard_keys"] = set(json.loads((shard / "pairs.json").read_bytes()))
        for path in (meta, receipt, shard / "pairs.json"):
            hashes[str(path)] = digest(path)
        files.append((shard / "answers/native.jsonl", m))
    for file, meta in files:
        hashes[str(file)] = digest(file)
        for z in lines(file):
            if z["kind"] != "type":
                continue
            if meta is None:
                if z["arm"] != "q16-global" or z["support"] != "R1":
                    continue
                arm = "q16.pool"
            else:
                arm = z["arm"]
                if arm not in ARMS:
                    continue
                check(z["pair_id"] in meta["shard_keys"], "outside shard")
                check(arm in meta["arms"] and meta["support"] == z["support"] and
                      meta["shift"] == (z["variant"] == "shift"), "unexpected arm or variant")
            qid = z["question_id"]
            group = by[arm, z["support"], "shift" if z["variant"] == "shift" else "base"]
            check(qid in qs and qid not in group, f"foreign or repeated item {qid}")
            pair = pairs[z["pair_id"]]
            if meta is not None:
                check(z["selection"]["support_view_id"] == pair["support"][z["support"]], "wrong support")
            group[qid] = parse_row(z, qs[qid], pair, arm)
    check(by, f"no eligible records {source}")
    return by, qs


def measures(row, method, bonus):
    s, old, best, truth = (row[k] for k in ("scores", "actual", "best", "truth"))
    new = choose(s, old, method, bonus)
    forced = choose(s, best, method, bonus)
    ok, was = new == truth, old == truth
    return dict(answer=new, forced=forced, n=1, correct=int(ok), original=int(was),
                saved=int(ok and not was), lost=int(was and not ok), net=int(ok)-int(was),
                switched=int(old != new), none=int(new == NONE), invalid=int(new == "invalid"),
                QS=int(new == "QS"), YW=int(new == "YW"),
                forced_correct=int(forced == truth), forced_QS=int(forced == "QS"),
                forced_YW=int(forced == "YW"), tie=row["tie"], forced_tie=row["forced_tie"],
                library_changed=row["library_changed"])


def counts(rows):
    return Counter({k: sum(x[k] for x in rows) for k, v in rows[0].items() if isinstance(v, int)})


def emit(file, rows):
    with file.open("x", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def report(by, qs, calibration, out):
    summary, omitted, menus, coverage, cases = [], [], [], [], []
    for arm in ARMS:
        for support in ("R1", "R2"):
            for variant in ("base", "shift"):
                ids = by.get((arm, support, variant), {})
                coverage.append(dict(arm=arm, support=support, variant=variant, n=len(ids),
                                     expected=len(qs), missing=len(qs)-len(ids)))
    for (arm, support, variant), ids in sorted(by.items()):
        bonus = calibration[arm]["bonus"]
        for method in METHODS:
            header = dict(arm=arm, support=support, variant=variant, method=method)
            bins, products = defaultdict(list), defaultdict(list)
            for qid, row in sorted(ids.items()):
                r = measures(row, method, bonus)
                role = row["role"]
                bins[role, "all"].append(r)
                bins[role, "truth_" + row["truth"]].append(r)
                bins[role, "batch_" + row["batch"]].append(r)
                products[role, row["product"]].append(r)
                s = row["scores"]
                cases.append(dict(header, **{k: v for k, v in row.items() if k not in ("scores","tie",
                                  "forced_tie","library_changed")}, gap=s[row["best"]]-s["QS"],
                                  contrast=s["QS"]-s["YW"], **r))
            for code in CODES:
                bins["visible", "truth_" + code]
            zeros = dict.fromkeys(counts(next(iter(bins.values()))), 0)
            for (role, group), rows in sorted(bins.items()):
                c = counts(rows) if rows else zeros
                summary.append(dict(header, role=role, group=group, **c))
            totals = {role: counts(bins[role, "all"]) for role in {x[0] for x in products}}
            for (role, product), rows in sorted(products.items()):
                total, removed = totals[role], counts(rows)
                omitted.append(dict(header, role=role, omitted=product,
                                    **{k: v - removed[k] for k, v in total.items()}))
            if variant != "shift":
                continue
            base = by.get((arm, support, "base"), {})
            for role in ("normal", "visible"):
                same = sorted(k for k in ids.keys() & base.keys() if ids[k]["role"] == role)
                results = [(measures(base[k], method, bonus), measures(ids[k], method, bonus)) for k in same]
                menus.append(dict(header, role=role, n=len(same),
                                  base=sum(a["correct"] for a,b in results),
                                  shift=sum(b["correct"] for a,b in results),
                                  both=sum(a["correct"] * b["correct"] for a,b in results),
                                  both_original=sum(a["original"] * b["original"] for a,b in results),
                                  disagreed=sum(a["answer"] != b["answer"] for a,b in results)))
    for name, rows in (("main",summary),("minus_product",omitted),("menus",menus),
                       ("coverage",coverage),("cases",cases)):
        emit(out / f"{name}.csv", rows)
    return coverage


def evaluate(parent, increment, target, waves, out):
    root = Path(__file__).resolve().parent
    hashes = {str(p):digest(p) for p in (root / f"{m}.py" for m in ("inc_qs","questions","scoring","config"))}
    shards = [p for name in ("mech03/late-*", "native03/a1c-*") for p in (increment / "work").glob(name)]
    original, pq = load(parent, shards, hashes, parent=True)
    calibration = {}
    for arm in ARMS:
        rows = original[arm, "R1", "base"]
        check(rows.keys() == pq.keys(), f"incomplete parent calibration {arm}")
        calibration[arm] = match_switches((x["scores"], x["actual"]) for x in rows.values())
    if target is None:
        by, qs = original, pq
    else:
        check(all(Path(x).name == x and x not in ("", ".", "..") for x in waves), "invalid wave")
        folders = [target / "work" / name for name in waves]
        check(all(f.is_dir() for f in folders), "missing target wave")
        by, qs = load(target / "dataset", [p for f in folders for p in f.iterdir() if p.is_dir()], hashes)
        check(not (qs.keys() & pq.keys()), "target overlaps parent")
    out.mkdir(parents=True, exist_ok=False)
    coverage = report(by, qs, calibration, out)
    audit = dict(parent=str(parent), increment=str(increment), target=str(target) if target else "parent",
                 waves=waves if target else [], n_questions=len(qs), calibration=calibration,
                 coverage=coverage, inputs=hashes, outputs={p.name:digest(p) for p in out.glob("*.csv")})
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(dict(n_questions=len(qs), groups=len(by), calibration=calibration)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent","increment","out","target"):
        parser.add_argument("--" + key, type=lambda x: Path(x).resolve(), required=key != "target")
    parser.add_argument("--waves", nargs="+", default=WAVES)
    args = parser.parse_args()
    evaluate(args.parent, args.increment, args.target, args.waves, args.out)
