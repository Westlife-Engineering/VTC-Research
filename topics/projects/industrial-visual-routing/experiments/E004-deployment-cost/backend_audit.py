"""Independent post-backend recalculation of all point estimates and timing primitives."""

from __future__ import annotations
from collections import Counter, defaultdict
from decimal import Decimal
import json, gzip, math, os, re, sys
from pathlib import Path
from statistics import mean
from Levenshtein import distance
from sklearn.metrics import average_precision_score, roc_auc_score
from audit_timing import BASE, PIDS, VERIFIED, PROOFS, checked, load, rows, audit


def evidence(score, d, split):
    manifest = load(BASE / "inputs" / (d + ".json"))
    reference = {r["id"]: r for r in manifest if r["split"] == split}
    if d == "TRODO":
        review = load(BASE / "inputs/TRODO.review.json")["by_id"]
        for k, s in reference.items():
            if k in review:
                s.update(review[k]["changes"])
    seen = set()
    with gzip.open(checked(score, d + "-" + split + ".jsonl.gz"), "rt") as f:
        for line in f:
            p = json.loads(line)
            a, b = p["eager"], p["sdpa"]
            key = a["arm"], a["id"]
            assert key not in seen and key == (b["arm"], b["id"])
            seen.add(key)
            src = reference[a["id"]]
            assert all(
                (x["category"], x["gold"], x["group"], x["source"], x["split"])
                == (src["category"], src["gold"], src["group_id"], d, split)
                for x in (a, b)
            )
            assert p["difference"]["text_changed"] == int(a["raw"] != b["raw"])
            yield src, a["arm"], p
    assert len(seen) == len(reference) * len(load(checked(score, "summary.json"))["arms"])


def ocr(src, r, c):
    trans = lambda x: chr(ord(x) - 65248) if "！" <= x <= "～" else x
    value = "".join(map(trans, r["raw"])).strip()
    valid = re.fullmatch(r"\d+(\.\d+)?", value, flags=re.ASCII) and r["stop"] != "limit"
    if not valid:
        value = ""
    assert r["valid"] == bool(valid) and value == r["prediction"]
    g = src["gold"]
    c["numeric"] += int(bool(value) and Decimal(value) == Decimal(src["numeric"]))
    c["n"] += 1
    if g is not None:
        assert r["ok"] == int(value == g)
        c["digits"] += int(value.replace(".", "") == g.replace(".", ""))
        c["exact"] += int(value == g)
        c["chars"] += len(g)
        c["errors"] += distance(g, value)
        c["verified"] += 1
        return int(value == g)


def defects(parts):
    collected = defaultdict(list)
    for rows in parts.values():
        target, log_odds, alert = zip(*rows)
        collected["auroc"].append(roc_auc_score(target, log_odds))
        collected["ap"].append(average_precision_score(target, log_odds))
        for metric, truth in (("recall", 1), ("fpr", 0)):
            collected[metric].append(
                mean(int(y) for x, y in zip(target, alert, strict=True) if x == truth)
            )
    return {k: mean(a) for k, a in collected.items()}


def quality(score):
    summary = load(checked(score, "summary.json"))
    scale, names = summary["scale"], summary["arms"]
    cutoffs = {(r["source"], r["category"], r["arm"]): r for r in rows(score, "cutoffs")}
    vals = {(r["source"], r["arm"], r["metric"]): r for r in rows(score, "quality")}
    drift = {
        (r["source"], r["arm"]): r
        for r in rows(score, "drift")
        if r["scope"] == "all" and r["split"] == "test"
    }
    count = Counter()
    for d in ("TRODO", "MVTec", "VisA", "KSDD2"):
        cal = defaultdict(list)
        limits = {}
        if d != "TRODO":
            for s, l, p in evidence(score, d, "cal"):
                assert not s["gold"] and s["official"] == "train"
                for backend in ("eager", "sdpa"):
                    r = p[backend]
                    assert math.isclose(r["s"], r["yes"] - r["no"], abs_tol=1e-6)
                    cal[backend, s["category"], l].append(r["s"])
                count["cal"] += 1
            for key, v in cal.items():
                backend, c, l = key
                limits[key] = sorted(v)[math.ceil(len(v) * 0.95) - 1]
                orig = cutoffs[d, c, l]
                assert len(v) == int(orig["n"]) and math.isclose(
                    float(orig[backend]), limits[key], abs_tol=1e-10
                )
                count["thresholds"] += 1
        numbers = defaultdict(Counter)
        records = defaultdict(lambda: defaultdict(list))
        moves = defaultdict(Counter)
        for s, l, p in evidence(score, d, "test"):
            count["test"] += 1
            decisions = []
            for backend in ("eager", "sdpa"):
                r = p[backend]
                if d == "TRODO":
                    ok = ocr(s, r, numbers[backend, l])
                else:
                    cat = s["category"]
                    flag = r["s"] > limits[backend, cat, l]
                    assert math.isclose(r["s"], r["yes"] - r["no"], abs_tol=1e-6)
                    assert int(flag) == r["alarm"] and r["threshold"] == limits[backend, cat, l]
                    ok = int(flag == s["gold"])
                    assert ok == r["ok"]
                    records[backend, l][cat].append((s["gold"], r["s"], flag))
                decisions.append(ok)
            if decisions[0] is not None:
                moves[l]["gain"] += decisions == [0, 1]
                moves[l]["loss"] += decisions == [1, 0]
        for l in names:
            assert all(int(drift[d, l][k]) == moves[l][k] for k in ("gain", "loss"))
            for backend in ("eager", "sdpa"):
                if d == "TRODO":
                    q = numbers[backend, l]
                    assert (q["verified"], q["n"], q["chars"]) == (1662, 1936, 9463)
                    xs = dict(
                        exact=q["exact"] / 1662,
                        digit_exact=q["digits"] / 1662,
                        numeric=q["numeric"] / 1936,
                        cer=q["errors"] / 9463,
                    )
                else:
                    xs = defects(records[backend, l])
                for m, x in xs.items():
                    target = float(vals[d, l, m][backend])
                    assert abs(x - target) < 1e-10, (d, l, m, backend, x, target)
                    count["point_estimates"] += 1
            count["two_way_transitions"] += 1
    assert count["test"] == summary["totals"]["test"] and count["cal"] == summary["totals"]["cal"]
    assert len(cutoffs) * 2 == count["thresholds"]
    assert count["point_estimates"] == 2 * len(vals) == 32 * len(names)
    return dict(count)


def main():
    dest = Path(sys.argv[1])
    score, bench, split = [BASE / n for n in os.environ["PARENTS"].split(",")]
    scale = load(checked(score, "summary.json"))["scale"]
    verified = quality(score)
    for run, suite in ((bench, "main"), (split, "segments")):
        assert load(run / "config.json")["parents"][0] == score.name
        audit(run, scale, suite)
    assert not PIDS["main"] & PIDS["segments"]
    assert VERIFIED["timed"] == ({"7B": 28, "3B": 8}[scale]) * (4 * 400 + 200)
    result = dict(quality=verified, scale=scale, rebuilt=VERIFIED, proofs=PROOFS, mismatches=0)
    (dest / "audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(result)


if __name__ == "__main__":
    main()
