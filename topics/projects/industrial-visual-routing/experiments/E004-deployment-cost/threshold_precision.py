"""Verify strict decisions, and expose cutoffs that round-trip without a display-format policy."""

from collections import defaultdict
from pathlib import Path
import sys
import math

from analysis_core import verified_file
from shared.statistics_utils import write, read
from shared.evidence import raw_rows, parentruns, atomic, prepared, load
from shared.scoring import calibrate


def full_cutoffs(table):
    book = {}
    for r in read(table):
        k = (r["scale"], r["backend"], r["source"], r["category"], r["arm"])
        assert k not in book
        value = float.fromhex(r["hex"])
        assert math.isfinite(value) and value.hex() == float(r["decimal"]).hex()
        book[k] = value
    return book


def analyze(scale, d, cal, test, comparison):
    items = {p: {s["id"]: s for s in prepared(d, p)} for p in ("cal", "test")}
    assert items["cal"].keys().isdisjoint(items["test"])
    display = {}
    eager = load(verified_file(cal, d + ".thresholds.json"))
    exact = {(r["category"], r["arm"]): float(r["threshold"]) for r in eager["data"]}
    for r in read(verified_file(cal, d + ".thresholds.csv")):
        display["eager", r["category"], r["arm"]] = r["threshold"]
    for r in read(verified_file(comparison, "cutoffs.csv")):
        if r["source"] == d:
            key = r["category"], r["arm"]
            assert display[("eager", *key)] == r["eager"]
            display[("sdpa", *key)] = r["sdpa"]
    groups = defaultdict(lambda: {"cal": {}, "test": {}})

    def collect(b, split, r):
        i = r["id"]
        m = items[split][i]
        assert all(m[k] == r[k] for k in ("source", "split", "category", "gold"))
        assert r["group"] == m["group_id"] and r["scale"] == scale
        dest = groups[b, r["category"], r["arm"]][split]
        assert i not in dest and math.isfinite(r["s"])
        dest[i] = r["s"], r.get("threshold"), r.get("alarm"), r["gold"]

    for split, run in (("cal", cal), ("test", test)):
        for row in raw_rows(verified_file(run, d + ".jsonl.gz")):
            collect("eager", split, row)
        for pair in raw_rows(verified_file(comparison, f"{d}-{split}.jsonl.gz")):
            collect("sdpa", split, pair["sdpa"])
    assert groups.keys() == display.keys()
    outputs = []
    for (b, c, a), g in sorted(groups.items()):
        for split in items:
            assert g[split].keys() == {i for i, r in items[split].items() if r["category"] == c}
        t = calibrate([items["cal"][i] for i in g["cal"]], [r[0] for r in g["cal"].values()])
        if b == "eager":
            assert t == exact[c, a]
        text = display[b, c, a]
        assert text == format(t, ".12g")
        saved = list(g["test"].values())
        assert all(cut == t and rule == int(s > t) for s, cut, rule, y in saved)
        result = dict(
            scale=scale,
            backend=b,
            source=d,
            category=c,
            arm=a,
            decimal=repr(float(t)),
            hex=float(t).hex(),
            display_12g=text,
            normal_calibration=len(g["cal"]),
            test=len(saved),
            positive=sum(r[3] for r in saved),
            threshold_ties=sum(s == t for s, _, _, _ in saved),
            tp=sum(active and y for _, _, active, y in saved),
            fp=sum(int(active and not y) for _, _, active, y in saved),
        )
        for prefix, rounded in [("table", float(text)), ("two_places", round(t, 2))]:
            result[prefix + "_changed"] = int(rounded != t)
            for key, y in (("positive", 1), ("normal", 0)):
                sub = [(bool(active), s > rounded) for s, _, active, v in saved if v == y]
                result[prefix + "_" + key + "_on"] = sum(int(q and not p) for p, q in sub)
                result[prefix + "_" + key + "_off"] = sum(int(p and not q) for p, q in sub)
        outputs.append(result)
    return outputs


def main():
    dest = Path(sys.argv[1])
    cal3, test3, s3, cal7, test7, s7 = parentruns()
    records = []
    for k, x, y, z in [("3B", cal3, test3, s3), ("7B", cal7, test7, s7)]:
        for d in ("MVTec", "VisA", "KSDD2"):
            records.extend(analyze(k, d, x, y, z))
            print(k, d, len(records), flush=True)
    table = dest / "thresholds_exact.csv"
    write(table, records)
    book = full_cutoffs(table)
    assert len(book) == 1628
    totals = []
    for b, n in (("eager", 1068), ("sdpa", 560)):
        rows = [r for r in records if r["backend"] == b]
        assert len(rows) == n
        for prefix in ("table", "two_places"):
            fields = [k for k in rows[0] if k.startswith(prefix + "_")]
            counts = {f: sum(r[f] for r in rows) for f in fields}
            totals.append(
                dict(
                    backend=b,
                    rounding=prefix,
                    thresholds=n,
                    tests=sum(r["test"] for r in rows),
                    changed_cutoffs=counts.pop(prefix + "_changed"),
                    cutoffs_affecting_test=sum(any(r[f] for f in counts) for r in rows),
                    decision_flips=sum(counts.values()),
                    **{k[len(prefix) + 1 :]: v for k, v in counts.items()},
                )
            )
    write(dest / "rounding.csv", totals)
    atomic(
        dest / "summary.json",
        dict(
            thresholds=len(book),
            rule="strictly greater",
            mismatches=0,
            tests=sum(r["test"] for r in records),
            calibration=sum(r["normal_calibration"] for r in records),
            scope="all original and independently recalibrated SDPA arms; two decimal places shown for sensitivity",
        ),
    )


if __name__ == "__main__":
    main()
