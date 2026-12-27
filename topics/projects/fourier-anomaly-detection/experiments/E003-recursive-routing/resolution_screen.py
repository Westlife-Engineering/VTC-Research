"""R122. A-only necessary point conditions from signed compact exports. No timing decision."""
from __future__ import annotations

import csv
from fractions import Fraction
import json
import math
from pathlib import Path

import frontier as f


R, V, FULL = "r69_mad", "resize616", "Full"
MATCH, FRACTION, CROSS = "r122_match", "r122_fraction", "r122_cross"
LOW, HIGH, STATIC = "r122_L", "r122_H", "r122_A"
CANDIDATES = (MATCH, FRACTION, CROSS, LOW, HIGH, STATIC)
REPLAYS = ("r122_gate672", "r122_gate616")
ORIGINAL = (FULL, f.P, f.M, "ag", "A192", "AP192", "uniform", "X_RO_2_FO", "X_OO_8_FO")
PARENTS = {a: R if a == MATCH else MATCH for a in CANDIDATES}
PRODUCTS = {"VisA": 12, "MVTec": 15}


def _read(ev, tag, table):
    rows = f.source(ev, tag, table)
    path = f.BASE / tag / "source.json"
    meta = json.loads(path.read_text())
    run = f.BASE / "runs" / (meta["source"] + ".json")
    record = json.loads(run.read_text())
    assert record["kind"] == "score-only" and record["phase"] == tag and record["status"] == "passed"
    assert record["acceptance"]["receipt"] == meta["receipt"]
    assert record["acceptance"]["summary"]["sha256"] == meta["sha256"]
    if table == "transfer":
        assert meta["transfer"] == meta["tables"]["transfer.csv"]
    item = ev[str((path.parent / (table + ".csv")).relative_to(f.E))]
    item.update(registry=f.digest(run), receipt=meta["receipt"], summary=meta["sha256"])
    return rows


def _quality(rows):
    hits = {}
    for r in rows:
        key = r["arm"], r["dataset"]
        assert key not in hits
        hits[key] = f.hit(r)
    return {a: hits[a, "VisA"] + hits[a, "MVTec"] for a, _ in hits}


def half(q, j):
    old = q[R][j] - q[FULL][j]
    new = q[MATCH][j] - q[V][j]
    return old, new, 2*new - old


def verify_transfer(q, rows):
    """Cross-check the all-product result and the additive leave-product counts."""
    groups = {d: {} for d in f.DB}
    for r in rows:
        d, product = r["dataset"], r["removed"]
        assert product and product not in groups[d]
        n, old, new, twice = (int(r[k]) for k in ("n", "gain672", "gain616", "twice_margin"))
        assert 0 <= n <= f.DEN[3*f.DB.index(d)] and max(abs(old), abs(new)) <= n
        assert twice == 2*new - old
        assert r["half_point_ok"] == (str(int(twice >= 0)) if n else "")
        for key, numerator in (("gain672_pp", 100*old), ("gain616_pp", 100*new), ("point", 50*twice)):
            if n:
                # Only check the .7g display projection here. Decisions use integer counts.
                assert math.isclose(float(r[key]), numerator / n, rel_tol=5.1e-7, abs_tol=1.e-6)
            else:
                assert r[key] == ""
        groups[d][product] = (n, old, new, twice)
    for j, d in zip((0, 3), f.DB, strict=True):
        parts = groups[d]
        joint = parts.pop("*")
        assert joint == (f.DEN[j], *half(q, j))
        assert len(parts) == PRODUCTS[d]
        for i, total in enumerate(joint):
            assert sum(x[i] for x in parts.values()) == (len(parts) - 1)*total


def load():
    ev = {}
    q = _quality(_read(ev, "S122", "quality"))
    assert set(q) == {*CANDIDATES, *REPLAYS, *ORIGINAL, R, V}
    for tag, names in (("S01", ORIGINAL), ("S66", (R, f.P, f.M)), ("SV00", (V, FULL, f.P, f.M))):
        parent = _quality(_read(ev, tag, "quality"))
        for a in names:
            assert q[a] == parent["r66_typical_uen_mad" if a == R else a], (tag, a)
    verify_transfer(q, _read(ev, "S122", "transfer"))
    return ev, q


def delta(x, y, metric):
    """Candidate minus reference, equal dataset weights, in percentage points."""
    i = f.METRICS.index(metric)
    return sum(Fraction(50*(x[j] - y[j]), f.DEN[j]) for j in (i, i+3))


def _recall_fpr(x, y):
    return all(100*(x[j+1]-y[j+1]) >= -2*f.DEN[j+1] and
               100*(x[j+2]-y[j+2]) <= f.DEN[j+2] for j in (0, 3))


def check(q):
    out = []
    for a in (*CANDIDATES, *REPLAYS):
        x = q[a]
        direct = PARENTS.get(a)
        row = dict(arm=a, split="A", role="main" if a == MATCH else "control" if direct else "offline",
                   direct_parent=direct, **dict(zip(f.QKEYS, x, strict=True)))
        # The same signs apply to every reference. Lower FPR is better.
        for label, ref in (("direct", direct), ("r69", R), ("match", MATCH), ("p", f.P),
                           ("m", f.M), ("a672", "A192"), ("a616", STATIC), ("resize616", V)):
            if ref is None or ref == a:
                continue
            y = q[ref]
            gain = delta(x, y, "tiny_recall")
            fpr = delta(x, y, "fpr")
            row[label+"_gain_pp"] = float(gain)
            row[label+"_fpr_delta_pp"] = float(fpr)
            if direct:
                row["vs_"+label] = f.guard(x, y)
                if label in ("direct", "r69", "m"):
                    row[label+"_gain_ok"] = gain >= 2
                    row[label+"_fpr_ok"] = fpr <= -1
        if a == MATCH:
            for j, d in zip((0, 3), f.DB, strict=True):
                old, new, twice = half(q, j)
                row[d+"_gain672"] = old
                row[d+"_gain616"] = new
                row[d+"_twice_margin"] = twice
                row[d+"_half_ok"] = twice >= 0
            row["half_ok"] = all(row[d+"_half_ok"] for d in f.DB)
            row["resize616_recall_fpr_ok"] = _recall_fpr(x, q[V])
            row["own_points"] = (row["vs_r69"] and row["vs_p"] and row["half_ok"]
                                 and row["resize616_recall_fpr_ok"])
        elif direct:
            row["own_points"] = row["vs_match"] and row["vs_r69"]
        if direct:
            row["system_quality_necessary"] = all(row[k] for k in
                ("vs_direct", "vs_r69", "vs_p", "vs_m", "m_gain_ok"))
        out.append(row)
    return out


def publish():
    ev, q = load()
    rows = check(q)
    folder = f.BASE / "S122_screen"
    folder.mkdir(exist_ok=True)
    path = folder / "points.csv"
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(table=f.digest(path), script=f.digest(Path(__file__)), decision=f.digest(f.E/"records/R122.md"),
                plan=f.digest(f.E/"PLAN.md"), helper=f.digest(f.E/"frontier.py"), sources=ev, quality=q,
                split="A", order=f.QKEYS, denominators=f.DEN, parents=PARENTS, offline=REPLAYS,
                deltas="equal-weight candidate minus reference, percentage points",
                scope="necessary point conditions only")
    (folder/"source.json").write_text(json.dumps(meta, indent=2, sort_keys=True)+"\n")
    print(path.read_text())


if __name__ == "__main__":
    from control import lock
    with lock("timing", shared=True):
        publish()
