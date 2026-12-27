"""DINO9. Re-evaluate DINO4 r15 with the same RGB and only post-encoder changes."""

import csv
from collections import defaultdict
import numpy as np
from common import OUT, expired, parent_file, save, sha
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups
from peakspace.peaks import ARMS
from peakspace.read import analysis, compare, MEAN
from scorecard import parents, read, table
from smalltower.pairs import formula, online, cutoff_law

SETTINGS = tuple(
    dict.fromkeys(
        [("g2", a) for a in ARMS]
        + [(a, "g2") for a in ARMS]
        + [(a, a) for a in ARMS]
        + [(a, b) for a in ("one", "heavy64") for b in ("physical10", "g4", "far32", "far64", "eight")]
    )
)
FIELDS = ("hit", "first", "hit8", "box", "cover", "cover8", "boxcover", "boxarea")


def load(job, p):
    rows, h, g, refs = groups(p)
    cfg = read(job, p + ".json")
    assert cfg["ids"] == [r["id"] for r in rows + h]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    assert cfg["tiny"] == [rows[i]["id"] for i in tiny]
    checks = {
        r["name"]: r["sha"]
        for r in csv.DictReader(parent_file(job, "checks.csv").open())
        if r["product"] == p
    }
    bank = {}
    with np.load(parent_file(job, p + ".npz"), allow_pickle=False) as data:
        for side in (280, 784):
            for arm in ARMS:
                prefix = f"{side}.{arm}."
                record = {}
                for c in ("score", "need", *FIELDS):
                    value = data[prefix + c]
                    assert sha(value.tobytes()) == checks[prefix + c]
                    record[c] = value
                record["z"] = standard(record["score"])
                bank[side, arm] = record
    return rows, h, g, tiny, bank


def evaluate(a, b, rows, g, tiny):
    x, y = a["z"], b["z"]
    s = formula(x, y, "r15")
    t = s[:16].max()
    flag, call = online(x, y, t, "r15")
    assert np.array_equal(flag, s > t)
    loc = {f: np.where(call[tiny], b[f], a[f]) for f in FIELDS}
    metric = analysis(s, g, rows, loc)
    r = metric[0]
    # For the m14 metric the stopping decision and its location must be
    # evaluated at each possible cutoff, not at the trainfit threshold.
    values, pmf = cutoff_law(s[g["neg"]])
    report, opened = online(x[tiny], y[tiny], values[:, None], "r15")
    np.testing.assert_allclose(pmf @ report, metric[-1], atol=2.0e-14)
    fixed = {k: r["m14_" + k] for k in ("hit", "hit8", "box")}
    for k in fixed:
        positions = np.where(opened, b[k][None], a[k][None])
        r["m14_" + k] = (pmf @ (report & positions)).mean()
    dev = np.arange(16, len(rows))
    need = b["need"][dev]
    use = call[dev]
    work = np.where(need <= 64, 64, np.where(need <= 256, 320, 320 + 56**2))
    r.update(
        calls=use.sum(),
        normal_calls=call[g["neg"]].sum(),
        tiny_calls=call[tiny].sum(),
        selected=(work * use).sum(),
        prefix64=(use & (need <= 64)).sum(),
        terminal=(use & (need > 256)).sum(),
        hit_gain=(~a["hit"] & loc["hit"]).sum(),
        hit_loss=(a["hit"] & ~loc["hit"]).sum(),
    )
    return metric, s, call


def main():
    job, old = parents()[:2]
    assert read(job)["d4"] == old
    records = defaultdict(list)
    for p in P:
        expired()
        rows, h, g, tiny, bank = load(job, p)
        ctrl = read(old, p + ".json")["plans"]["D280.D784.r15"]
        pred = {}
        for front, back in SETTINGS:
            key = front + "_" + back
            current, z, call = evaluate(bank[280, front], bank[784, back], rows, g, tiny)
            if key == "g2_g2":
                ref = current
                np.testing.assert_array_equal(z, ctrl["score"])
                assert np.flatnonzero(call).tolist() == ctrl["call"]
            positions = current[0]
            item = dict(product=p, arm=key, front=front, back=back, **positions, **compare(ref, current, g))
            item["new_open"] = (
                (call[16 : len(rows)] & ~pred["g2_g2.call"][16 : len(rows)]).sum() if pred else 0
            )
            item["dropped"] = (
                (~call[16 : len(rows)] & pred["g2_g2.call"][16 : len(rows)]).sum() if pred else 0
            )
            records[key].append(item)
            pred[key + ".score"] = z
            pred[key + ".call"] = call
        np.savez_compressed(OUT / (p + ".npz"), **pred)
        save(p + ".json", dict(ids=[r["id"] for r in rows + h]))
    totals = []
    for key, data in records.items():
        assert len(data) == 6
        d = {k: data[0][k] for k in ("arm", "front", "back")}
        for col in data[0]:
            if col in (*d.keys(), "product", "cut"):
                continue
            v = np.asarray([r[col] for r in data])
            d[col] = v.mean() if col in (*MEAN, "delta", "roc05_all") else v.sum()
            if col == "delta":
                omit = (v.sum() - v) / 5
                d.update(loo_min=omit.min(), loo_max=omit.max(), positive=int((v > 1.0e-11).sum()))
        totals.append(d)
    table("macro.csv", totals)
    table("product.csv", sum(records.values(), []))
    save(
        "summary.json",
        dict(
            read=job,
            d4=old,
            n=506,
            variants=SETTINGS,
            threshold="Max of each policy's own 16 training scores. Exact ±1.5 bound. Last location at actual stop.",
            work="Rows verified at second stage from 3x3 local upper bounds with a 64,256,all schedule. No latency claim.",
        ),
    )


if __name__ == "__main__":
    main()
