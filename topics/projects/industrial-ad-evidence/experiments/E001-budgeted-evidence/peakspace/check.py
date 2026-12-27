"""DINO9. Separate the selected second peak from normalization and cutoff shifts."""

from collections import defaultdict
import numpy as np
import csv
from common import expired, parent_file, save
from contrast.score import P
from peakspace.pair import load
from scale.score import alerts
from scorecard import parents, read, table
from smalltower.pairs import online, formula

ARMS = [("g2", b) for b in ("g2", "one", "far32", "far64", "physical10", "g4", "eight")] + [
    ("one", b) for b in ("g2", "one", "far32", "physical10")
]
RATE = ("m14", "rank_gain", "rank_loss")


def score(a, b, fit, norm=None, cut=None):
    def z(q, base):
        v = base["score"][fit]
        return (q["score"] - v.mean()) / max(1.0e-8, v.std())

    a0, b0 = (a, b) if norm is None else norm
    x, y = z(a, a0), z(b, b0)
    s = formula(x, y, "r15")
    t = max(s[fit]) if cut is None else cut
    alert, call = online(x, y, t, "r15")
    assert np.array_equal(alert, s > t)
    return dict(x=x, y=y, s=s, t=t, alert=alert, call=call)


def describe(d, first, second, rows, tiny, g, ctrl):
    pos, neg = g["pos"], g["neg"]
    n = len(rows)
    a, c = d["alert"], d["call"]
    head = d["x"] > d["t"]
    initial = d["x"] > d["x"][:16].max()
    additional = a & ~head
    revoked = head & ~a
    assert np.all(~(a ^ head) | c)
    base = ctrl["alert"]
    at = np.where(c[tiny], second["hit"], first["hit"])
    beats = d["s"][tiny, None] > d["s"][neg]
    ref = ctrl["s"][tiny, None] > ctrl["s"][neg]
    w = alerts(beats, 14)
    w0 = alerts(ref, 14)
    common = alerts(beats & ref, 14)
    sel = np.arange(16, n)
    return dict(
        m14=w.mean(),
        rank_gain=(w - common).mean(),
        rank_loss=(w0 - common).mean(),
        micro=a[tiny].sum(),
        fp=a[neg].sum(),
        tp=a[pos].sum(),
        calls=c[sel].sum(),
        same_calls=(c[sel] & ctrl["call"][sel]).sum(),
        more_calls=(c[sel] & ~ctrl["call"][sel]).sum(),
        fewer_calls=(~c[sel] & ctrl["call"][sel]).sum(),
        tiny_calls=c[tiny].sum(),
        normal_calls=c[neg].sum(),
        first_micro=initial[tiny].sum(),
        first_fp=initial[neg].sum(),
        head_micro=head[tiny].sum(),
        head_fp=head[neg].sum(),
        rescue=additional[tiny].sum(),
        rescue_hit=(additional[tiny] & at).sum(),
        revoke=revoked[tiny].sum(),
        new_fp=additional[neg].sum(),
        remove_fp=revoked[neg].sum(),
        last_hit=at.sum(),
        last_both=(at & a[tiny]).sum(),
        opened_hit=(at & c[tiny]).sum(),
        opened_both=(at & c[tiny] & a[tiny]).sum(),
        head_both=(head[tiny] & first["hit"]).sum(),
        saved=(a & ~base)[tiny].sum(),
        lost=(base & ~a)[tiny].sum(),
        normal_add=(a & ~base)[neg].sum(),
        normal_drop=(base & ~a)[neg].sum(),
    )


def aggregate(data):
    assert len(data) == 6
    return {k: (np.mean if k in RATE else np.sum)([r[k] for r in data]) for k in data[0]}


def main():
    pair, job = parents()[:2]
    assert read(pair)["read"] == job
    expected = {r["arm"]: r for r in csv.DictReader(parent_file(pair, "macro.csv").open())}
    parts = defaultdict(list)
    log = []
    delta = defaultdict(dict)
    samples = []
    for p in P:
        expired()
        rows, h, g, tiny, bank = load(job, p)
        full = np.arange(16)
        ctrl = (bank[280, "g2"], bank[784, "g2"])
        ref = score(*ctrl, full)
        with np.load(parent_file(pair, p + ".npz"), allow_pickle=False) as history:
            for front, back in ARMS:
                arm = front + "_" + back
                a, b = bank[280, front], bank[784, back]
                test = score(a, b, full)
                np.testing.assert_array_equal(history[arm + ".score"], test["s"])
                np.testing.assert_array_equal(history[arm + ".call"], test["call"])
                forced = score(a, b, full, cut=ref["t"])
                raw = score(a, b, full, norm=ctrl, cut=ref["t"])
                if front == "g2":
                    assert np.array_equal(forced["call"], ref["call"]) and np.array_equal(
                        raw["call"], ref["call"]
                    )
                for mode, item in (("raw", raw), ("fixed", forced), ("own", test)):
                    detail = describe(item, a, b, rows, tiny, g, ref)
                    parts[arm, mode].append(detail)
                    log.append(dict(product=p, arm=arm, mode=mode, cut=item["t"], **detail))
                if front == "g2" and back in ("far32", "physical10", "one"):
                    for i, r in enumerate(rows[16:], 16):
                        samples.append(
                            dict(
                                arm=arm,
                                product=p,
                                id=r["id"],
                                tiny=r["tiny"],
                                label=r["label"],
                                original=int(ref["alert"][i]),
                                raw=int(raw["alert"][i]),
                                fixed=int(forced["alert"][i]),
                                final=int(test["alert"][i]),
                                base_call=int(ref["call"][i]),
                                own_call=int(test["call"][i]),
                                head=int(test["x"][i] > test["t"]),
                            )
                        )

                def outcome(u, pa, pb):
                    m = alerts(u["s"][tiny, None] > u["s"][g["neg"]], 14).mean()
                    hit = np.where(u["call"][tiny], pb["hit"], pa["hit"])
                    return np.array(
                        [
                            m,
                            u["alert"][tiny].sum(),
                            u["alert"][g["neg"]].sum(),
                            (hit & u["alert"][tiny]).sum(),
                            u["call"][16 : len(rows)].sum(),
                        ]
                    )

                differences = []
                for i in range(-1, 16):
                    train = full if i < 0 else np.delete(full, i)
                    x = outcome(score(a, b, train), a, b) - outcome(score(*ctrl, train), *ctrl)
                    differences.append(x)
                delta[arm][p] = np.stack(differences)
    total = []
    for (arm, mode), data in parts.items():
        summary = aggregate(data)
        if mode == "own":
            for k1, k2 in (
                ("m14", "m14"),
                ("calls", "calls"),
                ("micro", "micro"),
                ("fp", "fp"),
                ("last_hit", "hit"),
                ("last_both", "alert_hit"),
            ):
                assert abs(summary[k1] - float(expected[arm][k2])) < 1.0e-10
        total.append(dict(arm=arm, mode=mode, **summary))
    sensitivity = []
    for arm, prod in delta.items():
        pieces = np.stack([prod[p] for p in P])
        pieces[:, :, 0] /= 6
        baseline = pieces[:, 0].sum(0)
        deleted = baseline[None, None, :] + pieces[:, 1:] - pieces[:, :1]
        for j, key in enumerate(("m14", "micro", "fp", "localized", "calls")):
            v = deleted[:, :, j]
            sensitivity.append(
                dict(
                    arm=arm,
                    metric=key,
                    delta=baseline[j],
                    omit_min=v.min(),
                    omit_max=v.max(),
                    positive=int((v > 1.0e-11).sum()),
                    negative=int((v < -1.0e-11).sum()),
                    n=v.size,
                )
            )
    table("macro.csv", total)
    table("product.csv", log)
    table("sensitivity.csv", sensitivity)
    table("examples.csv", samples)
    save(
        "summary.json",
        dict(
            pair=pair,
            job=job,
            arms=ARMS,
            n=506,
            mode="raw changes raw readout only. fixed refits standardization at baseline cut. own refits cut too.",
            late="Rescues and revocations compare with first-stage decision at same final cutoff.",
            sensitivity="Drop one same fit workpiece per experiment across both methods. Refit standardization, cutoff, and routing.",
        ),
    )


if __name__ == "__main__":
    main()
