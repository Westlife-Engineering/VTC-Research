"""Fixed predictions scored against dev tiny labels with common controls and pairing."""

import numpy as np
from common import expired, parent_file, save
from contrast.score import P
from evidence.policy import standard
from evidence.verify import groups, mask_cells
from scorecard import parents, read, table, metric, dump_metrics
from smalltower.pairs import summarize
from witnesses.path import split
from witnesses.trace import FOCUS
from witnesses.transitions import probability, change

COUNT = (
    "tp",
    "micro",
    "fp",
    "win",
    "tie",
    "hit",
    "joint",
    "gained",
    "lost",
    "fp_up",
    "fp_down",
    "micro_gain",
    "micro_loss",
    "n_up",
    "n_down",
)
RATE = (
    "m14",
    "roc05",
    "auc_all",
    "roc05_all",
    "m14_hit",
    "mean_hit",
    "omit",
    "up",
    "down",
    "diff",
    "omit_diff",
    "eval_peak",
    "fit_peak",
    "tiny_delta",
    "normal_delta",
    "decrease",
    "raised",
)


def score(p, job):
    cfg = read(job, p + ".json")
    rows, h, g, refs = groups(p)
    assert cfg["ids"] == [r["id"] for r in rows + h]
    tiny = g["pos"][g["tiny"][g["pos"]]]
    neg = g["neg"]
    omit = neg[neg != FOCUS[p][0]] if p in FOCUS else neg
    small = cfg["low"]
    counts = {s: mask_cells([rows[i] for i in tiny], s // 14) for s in (small, 784)}
    stats = []
    paired = []
    with np.load(parent_file(job, p + ".npz")) as f:
        data = {k: f[k] for k in f}
    for start, stop in cfg["groups"]:
        prefix = f"{start}_{stop}."
        info = dict(low=small, start=start, stop=stop, product=p)

        def records(k):
            raw = data[prefix + k + ".raw"]
            z = standard(raw)
            loc = data[prefix + k + ".ix"]
            row, a, b, m = summarize(z, g, rows)
            check = raw > max(raw[:16])
            assert np.array_equal(check, a)
            side = small if k == "low" else 784
            hit = np.take_along_axis(counts[side], loc[tiny], axis=1).sum(1) > 0
            row.update(
                hit=hit.sum(),
                joint=(hit & a[tiny]).sum(),
                mean_hit=hit.mean(),
                m14_hit=(m * hit).mean(),
                omit=probability((raw[tiny, None] > raw[omit]).sum(1), len(omit)).mean(),
                raw_cut=max(raw[:16]),
            )
            return row, raw, loc, a, b, m, hit

        old = records("free")
        for name in cfg["arms"]:
            if not name.startswith(prefix):
                continue
            key = name[len(prefix) :]
            row, raw, loc, alarm, b, m, hit = records(key)
            ref, x, ix, a, b0, m0, h0 = old
            gain, loss, _ = change(b0, b)
            d = raw - x
            move = np.any(loc != ix, axis=1) if key != "low" else np.zeros(len(raw), bool)
            row.update(
                gained=(hit & ~h0).sum(),
                lost=(~hit & h0).sum(),
                micro_gain=(alarm[tiny] & ~a[tiny]).sum(),
                micro_loss=(~alarm[tiny] & a[tiny]).sum(),
                fp_up=(alarm[neg] & ~a[neg]).sum(),
                fp_down=(~alarm[neg] & a[neg]).sum(),
                n_up=int(row["m14"] > ref["m14"] + 1e-12),
                n_down=int(row["m14"] < ref["m14"] - 1e-12),
                up=gain.mean(),
                down=loss.mean(),
                diff=row["m14"] - ref["m14"],
                omit_diff=row["omit"] - ref["omit"],
                eval_peak=move[16 : len(rows)].mean(),
                fit_peak=move[:16].mean(),
                tiny_delta=d[tiny].mean(),
                normal_delta=d[neg].mean(),
                decrease=(d[16 : len(rows)] < 0).mean(),
                raised=(d[16 : len(rows)] > 0).mean(),
            )
            assert abs(row["up"] - row["down"] - row["diff"]) < 1e-12
            stats.append(dict(**info, key=key, **row))
            if key == "same" and prefix + "mean_gap" in data:
                head = data[prefix + "free_gap"].mean(1)
                r = split(np.stack([x, raw]), tiny, neg, 0, 1)
                for label, idx in (
                    ("tiny", tiny),
                    ("normal", neg),
                    ("fit", np.arange(16)),
                    ("visible", g["ix"]),
                    ("hidden", np.arange(len(rows), len(rows) + len(h))),
                ):
                    paired.append(
                        dict(
                            **info,
                            group=label,
                            n=len(idx),
                            mean_change=d[idx].mean(),
                            fixed=head[idx].mean(),
                            repick=(d[idx] - head[idx]).mean(),
                            moved=move[idx].mean(),
                            decreased=(d[idx] < 0).sum(),
                            gap=data[prefix + "mean_gap"][idx].mean(),
                            same_min=data[prefix + "coincident"][idx].mean(),
                            **r,
                        )
                    )
    return stats, paired


def main():
    jobs = parents()[:2]
    assert len(jobs) == 2 and {read(j)["low"] for j in jobs} == {280, 392}
    by = []
    mechanism = []
    for job in jobs:
        for p in P:
            expired()
            a, b = score(p, job)
            by.extend(a)
            mechanism.extend(b)
    macro = []
    for low, start, stop, key in dict.fromkeys((r["low"], r["start"], r["stop"], r["key"]) for r in by):
        a = [r for r in by if (r["low"], r["start"], r["stop"], r["key"]) == (low, start, stop, key)]
        assert len(a) == 6
        v = {k: sum(r[k] for r in a) for k in COUNT}
        v.update({k: np.mean([r[k] for r in a]) for k in RATE})
        d = np.array([r["diff"] for r in a])
        macro.append(
            dict(
                low=low,
                start=start,
                stop=stop,
                key=key,
                **v,
                loo_low=(d.sum() - d.max()) / 5,
                loo_high=(d.sum() - d.min()) / 5,
            )
        )
    table("by.csv", by)
    table("macro.csv", macro)
    if mechanism:
        table("mechanism.csv", mechanism)
    dump_metrics(
        [
            metric(
                "DINO30",
                "six-dev",
                f"{r['low']}.{r['start']}.{r['stop']}.{r['key']}",
                "m14",
                r["m14"],
                "ratio",
                "macro.csv",
            )
            for r in macro
        ]
    )
    save("summary.json", dict(jobs=jobs, mode=read(jobs[0])["mode"], rows=len(macro), verified=True))


if __name__ == "__main__":
    main()
