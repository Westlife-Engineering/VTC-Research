"""Summarize the full, original and seven replacement banks without pairing arbitrary product ids."""

import csv
import numpy as np
from common import parent_file, save
from scorecard import parents, read, table
from contrast.score import P


def main():
    job = parents()[0]
    a = list(csv.DictReader(parent_file(job, "macro.csv").open()))
    products = list(csv.DictReader(parent_file(job, "by.csv").open()))
    controls = dict(
        free="free",
        same="free",
        wrong1="free",
        **{
            "same.fixed": "free",
            "wrong1.fixed": "free",
            "anti.fixed": "free",
            "anti": "free",
            "anti_wrong": "free",
            "anti_wrong.fixed": "free",
            "anti_shift": "free",
            "anti_shift.fixed": "free",
            "anti_density": "free",
            "anti_density.fixed": "free",
            "same_z": "free_z",
            "same_z.fixed": "free_z",
            "anti_z": "free_z",
            "anti_z.fixed": "free_z",
        }
    )
    summary = []
    per = []
    for low in ("280", "392"):
        for key, reference in controls.items():
            for group in ("original", "extended", "replacement"):

                def aligned(rows):
                    ok = lambda r: (
                        r["start"] != "0"
                        if group == "replacement"
                        else (
                            r["stop"] == "64"
                            if group == "extended"
                            else r["start"] == "0" and r["stop"] == "8"
                        )
                    )
                    return {(r["key"], int(r["start"])): r for r in rows if r["low"] == low and ok(r)}

                idx = range(8, 64, 8) if group == "replacement" else [0]
                head = dict(low=low, method=key, baseline=reference, group=group)
                subset = aligned(a)
                rec = head.copy()
                for k in ("m14", "m14_hit", "omit", "hit", "micro", "fp", "win", "joint", "roc05"):
                    values = lambda name: np.array([float(subset[name, i][k]) for i in idx])
                    score = values(key)
                    diff = score - values(reference)
                    rec[k] = score.mean()
                    rec[k + "_delta"] = diff.mean()
                    if k in ("m14", "m14_hit"):
                        rec[k + "_min"] = diff.min()
                        rec[k + "_max"] = diff.max()
                        rec[k + "_positive"] = (diff > 1e-12).sum()
                        rec[k + "_negative"] = (diff < -1e-12).sum()
                        rec[k + "_vs_high"] = (score - values("high")).mean()
                        rec[k + "_vs_late"] = (score - values("late_z" if "_z" in key else "late")).mean()
                summary.append(rec)
                for p in P:
                    r = aligned(q for q in products if q["product"] == p)
                    d = np.array([float(r[key, i]["m14"]) - float(r[reference, i]["m14"]) for i in idx])
                    per.append(
                        dict(
                            **head,
                            product=p,
                            mean=d.mean(),
                            lo=d.min(),
                            hi=d.max(),
                            up=(d > 1.0e-12).sum(),
                            down=(d < -1.0e-12).sum()
                        )
                    )
                diff = np.array([r["mean"] for r in per[-6:]])
                assert abs(rec["m14_delta"] - diff.mean()) < 1e-12
                rec.update(
                    product_up=(diff > 1.0e-12).sum(),
                    product_down=(diff < -1.0e-12).sum(),
                    loo_low=(diff.sum() - diff.max()) / 5,
                    loo_high=(diff.sum() - diff.min()) / 5,
                )
    table("contrasts.csv", summary)
    table("products.csv", per)
    save("summary.json", dict(source=job, verified=True, rows=len(summary)))


if __name__ == "__main__":
    main()
