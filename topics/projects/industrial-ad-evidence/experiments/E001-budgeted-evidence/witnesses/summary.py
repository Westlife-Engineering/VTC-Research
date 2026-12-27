"""All subsets with independent product-level choices and no cross-product coupling."""

import csv
import numpy as np
from math import comb
from common import parent_file, save
from contrast.score import P
from scorecard import parents, read, table, metric, dump_metrics
from witnesses.subsets import SIDES, SPECIAL, ORDER, FULL, LEAVE

RATE = ("m14", "roc05", "roc05_all", "auc_all")
COUNT = ("tp", "fp", "micro", "win", "tie", "normal", "ntiny", "positive", "visible_pairs")


def main():
    jobs = {read(j)["side"]: j for j in parents()[:4]}
    assert sorted(jobs) == list(SIDES)
    overall = []
    by = []
    gone = []
    for side, j in sorted(jobs.items()):
        src = list(csv.DictReader(parent_file(j, "by.csv").open()))
        rows = {p: [r for r in src if r["product"] == p] for p in P}
        keys = list(map(str, ORDER)) + list(SPECIAL)
        assert all([r["subset"] for r in a] == keys for a in rows.values())
        data = {key: np.array([[float(r[key]) for r in a] for a in rows.values()]) for key in RATE + COUNT}
        for k in (*range(1, 9), *SPECIAL):
            ix = np.array(
                [keys.index(k)] if isinstance(k, str) else [j - 1 for j in ORDER if j.bit_count() == k]
            )
            assert len(ix) == (1 if isinstance(k, str) else comb(8, k))
            head = dict(side=side, rule=src[0]["rule"], bank=k, choices=len(ix))
            out = head.copy()
            each = [dict(**head, product=p) for p in P]
            for key, v in data.items():
                a = v[:, ix]
                d = 6 if key in RATE else 1
                mean = a.mean(1)
                low = a.min(1)
                high = a.max(1)
                sd = a.std(1)
                out[key] = mean.sum() / d
                for i, r in enumerate(each):
                    r[key] = mean[i]
                if key == "m14":
                    out.update(
                        low=low.mean(),
                        high=high.mean(),
                        sd=np.linalg.norm(sd) / d,
                        avg_lo_product=mean.min(),
                        avg_hi_product=mean.max(),
                        better=(mean > v[:, 254] + 1e-12).sum(),
                        worse=(mean < v[:, 254] - 1e-12).sum(),
                    )
                    for i, r in enumerate(each):
                        r.update(
                            low=low[i],
                            high=high[i],
                            sd=sd[i],
                            vs_full=mean[i] - v[i, 254],
                            above_full=(a[i] > v[i, 254] + 1e-12).mean(),
                            below_full=(a[i] < v[i, 254] - 1e-12).mean(),
                        )
                elif key in ("micro", "fp", "tp", "win"):
                    out[key + "_sd"] = np.linalg.norm(sd)
                    out[key + "_lo"] = low.sum()
                    out[key + "_hi"] = high.sum()
            by.extend(each)
            overall.append(out)
            print(side, k, round(out["m14"], 5), round(out["sd"], 5), flush=True)
        for i, p in enumerate(P):
            for ref, mask in enumerate(LEAVE):
                rec = dict(product=p, side=side, ref=ref, mask=mask)
                for key, v in data.items():
                    rec[key] = v[i, mask - 1]
                    if key not in ("ntiny", "normal", "positive", "visible_pairs"):
                        rec["add_" + key] = v[i, FULL - 1] - rec[key]
                gone.append(rec)
    table("subsets.csv", overall)
    table("products.csv", by)
    table("last.csv", gone)
    dump_metrics(
        [
            metric(
                "DINO28d",
                "six-dev",
                str(r["side"]) + "." + str(r["bank"]),
                "m14",
                r["m14"],
                "ratio",
                "subsets.csv",
            )
            for r in overall
        ]
    )
    save(
        "summary.json",
        dict(
            jobs=jobs,
            products=P,
            verified=True,
            note="Uniform random same-size subset independently by product. Extrema are retrospective envelopes.",
        ),
    )


if __name__ == "__main__":
    main()
