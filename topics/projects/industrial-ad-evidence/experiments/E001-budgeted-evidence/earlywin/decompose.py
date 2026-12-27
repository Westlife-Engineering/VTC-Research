"""K20. Attribute changes to seeing new defect cells versus context/threshold."""

import csv
import numpy as np
from common import metrics, parent_file, save, sha
from earlywin.core import PRODUCTS6, population
from earlywin.score import collect, readpos, top2
from earlywin.swap import ARMS
from earlywin.swap_score import SWAPS
from evidence.verify import mask_cells
from scorecard import parents, read, roc_weights, table
from vision.analyze import reduce


def main():
    k18, k19 = parents()[:2]
    cfg = read(k18)
    check = {r["id"]: r["sha"] for r in csv.DictReader(parent_file(k18, "checks.csv").open())}
    probes = []
    detail = []
    for p in PRODUCTS6:
        _, rows = population(p)
        scores = read(k19, p + "-predictions.json")["scores"]
        x = np.load(parent_file(k18, p + ".npy"))
        assert all(sha(z.tobytes()) == check[r["id"]] for z, r in zip(x, rows, strict=True))
        job = cfg["index"][p]
        collect(job)
        with np.load(parent_file(job, "observations.npz")) as f:
            raw = f["mean"]
        own = x[:, ARMS.index("own")]
        normal_max = np.max(scores["own"][:16])
        dev = np.arange(len(rows)) >= 16
        label = np.array([r["label"] for r in rows], bool)
        neg = dev & ~label
        tiny = np.array([r["tiny"] for r in rows], bool)
        large = label & ~tiny
        signals = {
            "own": np.asarray(scores["own"]),
            "center": np.asarray(scores["center"]),
            "first_max": raw.max(1),
            "first_top2": reduce(raw, 2),
            "first_avg": raw.astype(float).mean(1),
        }
        for tag, z in signals.items():
            r, _ = metrics(z[dev], label[dev], tiny[dev], z[:16])
            roc = roc_weights(z, neg)
            r.update(
                product=p,
                arm=tag,
                other=r["tp"] - r["micro"],
                roc_tiny=roc[tiny].mean(),
                roc_other=roc[large].mean() if large.any() else None,
            )
            probes.append(r)
        mask = np.zeros_like(own, dtype=np.int64)
        mask[label] = mask_cells([r for r in rows if r["label"]], 14)
        cov = (mask > 0) & (own > -1e3)
        hit = readpos(mask, top2(own)).any(1)
        alarm = signals["own"] > normal_max
        for shift in SWAPS:
            q = x[:, ARMS.index(shift)]
            y = np.asarray(scores[shift])
            assert np.array_equal(y, reduce(q, 2))
            covered = (mask > 0) & (q > -1e3)
            found = readpos(mask, top2(q)).any(1)
            guessed = y > max(y[:16])
            same = y > normal_max
            for i in np.flatnonzero(dev):
                changes = cov[i].astype(int) - covered[i].astype(int)
                gains = (changes > 0).any()
                loses = (changes < 0).any()
                if not label[i]:
                    status = "normal"
                elif gains and loses:
                    status = "different_parts"
                elif gains:
                    status = "own_more"
                elif loses:
                    status = "swap_more"
                elif cov[i].any():
                    status = "same_visible"
                else:
                    status = "both_missed"
                detail.append(
                    dict(
                        product=p,
                        id=rows[i]["id"],
                        group="tiny" if tiny[i] else ("other" if large[i] else "normal"),
                        swap=shift,
                        status=status,
                        own=int(alarm[i]),
                        other=int(guessed[i]),
                        gain=int(alarm[i] and not guessed[i]),
                        loss=int(guessed[i] and not alarm[i]),
                        fixed_gain=int(alarm[i] and not same[i]),
                        fixed_loss=int(same[i] and not alarm[i]),
                        own_hit=int(hit[i]),
                        other_hit=int(found[i]),
                        own_hit_alert=int(hit[i] & alarm[i]),
                        other_hit_alert=int(found[i] & guessed[i]),
                        own_covered=int(cov[i].any()),
                        other_covered=int(covered[i].any()),
                        same_choice=int(np.array_equal(own[i] > -1e3, q[i] > -1e3)),
                    )
                )
    table("detail.csv", detail)
    table("probes.csv", probes)
    report = []
    for group in ("tiny", "other", "normal"):
        subs = [r for r in detail if r["group"] == group]
        for status in ["all", *sorted(set(r["status"] for r in subs))]:
            records = [r for r in subs if status == "all" or r["status"] == status]
            row = dict(group=group, status=status, n=len(records) / 3)
            for name in (
                "own",
                "other",
                "gain",
                "loss",
                "fixed_gain",
                "fixed_loss",
                "own_hit",
                "other_hit",
                "own_hit_alert",
                "other_hit_alert",
                "own_covered",
                "other_covered",
                "same_choice",
            ):
                row[name] = sum(r[name] for r in records) / 3
            row["delta"] = row["gain"] - row["loss"]
            row["fixed_delta"] = row["fixed_gain"] - row["fixed_loss"]
            report.append(row)
    table("summary.csv", report)
    merged = []
    for s in signals:
        records = [r for r in probes if r["arm"] == s]
        rec = dict(arm=s)
        for name in ("auc", "roc_tiny", "roc_other"):
            values = [r[name] for r in records if r[name] is not None]
            rec[name] = np.mean(values)
            rec[name + "_n"] = len(values)
        for name in ("micro", "other", "fp"):
            rec[name] = sum(r[name] for r in records)
        merged.append(rec)
    table("signals.csv", merged)
    save("summary.json", dict(summary=report, signals=merged))


if __name__ == "__main__":
    main()
