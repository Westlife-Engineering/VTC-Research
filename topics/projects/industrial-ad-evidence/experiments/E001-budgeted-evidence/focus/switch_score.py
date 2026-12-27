"""R14. Do b18 norm-label switches mediate the b20 drift and alarm changes?"""

import json

import numpy as np

from common import PRODUCTS, EXPAND, OUT, parent_file, save
from evidence.verify import groups, mask_cells
from scorecard import table, roc_weights
from synth.fuse import zscores
from vision.analyze import reduce


def details(p, job, prior):
    rows, h, g, refs = groups(p)
    seq = rows + h
    spec = json.loads(parent_file(job, "spec.json").read_text())
    assert spec["ids"] == [r["id"] for r in seq] and spec["refs"] == [r["id"] for r in refs]
    src = json.loads(parent_file(prior, p + "-predictions.json").read_text())
    assert src["ids"] == spec["ids"]
    names = spec["arms"]
    start = len(spec["layouts"])
    items = start + len(seq)
    with np.load(parent_file(job, "observations.npz")) as f:
        norm = f["norm"].reshape(items, 4, 576)
        cut = f["cut"]
        cosine = f["cos"].reshape(items, 6, 576)
        heat = f["heat"]
        grids = f["grid"]
    hot = norm > cut[:, None, None]
    flips = hot != hot[:, :1]
    ids = spec["layouts"] + spec["ids"]
    peaks = np.argsort(-heat, axis=-1, kind="stable")[:, :, :6]
    image = reduce(heat, 6)
    first = np.array(src["scores"]["stop"])
    gate = np.array(src["gate"], bool)
    fused = np.stack([np.where(gate, (first + zscores(s)) / 2, first) for s in image[start:].T], 1)
    assert np.array_equal(fused[:, 0], src["scores"]["clipped"])
    save(
        p + "-frozen.json",
        dict(
            ids=spec["ids"],
            names=names,
            scores=fused.tolist(),
            top=peaks[start:].tolist(),
            grid=grids[start:].tolist(),
        ),
    )
    # Read masks only after all predicted positions have been frozen.
    pos, neg = g["pos"], g["neg"]
    masks = mask_cells([rows[i] for i in pos], 24)
    tiny = pos[g["tiny"][pos]]
    mask = {j: v for j, v in zip(pos, masks, strict=True)}
    dev = np.arange(16, len(rows))
    flags = fused > fused[:16].max(axis=0)
    freeze = fused > fused[:16, 0].max()
    stats = []
    result = []
    for k, key in enumerate(names):
        alarms = flags[:, k]
        d = dict(
            product=p,
            arm=key,
            roc05=float(roc_weights(fused[:, k], neg)[tiny].mean()),
            micro=int(alarms[tiny].sum()),
            fp=int(alarms[neg].sum()),
            alarm_changed=int((alarms[dev] != flags[dev, 0]).sum()),
            at_base_cut=int((freeze[dev, k] != flags[dev, 0]).sum()),
            max_fused=float(abs(fused[dev, k] - fused[dev, 0]).max()),
        )
        stats.append(d)
        for i in range(items):
            j = i - start
            part = "ref" if j < 0 else seq[j]["role"]
            worst = int(cosine[i, k].argmax())
            worst_grid = int(grids[i, worst // 4])
            relevant = flips[i, min(k, 3)]
            switched = bool(relevant[worst])
            rank = np.sort(peaks[i, k])
            top_changed = bool(np.any(rank != np.sort(peaks[i, 0])))
            in_top = bool(worst // 4 in set(rank) | set(peaks[i, 0]))
            biggest = int(cosine[i, 3].argmax())
            peak_switched = bool(relevant.reshape(144, 4).any(1)[np.r_[peaks[i, 0], rank]].any())
            active = j >= 0 and bool(gate[j])
            record = dict(
                product=p,
                arm=key,
                part=part,
                id=ids[i],
                cut=float(cut[i]),
                active=active,
                worst=float(cosine[i, k, worst]),
                worst_grid=worst_grid,
                child=worst % 4,
                reference_norm=float(norm[i, 0, worst]),
                actual_norm=float(norm[i, min(k, 3), worst]),
                reference_high=int(hot[i, 0].sum()),
                changed=int(relevant.sum()),
                worst_flip=switched,
                peak_flip=peak_switched,
                worst_in_peaks=in_top,
                mean_error=float(cosine[i, k].mean()),
                at_joint_worst=float(cosine[i, k, biggest]),
                changed_peaks=top_changed,
                score=float(image[i, k]),
                score_delta=float(image[i, k] - image[i, 0]),
                tiny=j in tiny,
                visible=j in mask,
                original_hit=False,
                hit=False,
                mask_at_worst=False,
            )
            if j in mask:
                record.update(
                    original_hit=bool(mask[j][grids[i, peaks[i, 0]]].any()),
                    hit=bool(mask[j][grids[i, rank]].any()),
                    mask_at_worst=bool(mask[j][worst_grid]),
                )
            result.append(record)
    return stats, result


def main():
    prior, *jobs = json.loads((OUT / "config.json").read_text())["parent_run_ids"]
    index = {json.loads(parent_file(job, "spec.json").read_text())["product"]: job for job in jobs}
    assert len(index) == len(jobs) == 6
    stats, records = [], []
    for p in PRODUCTS + EXPAND:
        pieces, diagnostic = details(p, index[p], prior)
        stats.extend(pieces)
        records.extend(diagnostic)
    table("alerts.csv", stats)
    table("errors.csv", records)
    total, grouped = {}, {}
    for arm in ("absolute", "position", "order", "both", "repair", "placebo"):
        subset = [r for r in stats if r["arm"] == arm]
        agg = total[arm] = {
            k: sum(r[k] for r in subset) for k in ("micro", "fp", "alarm_changed", "at_base_cut")
        }
        agg["roc05"] = float(np.mean([r["roc05"] for r in subset]))
        agg["max_fused"] = max(r["max_fused"] for r in subset)
        print(arm, agg)
        for name in ("ref", "queries", "dev", "active_tiny"):
            selected = [
                r
                for r in records
                if r["arm"] == arm
                and (
                    r["part"] == name
                    or (name == "queries" and r["part"] != "ref")
                    or (name == "active_tiny" and r["part"] == "dev" and r["active"] and r["tiny"])
                )
            ]
            out = grouped.setdefault(name, {})[arm] = dict(
                n=len(selected),
                flips=sum(r["changed"] for r in selected),
                cases=sum(r["changed"] > 0 for r in selected),
                worst_flip=sum(r["worst_flip"] for r in selected),
                changed_peaks=sum(r["changed_peaks"] for r in selected),
                peak_flip=sum(r["peak_flip"] for r in selected),
                max_score_delta=max(abs(r["score_delta"]) for r in selected),
                hits=sum(r["hit"] for r in selected),
                hit_changes=sum(r["hit"] != r["original_hit"] for r in selected),
                worst=max(selected, key=lambda r: r["worst"]),
            )
            print(name, arm, *[v for k, v in out.items() if k != "worst"], out["worst"]["worst"])
    save("summary.json", dict(total=total, groups=grouped, index=index))


if __name__ == "__main__":
    main()
