"""R18. Direction drift vs continuous amplitude change. No new model calls."""

import json
import numpy as np

from common import OUT, PRODUCTS, EXPAND, parent_file, save
from scorecard import table


def stats(norm, angle, cut, channel):
    ref = norm[:, 0]
    changed = norm[:, channel]
    ratio = np.maximum(changed / ref, ref / changed)
    drift = angle[:, channel]
    q = np.arange(len(ref))
    peak = drift.argmax(axis=1)
    top = q, peak
    severe = drift >= 0.1
    thresholds = {}
    for t in (2, 5, 10, 20):
        a = ref > cut * (t / 10)
        b = changed > cut * (t / 10)
        out = {}
        for state, mask in (("low", ~a & ~b), ("down", a & ~b), ("up", ~a & b), ("high", a & b)):
            out[state] = dict(
                patches=int(mask.sum()),
                severe=int((mask & severe).sum()),
                worst=int(mask[top].sum()),
                severe_worst=int((mask & severe)[top].sum()),
                max=float(drift[mask].max(initial=0)),
            )
        thresholds[str(t)] = out
    at = ratio[top]
    summary = dict(
        n=len(ref),
        peak=float(drift.max()),
        severe_images=int(severe.any(1).sum()),
        severe=int(severe.sum()),
        severe_ratio_ge2=int((severe & (ratio >= 2)).sum()),
        severe_max_ratio=int(((ratio.argmax(1) == peak) & severe.any(1)).sum()),
        ratio_ge2=int((ratio >= 2).sum()),
        ratio_at_peak=np.quantile(at, [0.5, 0.95, 1]).tolist(),
        ratio_at_severe=np.quantile(ratio[severe], [0, 0.5, 0.95, 1]).tolist() if severe.any() else [],
        thresholds=thresholds,
    )
    if channel == 3:
        flips = (ref > cut) != (changed > cut)
        cases = flips.any(1)
        for i, name in ((3, "both"), (4, "repair"), (5, "placebo")):
            d = angle[:, i]
            summary[name] = dict(
                severe=int((d >= 0.1).sum()),
                severe_at_flip=int(((d >= 0.1) & flips).sum()),
                mean_at_flip=float(d[flips].mean()) if flips.any() else 0,
                severe_images=int((d >= 0.1).any(1).sum()),
                cases=int(cases.sum()),
                mean_max_in_cases=float(d[cases].max(axis=1).mean()) if cases.any() else 0,
            )
    return summary


def main():
    base = json.loads((OUT / "config.json").read_text())["parent_run_ids"][0]
    index = json.loads(parent_file(base, "summary.json").read_text())["index"]
    data = []
    output = []
    for p in PRODUCTS + EXPAND:
        job = index[p]
        spec = json.loads(parent_file(job, "spec.json").read_text())
        first = len(spec["layouts"])
        ids = spec["ids"]
        with np.load(parent_file(job, "observations.npz")) as blob:
            norm = blob["norm"][first:].reshape(-1, 4, 576)
            angle = blob["cos"][first:].reshape(-1, 6, 576)
            grid = blob["grid"][first:]
            cut = blob["cut"][first:, None]
        assert len(norm) == len(ids) and norm.min() > 0
        data.append((norm, angle, cut))
        for ch, name in enumerate(("absolute", "position", "order", "both")):
            for i, j in zip(*np.where(angle[:, ch] >= 0.1)):
                output.append(
                    dict(
                        id=ids[i],
                        product=p,
                        arm=name,
                        cell=int(grid[i, j // 4]),
                        child=int(j % 4),
                        ref=float(norm[i, 0, j]),
                        alternate=float(norm[i, ch, j]),
                        cut=float(cut[i, 0]),
                        cosine_error=float(angle[i, ch, j]),
                        restored=float(angle[i, 4, j]) if ch == 3 else None,
                        placebo=float(angle[i, 5, j]) if ch == 3 else None,
                    )
                )
    table("severe.csv", output)
    all_data = [np.concatenate(v) for v in zip(*data, strict=True)]
    summary = {
        name: stats(*all_data, ch) for ch, name in enumerate(("absolute", "position", "order", "both"))
    }
    save("summary.json", summary)


if __name__ == "__main__":
    main()
