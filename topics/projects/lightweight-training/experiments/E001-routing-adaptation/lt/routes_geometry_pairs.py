"""Re-estimate all train-only normal thresholds in a paired, blocked product bootstrap."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from .routes_map_extract import panel
from .routes_map_score import fields, folds
from .routes_null import _alarm
from .routes_geometry_score import _change


def _bootstrap(scores, loc, sel, counts, groups, block, normal, draws):
    cats = [np.unique(groups[block == f]) for f in range(4)]
    names = list(scores)
    tally = {name:{k:np.zeros(draws) for k in sel} for name in names}
    den = {k:np.zeros(draws) for k in sel}
    rng = np.random.default_rng(42)
    test_ids = []
    ref_ids = []
    for products in cats:
        all_ids = np.stack([np.where(groups == c)[0] for c in products])
        negative = np.stack([np.where((groups == c) & normal)[0] for c in products])
        sample = rng.integers(0, len(products), size=(draws, len(products)))
        test_ids.append(all_ids[sample].reshape(draws, -1))
        ref_ids.append(negative[sample].reshape(draws, -1))
    for f, ids in enumerate(test_ids):
        calibration = np.column_stack([r for j, r in enumerate(ref_ids) if j != f])
        assert calibration.shape == (draws, 144) and not (block[calibration] == f).any()
        p = math.ceil(.95*(calibration.shape[1]-1))
        for k, mask in sel.items():
            den[k] += mask[ids].sum(1)
        for name, s in scores.items():
            cutoff = np.partition(s[calibration], p, axis=1)[:, p]
            alarm = s[ids] > cutoff[:, None]
            correct = loc[name][ids]
            for key, mask in sel.items():
                if key in ("location", "tiny_loc", "tiny400_loc"):
                    event = correct
                elif key == "tiny_both":
                    event = alarm & correct
                else:
                    event = alarm
                tally[name][key] += (event & mask[ids]).sum(1)
    intervals = {}
    for name in ("innovation", "geometry"):
        intervals[name] = {}
        for ref in ("wide", "knn4"):
            result = {}
            for key in sel:
                delta = (tally[name][key]-tally[ref][key])/den[key]
                observed = (counts[name][key] - counts[ref][key])/sel[key].sum()
                result[key] = dict(delta=float(observed), ci=np.percentile(delta, [2.5, 97.5]).tolist())
            intervals[name][ref] = result
    return intervals


def run(out):
    items = [json.loads(s) for s in (out/"maps.jsonl").read_text().splitlines()]
    rows = panel()
    assert [r["group_id"] for r in rows] == [r["group"] for r in items]
    names = ("innovation", "geometry", "wide", "knn4")
    scores, loc, alarms, cuts, counts = {}, {}, {}, {}, {}
    groups = np.asarray([r["category"] for r in rows])
    block = folds(rows)
    state = np.asarray([r["visibility"] for r in rows])
    visible, normal, invisible = (state == k for k in ("visible", "normal", "invisible"))
    tiny = np.asarray([0 < r["mask_pixels"] <= 1048 for r in rows])
    tiny400 = np.asarray([0 < r["mask_pixels"]*400 < 1024**2 for r in rows])
    truth = ("upper-left", "upper-right", "lower-left", "lower-right")
    target = np.asarray([truth.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    selection = dict(location=visible, tiny_loc=tiny, tiny400_loc=tiny400, visible=visible,
                     tiny=tiny, tiny_both=tiny, normal=normal, invisible=invisible)
    outcomes = {}
    for name in names:
        pred, value = fields(np.asarray([r["maps"][name] for r in items]))
        scores[name] = value["top"]
        hit = loc[name] = pred == target
        alarms[name], cuts[name] = _alarm(scores[name], block, normal)
        alert = alarms[name]
        outcomes[name] = dict(location=hit, tiny_loc=hit, tiny400_loc=hit, visible=alert, tiny=alert,
                              tiny_both=alert & hit, normal=alert, invisible=alert)
        counts[name] = {k:int((outcomes[name][k] & mask).sum()) for k,mask in selection.items()}
    grouped = _bootstrap(scores, loc, selection, counts, groups, block, normal, 10000)
    for method, refs in grouped.items():
        for ref, values in refs.items():
            for key, pair in values.items():
                pair.update(_change(outcomes[ref][key], outcomes[method][key], selection[key]))
    with (out/"pairs.json").open("x") as stream:
        json.dump(dict(counts=counts, cuts=cuts, paired=grouped), stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(counts)
    print(cuts)
    print(grouped["innovation"])


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    run(Path(sys.argv[1]))
