"""Training-only audit of frozen per-cell predictions. No labels enter the deployment APIs."""
from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .data import read_member
from .routes_map_extract import panel
from .routes_map_score import fields, folds, auc
from .routes_null import _alarm, _bootstrap


def _mask(row):
    if row["role"] != "train" or row["visibility"] != "visible":
        raise ValueError("only visible training views have masks")
    uri = row["image"].rsplit("#", 1)[0].removesuffix(".jpg") + ".png#" + row["mask_sha256"]
    with Image.open(BytesIO(read_member(uri))) as im:
        assert im.mode in ("L", "1") and im.format == "PNG" and im.size == (1024, 1024)
        m = (np.asarray(im) > 0).reshape(16, 64, 16, 64).sum((1, 3))
    assert m.sum() == row["mask_pixels"]
    assert m.reshape(2, 8, 2, 8).sum((1, 3)).ravel().tolist() == row["quadrant_counts"]
    return m.ravel() / m.sum()


def _change(before, after, keep):
    return dict(added=int((~before & after & keep).sum()), lost=int((before & ~after & keep).sum()))


def _draws(category, mask):
    cats = np.unique(category)
    indices = np.random.default_rng(42).integers(0, len(cats), size=(10000, len(cats)))
    counts = np.array([np.sum((category == c) & mask) for c in cats])[indices].sum(1)
    def interval(delta):
        sums = np.array([delta[(category == c) & mask].sum() for c in cats])[indices].sum(1)
        return np.percentile(sums/counts, [2.5, 97.5]).tolist()
    return interval


def _budget(order, wide, k, mask, category, visible, tiny):
    keep = np.zeros_like(mask, dtype=bool)
    np.put_along_axis(keep, wide[:, :k], True, axis=1)
    baseline = (mask*keep).sum(1)
    intervals = _draws(category, tiny)
    def measure(ids):
        assert ids.shape == (len(mask), k)
        selected = np.take_along_axis(mask, ids, axis=1).sum(1)
        overlap = np.take_along_axis(keep, ids, axis=1).sum(1)
        return dict(replaced=float(k-overlap.mean()), mass=float(selected[visible].mean()),
                    tiny_mass=float(selected[tiny].mean()), tiny_ci=intervals(selected-baseline),
                    tiny_touch=int((tiny & (selected>0)).sum()),
                    tiny_half=int((tiny & (selected>=.5)).sum()),
                    tiny_change=_change(baseline>0, selected>0, tiny),
                    tiny_gain=int((tiny & (selected>baseline+1e-9)).sum()),
                    tiny_drop=int((tiny & (selected<baseline-1e-9)).sum()))
    fixed = 3*k//4
    locked = np.zeros_like(keep)
    np.put_along_axis(locked, wide[:, :fixed], True, axis=1)
    rest = order[~np.take_along_axis(locked, order, axis=1)].reshape(len(order), -1)
    hybrid = np.column_stack((wide[:, :fixed], rest[:, :k-fixed]))
    return dict(direct=measure(order[:, :k]), reserve=measure(hybrid))


def score(out, main="geometry"):
    rows = panel()
    records = [json.loads(line) for line in (out/"maps.jsonl").read_text().splitlines()]
    assert [r["group"] for r in records] == [r["group_id"] for r in rows]
    maps = {k:np.asarray([r["maps"][k] for r in records]) for k in records[0]["maps"]}
    assert all(x.shape == (len(rows), 256) and np.isfinite(x).all() for x in maps.values())
    state = np.asarray([r["visibility"] for r in rows])
    v, n, h = (state == k for k in ("visible", "normal", "invisible"))
    tiny = np.asarray([0 < r["mask_pixels"] <= 1048 for r in rows])
    small = np.asarray([0 < r["mask_pixels"]*400 < 1024**2 for r in rows])
    assert (v.sum(), n.sum(), h.sum(), tiny.sum(), small.sum()) == (384, 192, 192, 192, 295)
    category = np.asarray([r["category"] for r in rows])
    code = np.asarray([r["code"] for r in rows])
    fold = folds(rows)
    quad = ("upper-left", "upper-right", "lower-left", "lower-right")
    truth = np.asarray([quad.index(r["loc"]) if r["visibility"] == "visible" else -1 for r in rows])
    masks = np.stack([_mask(row) if yes else np.zeros(256) for row, yes in zip(rows, v, strict=True)])
    wide = np.argsort(-maps["wide"], axis=1, kind="stable")
    result, hits, values, alarms = {}, {}, {}, {}
    for name in ("wide", *(k for k in maps if k != "wide")):
        x = maps[name]
        pred, scores = fields(x)
        s = values[name] = scores["top"]
        ok = hits[name] = pred == truth
        alarms[name], cuts = _alarm(s, fold, n)
        alarm = alarms[name]
        stats = []
        for f in range(4):
            ids = fold == f
            negatives = s[ids & n]
            hard = np.sort(negatives)[-5:]
            stats.append(dict(tail=auc(s[ids & v], hard), tiny_tail=auc(s[ids & tiny], hard),
                        normal=auc(s[ids & v], negatives), invisible=auc(s[ids & v], s[ids & h]),
                        all_auc=auc(s[ids & v], s[ids & ~v]), correct=int((ok & ids).sum()),
                        tiny=int((ok & ids & tiny).sum()), false_normal=int((alarm & ids & n).sum()),
                        detected=int((alarm & ids & v).sum())))
        macro = {k:float(np.mean([item[k] for item in stats])) for k in ("tail","tiny_tail","normal","invisible","all_auc")}
        order = np.argsort(-x, axis=1, kind="stable")
        unchanged = dict(same_top1=int((order[:, 0] == wide[:, 0]).sum()),
                         exact_peak=int((s == values["wide"]).sum()))
        budget = {k:_budget(order, wide, k, masks, category, v, tiny) for k in (16, 64)}
        result[name] = dict(**macro, **unchanged, cuts=cuts, folds=stats,
          loc=int(ok.sum()), tiny_loc=int((ok & tiny).sum()), small_loc=int((ok & small).sum()),
          detected=int((alarm & v).sum()), tiny_detected=int((alarm & tiny).sum()),
          tiny_both=int((alarm & ok & tiny).sum()), false_normal=int((alarm & n).sum()),
          false_invisible=int((alarm & h).sum()), budget=budget,
          loc_change=_change(hits["wide"], ok, v), tiny_change=_change(hits["wide"], ok, tiny),
          det_change=_change(alarms["wide"], alarm, v), tiny_alarm_change=_change(alarms["wide"], alarm, tiny),
          normal_change=_change(alarms["wide"], alarm, n), invisible_change=_change(alarms["wide"], alarm, h),
          by_code={k:dict(n=int((code == k).sum()), loc=int((ok & (code == k)).sum()),
                          det=int((alarm & (code == k)).sum())) for k in np.unique(code[v])})
        print(name, *(round(macro[k],4) for k in ("tail","tiny_tail","all_auc","invisible")),
              *(result[name][k] for k in ("loc","tiny_loc","detected","tiny_detected","false_normal","false_invisible")),
              *(round(budget[k]["direct"]["tiny_mass"], 4) for k in (16,64)), flush=True)
    # Reuse the negative-control study's re-ranking bootstrap, with the current main arm.
    keys = {("null_ref" if k == main else k):k for k in maps}
    vs = _bootstrap(fold, category, v, n, tiny, {k:values[a] for k,a in keys.items()},
                    {k:hits[a] for k,a in keys.items()})
    with (out/"summary.json").open("x") as stream:
        json.dump(dict(methods=result, reference=main, intervals=vs), stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    import sys
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(os.sched_getaffinity(0)) <= 6
    score(Path(sys.argv[1]), sys.argv[2])
