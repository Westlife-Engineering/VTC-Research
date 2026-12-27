"""M07a. Attribute local versus global differences with a fixed 28px layout."""

from itertools import permutations
import csv
import numpy as np
from common import expired, save, parent_file
from contrast.score import P
from evidence.verify import groups, mask_cells
from reach.score import load, MODELS
from reach.grid import LAYERS
from scale.score import alerts
from scorecard import parents, read, table
from smalltower.score import load as dino, TAPS
from vision.analyze import reduce


def difference(local, whole, mask, tiny, neg, scaled):
    old, new = local.astype(np.float64), whole.astype(np.float64)
    r = np.median(reduce(old[:16], 2)) / np.median(reduce(new[:16], 2))
    if scaled:
        new *= r
    state = []
    for code in range(8):
        flags = np.where(mask, code & 1, code & 2).astype(bool)
        pos = np.where(flags, new[tiny], old[tiny])
        ctrl = (new if code & 4 else old)[neg]
        p = alerts(reduce(pos, 2)[:, None] > reduce(ctrl, 2)[None], 14)
        loc = np.take_along_axis(mask, np.argsort(-pos, axis=1, kind="stable")[:, :2], 1).any(1)
        state.append([p.mean(), (p * loc).mean(), loc.mean()])
    return np.asarray(state), r


def partition(v):
    out = np.zeros((3, 3))
    for order in permutations(range(3)):
        old = 0
        for k in order:
            new = old | (1 << k)
            out[k] += (v[new] - v[old]) / 6
            old = new
    np.testing.assert_allclose(out.sum(0), v[-1] - v[0], atol=1.0e-12)
    return out


def peak_rows(base, dist, near, tiny, neg, mask, side):
    # Choose peaks from the old local map. Inspect corresponding query patches
    # at the same coordinates after expanding reference support.
    q = dist[:, 1]
    local = q.max(-1)
    full = dist[:, 2].max(-1)
    strongest = q.argmax(-1)
    patch = np.take_along_axis(dist[:, 2], strongest[..., None], -1)[..., 0]
    assert np.all(patch <= full) and np.all(full <= local)
    stride = side // 28
    offset = None
    if near is not None:
        ix = np.arange(q.shape[1])[None]
        winner = np.take_along_axis(near, strongest[..., None], -1)[..., 0].astype(int)
        offset = np.maximum(abs(winner % stride - ix % stride), abs(winner // stride - ix // stride))
        assert np.all((patch == local) | (offset > 1))
    records = []

    def select(name, group, keep):
        ids = np.argsort(-local[group], axis=1, kind="stable")[:, :2]

        def view(x):
            y = np.take_along_axis(x[group], ids, 1)
            return y[np.take_along_axis(keep, ids, 1)] if keep is not None else y.ravel()

        old = view(local)
        if not len(old):
            return
        delta = old - view(patch)
        reduced = old - view(full)
        out = dict(
            **base,
            region=name,
            count=len(old),
            gain=int((delta > 0).sum()),
            drop=float(delta.sum()),
            cell_drop=float(reduced.sum()),
            score=float(old.sum()),
        )
        if offset is not None:
            off = view(offset)
            out.update(displaced=int((off > 1).sum()), far4=int((off >= 4).sum()), distance=float(off.sum()))
        records.append(out)

    select("normal", neg, None)
    select("normal_high3", neg[np.argsort(-reduce(local[neg], 2), kind="stable")[:3]], None)
    select("tiny_mark", tiny, mask)
    select("tiny_other", tiny, ~mask)
    select("fit", np.arange(16), None)
    return records


def main():
    parent = parents()[0]
    cfg = read(parent)
    ref = {r["arm"]: r for r in csv.DictReader(parent_file(parent, "macro.csv").open())}
    samples, peaks = [], []
    for p in P:
        rows, h, g, rr = groups(p)
        tiny = g["pos"][g["tiny"][g["pos"]]]
        neg = g["neg"]
        for side in cfg["sides"]:
            expired()
            mask = mask_cells([rows[i] for i in tiny], side // 28) > 0

            def inputs():
                d = dino(read(cfg["dino"])["index"][p], "half", side)
                yield "DINO2", 12, d[:, TAPS.index(12)], None
                for model in MODELS:
                    data, nearest, _ = load(cfg["index"][model][str(side)], p)
                    for j, k in enumerate(LAYERS):
                        yield model, k, data[:, j], nearest[:, j]

            for model, k, data, near in inputs():
                base = dict(side=side, model=model, depth=k, product=p)
                peaks.extend(peak_rows(base, data, near, tiny, neg, mask, side))
                old, full = data[:, 1].max(-1), data[:, 2].max(-1)
                for scaled in (False, True):
                    metrics, ratio = difference(old, full, mask, tiny, neg, scaled)
                    effects = partition(metrics)
                    if not scaled:
                        baseline = metrics[[0, 7]]
                    else:
                        np.testing.assert_array_equal(metrics[[0, 7]], baseline)
                    for j, label in enumerate(("m14", "m14_hit", "hit_rate")):
                        a, b, c = effects[:, j]
                        samples.append(
                            dict(
                                **base,
                                scale="median" if scaled else "raw",
                                metric=label,
                                start=metrics[0, j],
                                end=metrics[-1, j],
                                delta=metrics[-1, j] - metrics[0, j],
                                marked=a,
                                background=b,
                                normal=c,
                                ratio=ratio,
                            )
                        )

    def groups_by(log, keys):
        grouped = {}
        for row in log:
            grouped.setdefault(tuple(row[key] for key in keys), []).append(row)
        for key, bag in grouped.items():
            yield dict(zip(keys, key)), bag

    total = []
    for key, bag in groups_by(samples, "side model depth scale metric".split()):
        assert len(bag) == 6
        data = {
            f: np.mean([r[f] for r in bag]) for f in "start end delta marked background normal ratio".split()
        }
        if key["metric"] != "hit_rate":
            for support, name in (("local", "start"), ("global", "end")):
                arm = f"{key['side']}.{key['model']}.b{key['depth']}.{support}.cell2"
                assert abs(data[name] - float(ref[arm][key["metric"]])) < 1.0e-11
        total.append(dict(**key, **data))
    result = []
    for key, bag in groups_by(peaks, "side model depth region".split()):

        def amount(name):
            return sum(r[name] for r in bag)

        n = amount("count")
        row = dict(
            **key,
            products=len(bag),
            n=n,
            strict=amount("gain") / n,
            decrease=amount("drop") / amount("score"),
            cell_decrease=amount("cell_drop") / amount("score"),
        )
        if "distance" in bag[0]:
            row.update(
                displaced=amount("displaced") / n, far4=amount("far4") / n, mean_offset=amount("distance") / n
            )
        result.append(row)
    for name, rows in (
        ("summary", total),
        ("products", samples),
        ("peaks", result),
        ("peak_products", peaks),
    ):
        table(name + ".csv", rows)
    save(
        "summary.json",
        dict(
            source=parent,
            arms=len(total),
            sides=cfg["sides"],
            entry="cell2",
            precision="same as M07. Crossed states in float64.",
            strict="Global strongest match is strictly better than best match within 3x3 at old local peak patch.",
            peak="Local two highest cells, strongest query patch within each. Relative decrease is ratio of pooled sums.",
            scale="Raw, or global distances times ratio of 16 trainfit medians of local and global scores.",
        ),
    )


if __name__ == "__main__":
    main()
