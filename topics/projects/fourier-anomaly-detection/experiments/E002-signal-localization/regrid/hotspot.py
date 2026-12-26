"""Independent, piecewise-constant projection of accepted regrid predictions."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from .operators import PATCH, SPECS


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _projection(width, height, effective_width, effective_height, shape):
    """Native pixel centers -> effective grid cells, with the native population of each cell."""
    _require(min(width, height, effective_width, effective_height, *shape) > 0
             and width * height < 2**31, "invalid geometry")

    def axis(n, effective, cells):
        _require(effective <= PATCH * cells, "effective image exceeds grid")
        return ((2 * np.arange(n, dtype=np.int64) + 1) * effective) // (2 * PATCH * n)

    x = axis(width, effective_width, shape[1])
    y = axis(height, effective_height, shape[0])
    counts = np.outer(np.bincount(y, minlength=shape[0]), np.bincount(x, minlength=shape[1]))
    _require(counts.shape == shape and counts.sum() == width * height, "native pixel count mismatch")
    return x, y, counts


def _allocation(grid, counts):
    """Exact rational top-1% native pixel weights. Zero-population cells receive no mass."""
    _require(grid.shape == counts.shape and np.issubdtype(counts.dtype, np.integer)
             and (counts >= 0).all() and np.isfinite(grid).all(), "invalid cell counts or scores")
    total = int(counts.sum())
    _require(0 < total < 2**31, "invalid native population")
    live = counts > 0
    values = grid[live]
    order = np.argsort(values)[::-1]
    reached = np.cumsum(counts[live][order], dtype=np.int64)
    cut = values[order[np.searchsorted(reached, (total + 99) // 100)]]
    higher, tied = live & (grid > cut), live & (grid == cut)
    above, same = int(counts[higher].sum()), int(counts[tied].sum())
    remaining, denominator = total - 100 * above, 100 * same
    _require(0 < remaining <= denominator, "invalid hotspot boundary")
    units = np.zeros(grid.shape, dtype=np.int64)
    units[higher] = denominator
    units[tied] = remaining
    # The total in integer units is total*same < 2**62, including a flat map.
    _require(int((units * counts).sum()) == total * same, "hotspot mass differs from 1%")
    return units, denominator


def _region_cells(mask, x, y, cols):
    """Retain every original foreground pixel and group its linear cell index by 8-component."""
    _require(mask.shape == (len(y), len(x)) and mask.dtype == np.bool_, "invalid original mask")
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
    _require(n > 0, "empty tiny mask")
    yy, xx = np.nonzero(mask)
    regions = labels[yy, xx]
    sizes = np.bincount(regions, minlength=n+1)[1:]
    _require((sizes > 0).all() and sizes.sum() == len(xx), "lost component pixels")
    cell_ids = y[yy] * cols + x[xx]
    starts = np.r_[0, np.cumsum(sizes[:-1], dtype=np.int64)]
    return cell_ids[np.argsort(regions)], starts, sizes


def _coverage(grid, counts, components):
    units, denominator = _allocation(grid, counts)
    ids, starts, sizes = components
    # Repeated cell indices are intentional. Each entry represents one original pixel.
    covered = np.add.reduceat(units.ravel()[ids], starts)
    fractions = covered.astype(np.float64) / denominator / sizes
    _require(((fractions >= 0) & (fractions <= 1)).all(), "invalid regional coverage")
    return float(fractions.mean())


def _accepted(job):
    from signalops.dispatch import active
    from signalops.pixels import sealed_predictions
    from signalops.provenance import checked, read

    folder = active(job)
    accepted = read(folder.parent / "accepted.json")
    _require(accepted["task"] == job["task"] and accepted["attempt"] == folder.name
             and accepted["protocol"] == job["request"]["protocol"], "wrong accepted task")
    seal = read(checked(folder / "seal.json", accepted["seal"]))
    pixel = read(checked(folder / "pixel.json", accepted["pixel"]))
    req, rows = sealed_predictions(folder)
    queries = rows[len(req["support"]):]
    _require(req == job["request"] and req["arm"] == job["arm"] and req["methods"] == list(SPECS)
             and pixel["seal"] == accepted["seal"] and pixel["n"] == len(queries)
             and [p["uid"] for p in queries] == [key["uid"] for key in req["queries"]]
             and all(p["uid"] + ".npz" in seal["files"] for p in queries), "packet differs from plan")
    return folder, req, queries, pixel["gt"]


def _read_maps(path, pred, valid, counts, components):
    scores = {}
    with np.load(path, allow_pickle=False) as bundle:
        _require(sorted(bundle.files) == sorted(pred["methods"]) == sorted(SPECS), "incomplete score bundle")
        for method in SPECS:
            grid = bundle[method]
            _require(grid.shape == valid.shape and grid.dtype == np.float32
                     and not grid[~valid].any() and 0 <= grid.min() and grid.max() <= 2
                     and sha256(grid.tobytes(order="C")).hexdigest() == pred["methods"][method]["map_sha256"],
                     "sealed map mismatch")
            scores[method] = _coverage(grid, counts, components)
    return scores


def _packet(job):
    from fad.geometry import geometry
    from signalops.audit import source_ids
    from signalops.prepare import data

    folder, req, queries, gt_hash = _accepted(job)
    roster = source_ids()
    w, h = req["native"]
    meta = geometry(w, h, req["arm"])
    valid = meta.valid_fractions(PATCH) > 0
    x, y, counts = _projection(w, h, meta.effective_width, meta.effective_height, valid.shape)
    _require(not counts[~valid].any(), "pixel assigned to invalid cell")
    gt = sha256()
    rows = []
    for pred in queries:
        uid = pred["uid"]
        row = roster[uid]
        _require(row["role"] == "dev" and row["category"] == job["cat"]
                 and (row["width"], row["height"]) == (w, h)
                 and row["tiny"] == (0 < 400 * row["mask_pixels"] < w*h), "unexpected development query")
        gt.update(f"{uid}/{row['mask_sha256']}/{row['mask_pixels']}\n".encode())
        if not row["tiny"]:
            continue
        components = _region_cells(data.load_mask(row), x, y, valid.shape[1])
        _require(components[2].sum() == row["mask_pixels"], "original mask area changed")
        scores = _read_maps(folder / (uid + ".npz"), pred, valid, counts, components)
        rows.append(dict(uid=uid, arm=job["arm"], db=row["dataset"], category=job["cat"],
                         group=row["group"], regions=len(components[2]), **scores))
    _require(gt.hexdigest() == gt_hash and rows, "GT digest changed or no tiny development images")
    return rows


def _tables(rows):
    """Image scores -> equal groups -> equal categories -> equal databases, with raw counts."""
    frame = pd.DataFrame(rows)
    methods = list(SPECS)
    _require(len(frame) and not frame.duplicated(["arm", "uid"]).any()
             and not frame.isna().any().any() and (frame.regions > 0).all()
             and ((frame[methods] >= 0) & (frame[methods] <= 1)).all().all(), "invalid image roster")
    identity = ["uid", "db", "category", "group", "regions"]
    reference = None
    for _, arm in frame.groupby("arm"):
        current = arm[identity].sort_values("uid").reset_index(drop=True)
        _require((reference is None or current.equals(reference)) and set(arm.db) == {"a2", "real"},
                 "unmatched arms or databases")
        reference = current
    keys = ["arm", "db", "category"]
    means = {method: "mean" for method in methods}
    groups = frame.groupby(keys + ["group"], as_index=False).agg({**means, "uid": "size", "regions": "sum"})
    groups = groups.rename(columns={"uid": "images"}).assign(groups=1)
    aggregate = dict(means, images="sum", groups="sum", regions="sum")
    classes = groups.groupby(keys, as_index=False).agg(aggregate)
    databases = classes.groupby(["arm", "db"], as_index=False).agg(aggregate)
    equal = databases.groupby("arm", as_index=False).agg(aggregate).assign(db="equal-db")

    def long(table, keys):
        columns = [*keys, "images", "groups", "regions"]
        data = table.assign(candidate=table.DctJoin).melt(id_vars=columns + ["candidate"], value_vars=methods,
                                                         var_name="method", value_name="coverage")
        data["dct_minus_method"] = data.pop("candidate") - data.coverage
        return data.sort_values(keys + ["method"], ignore_index=True)

    return long(classes, keys), long(pd.concat([databases, equal], ignore_index=True), ["arm", "db"])


def hotspot_tables(tasks, out, workers=6):
    """After acceptance, write two ID-free summaries and return the per-database table."""
    jobs = list(tasks)
    pairs = {(j["arm"], j["cat"]) for j in jobs}
    _require(workers >= 1 and len(pairs) == len(jobs) > 0
             and pairs == {(a, c) for a in "LMHN" for _, c in pairs}, "incomplete or duplicate packet plan")
    if workers == 1:
        blocks = [_packet(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            blocks = list(pool.map(_packet, jobs))
    classes, macro = _tables([row for block in blocks for row in block])
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    classes.to_csv(out / "hotspot_classes.csv", index=False)
    macro.to_csv(out / "hotspot.csv", index=False)
    return macro
