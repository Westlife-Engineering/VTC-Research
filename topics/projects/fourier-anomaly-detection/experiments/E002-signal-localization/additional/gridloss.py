"""Read-only decomposition of the accepted G development hotspot results. See GRIDLOSS.md."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from postmap.operators import _order
from regrid.hotspot import _accepted, _allocation, _projection, _region_cells, _require
from regrid.operators import EPS, PATCH, SPECS, _assign, _energies, _validate

JOINS = {"DctJoin": "F", "TotalJoin": "T", "GradJoin": "G", "ShuffleJoin": "U"}
CONTROLS = ("Raw", "TotalJoin", "GradJoin", "ShuffleJoin")
MAPS = ("Raw", *JOINS)
CHANGES = (("T", "F"), ("H", "F"), ("G", "F"), ("U", "F"), ("D", "G"),
           *((m, "DctJoin") for m in CONTROLS))
KEYS = {"geometry": [], "rank": ["scope", "signal"], "pairs": ["scope", "before", "after"],
        "hotspot": ["control"]}
G_RUN = "20261226T030958Z-gpu41-d5f0f74099c743e980c6d5eeff15630a"
G_PROTOCOL = "55f4f895b6f34baaed53d460e913f02b87fda641905ab5f5dde4f13aaa41262d"


def _weights(parts, mass):
    """Each supported region has equal weight. Repeated cell IDs denote native pixels."""
    ids, starts, sizes = parts
    _require(mass.ndim == 1 and mass.dtype == np.int64 and (mass >= 0).all(), "invalid native units")
    pixels = mass[ids]
    total = np.add.reduceat(pixels, starts)
    n = int(np.count_nonzero(total))
    den = np.repeat(total, sizes)
    share = np.divide(pixels, den, out=np.zeros(len(ids)), where=den > 0)
    weights = np.bincount(ids, weights=share, minlength=len(mass))
    if n:
        weights /= n
    _require(abs(weights.sum() - bool(n)) < 1e-11, "invalid regional weights")
    return weights, n


def _signals(maps, rgb, full):
    """Recompute only fixed cues and verify the exact sealed placement of each joint map."""
    t, h, shuffled, grad = (v.ravel() for v in _energies(rgb))
    den = t + np.float32(EPS)
    values = dict(T=t, H=h, F=h/den, D=grad, G=grad/den, U=shuffled/den)
    values.update({m: maps[m][full] for m in MAPS})
    _require(all(v.shape == (int(full.sum()),) and np.isfinite(v).all() for v in values.values())
             and (h <= t).all() and (shuffled <= t).all(), "invalid full-cell cues")
    ranks = {name: _order(v)[2] for name, v in values.items()}
    if t.size:
        raw = np.sort(values["Raw"], kind="stable")
        for name, cue in JOINS.items():
            placed, _ = _assign(raw, ranks["Raw"], values[cue], True)
            _require(placed.tobytes() == values[name].tobytes(), "sealed join placement differs")
    return values, ranks


def _rank_rows(values, ranks, foreground):
    n = len(ranks["Raw"])
    for scope, (weight, nr) in foreground.items():
        for name, r in ranks.items():
            row = dict(scope=scope, signal=name, regions=nr, positive_regions=nr)
            if nr:
                # G uses twice the one-based midrank. Centering by half a rank gives a mid-CDF.
                delta = r - ranks["Raw"]
                row.update(value=weight @ values[name], midrank=weight @ (r-1) / (2*n),
                           minus_raw=weight @ delta / (2*n), down=weight @ (delta < 0),
                           same=weight @ (delta == 0), up=weight @ (delta > 0))
            yield row


def _transition(table):
    """Rows and columns index loss, tie, win. Count strict reversals separately."""
    _require(table.shape == (3, 3) and (table >= 0).all()
             and abs(table.sum()-1) < 1e-10, "invalid pair masses")
    score = np.array([0., .5, 1.])
    delta = score[None, :] - score[:, None]
    before, after = table.sum(axis=1), table.sum(axis=0)
    return dict(win_before=before @ score, win_after=after @ score,
                tie_before=before[1], tie_after=after[1],
                gain=(table * delta.clip(min=0)).sum(), loss=(table * (-delta).clip(min=0)).sum(),
                flip_down=table[2, 0], flip_up=table[0, 2])


def _pairs(ranks, foreground, background, area, active, hot):
    """One cell at a time, no Cartesian product of the whole grid or sampled pairs."""
    # Each entry maps a foreground distribution to a background mass on full cells.
    settings = {"all": ("all", background.astype(np.int64)),
                "area": ("all", area * background),
                "active": ("active", (active & background).astype(np.int64)),
                "hot_fg": ("hot_fg", background.astype(np.int64)),
                "hot_both": ("hot_fg", area * hot * background)}
    cells = np.flatnonzero(background)
    names = list(ranks)
    before, after = np.array([[names.index(a), names.index(b)] for a, b in CHANGES]).T
    offset = 9 * np.arange(len(CHANGES))[:, None]
    scores = np.stack(list(ranks.values()))
    negatives = scores[:, cells]
    # Counts and units are integer through normalization. area*hot is bounded by native 1% mass.
    tables, weights = {}, {}
    for scope, (fg, mass) in settings.items():
        total = int(mass.sum())
        if foreground[fg][1] and total:
            weights[scope] = np.tile(mass[cells], len(CHANGES)), total
            tables[scope] = np.zeros((len(CHANGES), 3, 3))
    for index in np.flatnonzero(foreground["all"][0]):
        if not tables:
            break
        state = np.sign(scores[:, index, None] - negatives) + 1
        bins = (offset + 3*state[before] + state[after]).ravel()
        for scope, table in tables.items():
            share = foreground[settings[scope][0]][0][index]
            if share:
                mass, total = weights[scope]
                if total <= 2**53:
                    joint = np.bincount(bins, weights=mass, minlength=table.size)
                else:
                    # Weighted bincount uses binary64. Preserve exact large counts until division.
                    joint = np.zeros(table.size, np.int64)
                    np.add.at(joint, bins, mass)
                table += share * (joint.reshape(table.shape) / total)
    for scope, (fg, _) in settings.items():
        nr = foreground[fg][1]
        for i, (a, b) in enumerate(CHANGES):
            row = dict(scope=scope, before=a, after=b, positive_regions=nr,
                       regions=nr if scope in tables else 0)
            if scope in tables:
                row.update(_transition(tables[scope][i]))
            yield row


def _signed_delta(left, right, occupied):
    """Exact subtraction of boundary fractions before casting, without int64 cross products."""
    a, b = left[0].ravel()[occupied], right[0].ravel()[occupied]
    x, y = int(left[1]), int(right[1])
    delta = np.empty(a.size)
    # Each array has at most three levels (none, fractional, all).
    for p in np.unique(a):
        for q in np.unique(b):
            delta[(a == p) & (b == q)] = (int(p)*y - int(q)*x) / (x*y)
    return delta


def _hotspot(allocated, weight, buckets, regions):
    cells = np.flatnonzero(weight)
    w = weight[cells]
    dct = allocated["DctJoin"]
    dct_mass = dct[0].ravel()[cells] / dct[1]
    for name in CONTROLS:
        other = allocated[name]
        base = other[0].ravel()[cells] / other[1]
        change = _signed_delta(dct, other, cells)
        gain, loss = change.clip(min=0), (-change).clip(min=0)
        row = dict(control=name, regions=regions, positive_regions=regions, baseline=w @ base,
                   dct=w @ dct_mass, kept=w @ np.minimum(base, dct_mass), gain=w @ gain, loss=w @ loss)
        for k, mask in buckets.items():
            row["gain_"+k] = w @ (gain * mask[cells])
            row["loss_"+k] = w @ (loss * mask[cells])
        _require(abs(row["baseline"] - row["kept"] - row["loss"]) < 1e-12 and
                 abs(row["dct"] - row["kept"] - row["gain"]) < 1e-12, "hotspot losses do not add up")
        yield row


def _image(maps, rgb, mask, projection):
    """Summarize one tiny image. No native cell, group or image identifiers leave diagnose()."""
    x, y, counts = projection
    h, w = rgb.shape[1:]
    valid = np.zeros(counts.shape, bool)
    valid[:(h+PATCH-1)//PATCH, :(w+PATCH-1)//PATCH] = True
    rows, cols = _validate(maps["Raw"], valid, rgb)
    full = np.zeros_like(valid)
    full[:rows, :cols] = True
    _require(not counts[~valid].any() and int(counts.sum()) == mask.size, "invalid projected area")
    partial = valid & ~full
    for name in MAPS:
        grid = maps[name]
        _require(grid.shape == valid.shape and grid.dtype == np.float32 and not grid[~valid].any()
                 and 0 <= grid.min() and grid.max() <= 2
                 and grid[partial].tobytes() == maps["Raw"][partial].tobytes(), "invalid score map")
    values, ranks = _signals(maps, rgb, full)
    parts = _region_cells(mask, x, y, valid.shape[1])
    ids, _, sizes = parts
    n = len(sizes)
    occupied = np.bincount(ids, minlength=counts.size).reshape(counts.shape)
    _require((occupied <= counts).all(), "foreground exceeds cell population")
    area = counts[full]
    background = (area > 0) & (occupied[full] == 0)
    allocated = {k: _allocation(maps[k], counts) for k in MAPS}
    hot = allocated["Raw"][0]
    zero = np.zeros_like(full)
    low = np.zeros_like(full)
    zero[full] = values["T"] == 0
    low[full] = (values["T"] > 0) & (values["T"] <= EPS)
    active = full & ~(zero | low)
    buckets = {k: v.ravel() for k, v in dict(partial=partial, zero=zero, low=low, active=active).items()}
    _require(np.all(sum(b.astype(np.int8) for b in buckets.values()) == valid.ravel()), "energy partition")
    all_weight, all_regions = _weights(parts, np.ones(counts.size, np.int64))
    _require(all_regions == n, "incomplete region weights")
    geometry = dict(regions=n, positive_regions=n, native_pixels=mask.size, defect_pixels=len(ids),
                    full_cells=area.size, empty_full_cells=int((area == 0).sum()),
                    partial_cells=int(partial.sum()), empty_partial_cells=int((counts[partial] == 0).sum()),
                    full_defect_cells=int((occupied[full] > 0).sum()), background_cells=int(background.sum()),
                    zero_cells=int(zero.sum()), low_cells=int(low.sum()),
                    zero_background_cells=int((zero[full] & background).sum()),
                    low_background_cells=int((low[full] & background).sum()),
                    span_x=PATCH*len(x)/w, span_y=PATCH*len(y)/h,
                    full_area=float(area.mean()) if area.size else np.nan,
                    partial_area=counts[partial].sum() / mask.size,
                    **{"defect_"+k: all_weight @ b for k, b in buckets.items()})
    foreground = {}
    for scope, mass in dict(all=full, active=active, hot_fg=hot * full).items():
        weight, nr = _weights(parts, mass.ravel().astype(np.int64))
        foreground[scope] = weight[full.ravel()], nr
    return dict(geometry=[geometry], rank=list(_rank_rows(values, ranks, foreground)),
                pairs=list(_pairs(ranks, foreground, background, area, active[full], hot[full])),
                hotspot=list(_hotspot(allocated, all_weight, buckets, n)))


def _aggregate(name, frame, reference=None):
    """Images -> groups -> classes -> databases. Suppress sparse rows only after aggregation."""
    keys = KEYS[name]
    identity = ["arm", "db", "category", "group", "uid"]
    _require(not frame.duplicated(identity+keys).any() and (frame.regions >= 0).all()
             and (frame.regions <= frame.positive_regions).all()
             and (frame.positive_regions <= frame.all_regions).all(), "invalid statistical support")
    counts = ["regions", "positive_regions", "all_regions"]
    counts += [k for k in frame if k.endswith(("_pixels", "_cells"))]
    metrics = [k for k in frame if k not in identity + keys + counts]
    data = frame.assign(images=(frame.regions > 0).astype(int), all_images=1)
    counts += ["images", "all_images"]

    def roll(source, levels, unit=None):
        rules = {k: "mean" for k in metrics}
        rules.update({k: "sum" for k in counts})
        result = source.groupby(levels+keys, as_index=False, sort=False).agg(rules)
        if unit:
            result[unit] = (result.regions > 0).astype(int)
            result["all_"+unit] = 1
            counts.extend((unit, "all_"+unit))
        return result

    groups = roll(data, identity[:4], "groups")
    classes = roll(groups, identity[:3], "classes")
    databases = roll(classes, identity[:2], "databases")
    equal = roll(databases, ["arm"]).assign(db="equal-db")
    out = pd.concat([classes.assign(databases=classes.classes, all_databases=1),
                     databases.assign(category="all"), equal.assign(category="all")], ignore_index=True)
    _require(not out[identity[:3]+keys+counts].isna().any().any(), "missing subgroup counts")
    out["supported"] = (out.groups >= 5) & ((out.db != "equal-db") | (out.databases == 2))
    if name == "hotspot" and reference is not None:
        _verify_hotspots(out, reference)
    out.loc[~out.supported, metrics] = np.nan
    _require(np.isfinite(out.loc[out.supported, metrics].to_numpy(float)).all(), "missing supported mean")
    fields = identity[:3] + keys
    return out[fields + ["supported"] + counts + metrics].sort_values(fields, ignore_index=True)


def _inputs():
    """Read only G's existing accepted development records. Do not invoke a dispatcher or scorer."""
    from signalops.provenance import ROOT, HERE, checked, read, digest

    _require(__debug__ and ROOT.name == G_RUN, "expected Run G and Python assertions")
    evidence = read(HERE/"results/regrid/evidence.json")
    _require(evidence["protocol"] == G_PROTOCOL and evidence["run"] == G_RUN
             and Path(evidence["root"]).resolve() == ROOT.resolve(), "wrong G archive")
    study = ROOT/"stages/regrid"

    def receipt(path):
        return read(checked(path, evidence["receipts"][str(path.relative_to(ROOT))]))

    lock = receipt(study/"lock.json")
    cert = receipt(study/"quality-accepted.json")
    sealed = receipt(study/"quality-sealed.json")
    imported = receipt(study/"imported.json")
    metrics = receipt(study/"tables/metrics.json")
    spec = lock["protocol"]
    _require(lock["hash"] == digest(spec) == G_PROTOCOL and spec["split"] == "P2b-dev"
             and spec["stage"] == "regrid" and spec["order"] == list(SPECS)
             and spec["readout"] == "{arm}.M.ref.16" and cert["status"] == "passed"
             and all(r["protocol"] == G_PROTOCOL for r in (cert, sealed, imported, metrics))
             and cert["plan"] == sealed["plan"] == imported["plan"]
             and cert["seal"] == evidence["receipts"]["stages/regrid/quality-sealed.json"],
             "development lock or acceptance mismatch")
    for path, fingerprint in spec["source"].items():
        checked(HERE/path, fingerprint)
    checked(ROOT/"meta/pip.freeze", spec["env"])
    pool = read(checked(ROOT/"meta/pool.json", spec["scope"]))
    index = read(checked(ROOT/"meta/anonymous-rgb.json", spec["anonymous_rgb"]))
    jobs = read(checked(study/"quality-plan.json", cert["plan"]))
    _require(len(index) == 582 and len(jobs) == len(cert["tasks"]) == 28
             and {(j["arm"], j["cat"]) for j in jobs} == {(a, c) for a in "LMHN" for c in pool},
             "missing G inputs")
    for j in jobs:
        task, req, category = j["task"], j["request"], pool[j["cat"]]
        _require(task == digest(["postmap", req]) and req["protocol"] == G_PROTOCOL
                 and [r["uid"] for r in req["queries"]] == category["queries"]
                 and [r["uid"] for r in req["support"]] == category["cal"], "wrong development plan")
        folder = ROOT/"tasks"/task
        accepted = read(checked(folder/"accepted.json", cert["tasks"][task]))
        before = read(checked(folder/"sealed.json", sealed["tasks"][task]))
        _require(accepted["seal"] == before["seal"] and accepted["attempt"] == before["attempt"],
                 "accepted attempt differs from seal")
    reference = pd.concat([pd.read_csv(checked(study/"tables"/f, metrics["files"][f]))
                           for f in ("hotspot.csv", "hotspot_classes.csv")], ignore_index=True)
    return jobs, index, reference.fillna({"category": "all"})


def _load(pred, record, meta, folder):
    from signalops.provenance import ROOT, checked
    from signalops.frontend import decoded, resize, rgb_hash

    uid = pred["uid"]
    shape = record["shapes"][meta.arm]
    wh = (meta.effective_width, meta.effective_height)
    _require(record["uid"] == uid and (shape["width"], shape["height"]) == wh, "RGB key mismatch")
    checked(ROOT/"rgb"/(uid+".npy"), record["source"])
    original = decoded(record)
    image = resize(original, wh)
    _require(original.size == (meta.width, meta.height)
             and rgb_hash(image) == shape["rgb"] == pred["meta"]["rgb"], "RGB content mismatch")
    rgb = np.ascontiguousarray(np.asarray(image).transpose(2, 0, 1), dtype=np.float32) / np.float32(255)
    maps = {}
    with np.load(folder/(uid+".npz"), allow_pickle=False) as bundle:
        _require(sorted(bundle.files) == sorted(pred["methods"]) == sorted(SPECS), "incomplete score bundle")
        for m in MAPS:
            maps[m] = bundle[m]
            _require(sha256(maps[m].tobytes()).hexdigest() == pred["methods"][m]["map_sha256"],
                     "sealed map mismatch")
    grid = np.load(checked(ROOT/"grids"/meta.arm/(uid+".npy"), pred["effective"]), allow_pickle=False)
    valid = meta.valid_fractions(PATCH) > 0
    _require(grid.shape == maps["Raw"].shape == valid.shape and grid.dtype == np.float32
             and grid[valid].tobytes() == maps["Raw"][valid].tobytes(), "Raw input mismatch")
    return maps, rgb


def _packet(job, index):
    from fad.geometry import geometry
    from signalops.audit import source_ids
    from signalops.prepare import data

    folder, req, queries, gt_hash = _accepted(job)
    roster = source_ids()
    w, h = req["native"]
    meta = geometry(w, h, job["arm"])
    projection = _projection(w, h, meta.effective_width, meta.effective_height, meta.grid_shape(PATCH))
    gt = sha256()
    for pred in queries:
        uid = pred["uid"]
        row = roster[uid]
        _require(row["role"] == "dev" and row["category"] == job["cat"]
                 and (row["width"], row["height"]) == (w, h)
                 and row["tiny"] == (0 < 400*row["mask_pixels"] < w*h), "wrong development query")
        gt.update(f"{uid}/{row['mask_sha256']}/{row['mask_pixels']}\n".encode())
    _require(gt.hexdigest() == gt_hash, "GT digest changed")
    for pred in queries:
        uid = pred["uid"]
        row = roster[uid]
        if not row["tiny"]:
            continue
        maps, rgb = _load(pred, index[uid], meta, folder)
        mask = data.load_mask(row)
        _require(mask.sum() == row["mask_pixels"], "original area changed")
        result = _image(maps, rgb, mask, projection)
        audit = pred["meta"]["diagnostics"]
        g = result["geometry"][0]
        _require(g["full_cells"] == audit["full"] and g["partial_cells"] == audit["partial"]
                 and g["zero_cells"] == audit["zero_ac"] and g["zero_cells"]+g["low_cells"] == audit["low_ac"],
                 "sealed cell counts differ")
        identity = dict(uid=uid, arm=job["arm"], db=row["dataset"], category=job["cat"],
                        group=row["group"], all_regions=g["regions"])
        yield identity, result


def _verify_hotspots(table, reference):
    keys = ["arm", "db", "category", "images", "groups", "regions"]
    expected = reference[reference.method.isin(MAPS)].pivot(index=keys, columns="method", values="coverage")
    _require(len(expected) == 40 and not expected.isna().any().any(), "incomplete G reference")
    for name in CONTROLS:
        block = table[table.control == name].set_index(keys, verify_integrity=True)
        _require(block.index.sort_values().equals(expected.index.sort_values()), "unmatched G supports")
        np.testing.assert_allclose(block[["baseline", "dct"]].to_numpy(),
                                   expected.loc[block.index, [name, "DctJoin"]].to_numpy(),
                                   atol=1e-12, rtol=0)


def diagnose() -> dict[str, pd.DataFrame]:
    """Validate the G archive, compute image statistics in memory and return only ID-free summaries."""
    jobs, index, reference = _inputs()
    records = {name: [] for name in KEYS}
    for job in jobs:
        for identity, result in _packet(job, index):
            for name, rows in result.items():
                records[name].extend({**identity, **r} for r in rows)
    roster = pd.DataFrame(records["geometry"])
    _require(not roster.duplicated(["arm", "uid"]).any() and set(roster.arm) == set("LMHN"), "bad arms")
    identities = ["uid", "db", "category", "group", "defect_pixels", "regions"]
    anchor = roster.loc[roster.arm == "L", identities].sort_values("uid", ignore_index=True)
    _require(len(anchor) == 175 and anchor.regions.sum() == 444 and set(anchor.db) == {"a2", "real"}
             and len(anchor[["db", "category", "group"]].drop_duplicates()) == 49, "bad G population")
    for _, arm in roster.groupby("arm"):
        _require(arm[identities].sort_values("uid", ignore_index=True).equals(anchor), "unmatched G arms")
    return {"gridloss_"+k: _aggregate(k, pd.DataFrame(v), reference) for k, v in records.items()}

