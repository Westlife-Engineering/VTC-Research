"""Descriptive checks after the Y quality seal. Never reads masks or chooses methods.

The caller supplies the 10% / top 1% scored image table. Counts prefixed n_
are raw. Other rates and means average images within group, groups within class,
classes within database and finally databases. *_raw_rate is the raw fraction.
Calibration packets carry scores only. Coverage uses tiny development queries only.
The per-image upper bound is a diagnostic maximum over existing fixed-band windows.
Each new_b*_contribution is a signed difference from Q15 with all other images
set to zero, so the three contributions sum to the overall paired difference.
gain_q15 and loss_q15 split positive and negative per-image coverage changes.
Region-by-region replacements cannot be inferred from those image-level values.
Ring interactions compare RingF - SameF against the matching T and Rand changes.
The first four LOO targets are common to both K values, with K-1 training groups.
"""
from __future__ import annotations

from functools import lru_cache
import math
from pathlib import Path

import numpy as np
import pandas as pd

from signalops.provenance import digest, read
from signalops.windows import AREAS
from . import context
from .catalog import METHODS, NORMAL, PACKS


COMPACT = (
    "diag_kurtosis.csv", "diag_kurtosis_coverage.csv", "diag_spectrum.csv",
    "diag_spectral_pairs.csv", "diag_context.csv", "diag_context_loo.csv",
)
OPS = {op for op in PACKS if op in context.SPECS or op in NORMAL}
OPS.update(("Q11", "Q15", "FRawMasked", "FKurtosis"))
NAMES = {m for op in OPS for m in PACKS[op]}
PAIRS = (
    ("FRawMasked", "Q11_original"), ("Q11", "Q11_original"), ("Q11", "Q12"),
    ("FBandBalance", "FRawMasked"), ("FBandBalance", "Q11"),
    ("FBandFlat", "FRawMasked"), ("FBandFlat", "Q11"), ("FBandBalance", "FBandFlat"),
    ("FPowerBandsPhase", "FPowerBands"), ("FPowerBandsPhase", "FPowerTotalPhase"),
    ("FPowerTotalPhase", "FPowerTotal"), ("FPowerBands", "FPowerTotal"),
    ("FKurtosis", "Q15"),
)
WINDOW = ["x1", "y1", "x2", "y2", "side", "window1", "window2", "ties1", "ties2"]
SCALES = ("half", "double")


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _packet(job):
    from signalops.dispatch import active
    from signalops.pixels import sealed_predictions

    path = active(job)
    req, records = sealed_predictions(path)
    seal = read(path / "seal.json")
    op = job["op"]
    _check(job["kind"] == "quality" and job["task"] == digest(["quality", req])
           and job["arm"] == req["arm"] and op == req["op"]
           and PACKS[op] == job["methods"] == req["methods"] == seal["methods"],
           f"wrong quality packet {op}")
    _check({"pred.jsonl", "heldout.json", "grid.z"} <= seal["files"].keys()
           and all(seal[key] == len(req[key]) for key in ("queries", "support")),
           f"incomplete seal {op}")
    ids = [r["uid"] for r in req["reference"]]
    folds = read(path / "heldout.json")
    _check(seal["reference"]["uids"] == ids and len(set(ids)) == len(ids) == METHODS[op]["k"]
           and not set(ids).intersection(p["uid"] for p in records)
           and [f["uid"] for f in folds] == ids, f"reference identity {op}")
    for i, fold in enumerate(folds):
        _check(fold["train"] == ids[:i] + ids[i+1:], f"leave-one-out training order {op}")
    return req, records, folds


@lru_cache(maxsize=64)
def _geometry(w, h):
    """Independent count of the visible cells common to all valid shifts."""
    def axis(length):
        u = np.arange(max(1, (length + 15) // 16 - 1))
        d = np.arange(-1, 3)
        lo = np.maximum(u - 1, 0)
        hi = np.minimum(u + 1, len(u) - 1)
        return (lo[:, None] + d >= 0) & (hi[:, None] + d < length // 16)

    y, x = axis(h), axis(w)
    cells = np.outer(y.sum(1), x.sum(1)) - np.outer(y[:, 1:3].sum(1), x[:, 1:3].sum(1))
    return len(y), len(x), int((cells == 0).sum()), int(cells.sum())


def _ring(diags, k, held, size):
    # Matching is repeated across three packets. Count each image/size/K only once.
    items = [d for op, d in diags.items() if op in context.SPECS and METHODS[op]["k"] == k]
    _check(items and all(d == items[0] for d in items), "ring diagnostics disagree between packets")
    d = items[0]
    rows, cols, empty, cells = _geometry(*size)
    n = rows * cols
    refs = k - int(held)
    moved = d["ring_nonzero"]
    _check((d["nominal_k"], d["references"], d["windows"], d["ring_pairs"],
            d["ring_empty_windows"], d["ring_valid_cells"]) == (k, refs, n, n*refs, empty, cells)
           and 0 <= moved <= (n-empty)*refs, "invalid outer-ring support")
    return dict(k=k, references=refs, n_windows=n, n_empty_windows=empty, n_pairs=n*refs,
                n_nonzero=moved, offset_rate=moved/(n*refs), empty_rate=empty/n,
                valid_cells_per_window=cells/n)


def _heldout(packets, label, rings, loo):
    for k in (4, 16):
        bank = {op: p[2] for op, p in packets.items() if METHODS[op]["k"] == k}
        for i in range(k):
            diagnostics = {op: folds[i]["diagnostics"] for op, folds in bank.items()
                           if op in context.SPECS}
            ring = _ring(diagnostics, k, True, packets["Q15"][0]["size"])
            for subset in (["loo", "loo_first4"] if i < 4 else ["loo"]):
                rings.append(dict(**label, subset=subset, group=i, **ring))
        for op, folds in bank.items():
            scores = [f["values"] if op in context.SPECS else {op: f} for f in folds]
            _check(all(set(row) == set(PACKS[op]) for row in scores), "incomplete holdout methods")
            for m in PACKS[op]:
                values = np.array([[r[m]["mean"], r[m]["top"]] for r in scores], dtype=float)
                _check(np.isfinite(values).all() and (values >= 0).all(), "invalid holdout score")
                mean, top = values.T
                loo.append(dict(**label, k=k, train=k-1, method=m, folds=len(folds),
                                mean_response=mean.mean(), mean_top=top.mean(), min_top=top.min(),
                                max_top=top.max(), sd_top=top.std(), first4_mean=mean[:4].mean(),
                                first4_top=top[:4].mean()))


def _selection(d, legacy, values, scored, calibration):
    old, mean, new = (d[f"f_kurt_{name}_band"] for name in ("q15", "mean", "new"))
    n, empty = d["f_power_windows"], d["f_power_empty_windows"]
    _check((old, mean, n, empty) == tuple(legacy[key] for key in
           ("rarest_band", "strongest_band", "window_count", "invalid_windows"))
           and 0 <= empty <= n and (new == 0) == (empty == n), "legacy Q15 or empty support mismatch")
    for chosen, key in ((old, "f_kurt_b{}_q15"), (mean, "f_power_b{}_mean"),
                        (new, "f_kurt_b{}_new")):
        best = max((1, 2, 3), key=lambda b: d[key.format(b)])
        _check((chosen or 1) == best, "wrong selected band or tie")
    changed = new > 0 and old != new
    _check(changed == d["f_kurt_changed"], "wrong selection change flag")
    row = dict(n_changed=int(changed), changed_rate=float(changed),
               n_map_checks=0 if calibration else 3, n_score_checks=3)
    for method, prefix, chosen in (("Q15", "q15", old), ("Q15_mean", "mean", mean),
                                   ("FKurtosis", "new", new)):
        fixed = f"Q15_b{chosen or 1}"
        left, right = values[method], values[fixed]
        if calibration:
            _check(left == right, f"{method} calibration score differs from {fixed}")
        else:
            fields = ("map_sha256", "windows", "score", "empty")
            _check(all(left[k] == right[k] for k in fields), f"{method} response differs from {fixed}")
            for field in ("coverage", "miss"):
                x, y = getattr(scored[method], field), getattr(scored[fixed], field)
                _check(x == y or (pd.isna(x) and pd.isna(y)), f"{method} GT mismatch with {fixed}")
        for b in range(0 if prefix == "new" else 1, 4):
            row[f"n_{prefix}_b{b}"] = int(chosen == b)
    for suffix in SCALES:
        for prefix, chosen in (("q15", old), ("new", new)):
            scaled = d[f"f_kurt_{suffix}_{prefix}_band"]
            _check(scaled in ((1, 2, 3) if prefix == "q15" else (0, 1, 2, 3)), "scaled band")
            switch = scaled != chosen
            row[f"n_{prefix}_{suffix}_switch"] = int(switch)
            row[f"{prefix}_{suffix}_switch_rate"] = float(switch)
        _check(d[f"f_kurt_{suffix}_same"] == (d[f"f_kurt_{suffix}_new_band"] == new),
               "wrong scale invariance flag")
        row[f"max_{suffix}_abs_error"] = d[f"f_kurt_{suffix}_max_abs_error"]
    return row


def _spectrum(amp, power, size):
    w, h = size
    ny, nx, _, _ = _geometry(w, h)
    n = ny * nx
    bins = (w+64)*(h+64)
    active = sum(amp[f"f_amp_b{b}_bins"] for b in range(4))
    energy = sum(amp[f"f_amp_b{b}_energy"] for b in range(4))
    _check(0 <= active == amp["f_amp_active_bins"] <= bins == amp["f_amp_total_bins"]
           and (ny, nx, n) == (power["f_power_rows"], power["f_power_cols"], power["f_power_windows"]),
           "frequency or window grid mismatch")
    row = dict(active_bin_rate=active/bins, empty_window_rate=power["f_power_empty_windows"]/n)
    for b in range(4):
        row[f"b{b}_energy_share"] = amp[f"f_amp_b{b}_energy"]/energy if energy else 0.
        row[f"b{b}_rms"] = amp[f"f_amp_b{b}_rms"]
        if b:
            mu = power[f"f_power_b{b}_mean"]
            retained = power[f"f_kurt_b{b}_eps_retained"]
            _check(math.isclose(retained, mu**2/(mu**2 + 1e-6), rel_tol=1e-5, abs_tol=1e-10),
                   "incorrect epsilon retention")
            row[f"b{b}_mean_power"] = mu
            row[f"b{b}_eps_retained"] = retained
            row[f"b{b}_eps_dominant_rate"] = float(mu < 1e-3)
    for label, channels in (("total", 1), ("bands", 3)):
        total = channels * (ny+8) * ((nx+8)//2+1)
        count = power[f"f_power_{label}_active_half_bins"]
        _check(0 <= count <= total == power[f"f_power_{label}_half_bins"], "second FFT shape")
        row[f"{label}_grid_active_half_bin_rate"] = count/total
    _check(all(math.isfinite(v) and v >= 0 for v in row.values()), "invalid spectrum summary")
    return row


def _coverage(scored, chosen):
    c = {m: scored[m].coverage for m in ("Q15", "Q15_mean", "FKurtosis", "Q15_b1", "Q15_b2", "Q15_b3")}
    upper = max(c[f"Q15_b{b}"] for b in range(1, 4))
    _check(all(0 <= v <= upper <= 1 for v in c.values()), "single-band bound violated")
    delta = c["FKurtosis"]-c["Q15"]
    contributions = {f"new_b{b}_contribution": delta if chosen == b else 0. for b in (1, 2, 3)}
    _check(sum(contributions.values()) == delta, "empty grid changed coverage")
    return dict(**c, image_upper=upper, gap_to_upper=upper-c["FKurtosis"],
                attained_upper=float(upper == c["FKurtosis"]), no_band_hit=float(upper == 0),
                delta_q15=delta, delta_mean=c["FKurtosis"]-c["Q15_mean"], **contributions,
                gain_q15=max(0., delta), loss_q15=max(0., -delta),
                q15_miss=scored["Q15"].miss, new_miss=scored["FKurtosis"].miss)


def _overlap(left, right, items):
    x, y = items[left], items[right]
    s = x.side
    _check(s == y.side and s > 0, "unmatched windows")
    area = sum(max(0, s-abs(a-c))*max(0, s-abs(b-d))
               for a, b in ((x.x1, x.y1), (x.x2, x.y2))
               for c, d in ((y.x1, y.y1), (y.x2, y.y2)))
    _check(0 <= area <= 2*s*s, "invalid window overlap")
    return dict(method=left, control=right, overlap=area/(2*s*s),
                n_same_windows=int(area == 2*s*s), n_disjoint=int(area == 0))


def _join_query(records, uid, values):
    scored = {}
    for m, item in values.items():
        row = records.pop((uid, m), None)
        ref = METHODS[m]["k"]
        _check(row is not None and row.ref == (f"K{ref}" if ref else "main")
               and (row.score, row.empty) == (item["score"], item["empty"])
               and len(bytes.fromhex(item["map_sha256"])) == 32
               and [tuple(v[:2]) for v in item["windows"]] == list(AREAS)
               and item["windows"][0][2:] == [getattr(row, key) for key in WINDOW],
               f"sealed/scored mismatch {m}")
        scored[m] = row
    first = scored["Q15"]
    _check(first.kind in ("tiny", "normal", "other")
           and all((v.group, v.kind) == (first.group, first.kind) for v in scored.values()),
           "group or kind mismatch")
    return scored


def _read_cells(jobs, images):
    # Only sealed diagnostic packets and the supplied GT join are needed.
    tasks = {}
    for j in jobs:
        if j["op"] in OPS:
            key = (j["cat"], j["arm"], j["op"])
            _check(key not in tasks, "duplicate packet")
            tasks[key] = j
    fields = ["db", "category", "arm", "uid", "group", "kind", "method", "ref",
              "score", "empty", "coverage", "miss", "area", "hot", *WINDOW]
    frame = images.loc[images.method.isin(NAMES), fields]
    _check(len(frame) and not frame.duplicated(["arm", "method", "uid"]).any()
           and frame.area.eq(10).all() and frame.hot.eq(1).all(), "expected unique 10% panels")
    shared = {}
    for (db, cat, arm), rows in frame.groupby(["db", "category", "arm"], observed=True):
        packets = {}
        for op in sorted(OPS):
            job = tasks.pop((cat, arm, op), None)
            _check(job is not None, f"missing diagnostic packet {cat}/{arm}/{op}")
            req, preds, folds = packets[op] = _packet(job)
            for name in ("protocol", "size", "native", "support", "queries"):
                key = name if name == "protocol" else (cat, arm, name)
                _check(shared.setdefault(key, req[name]) == req[name], f"inconsistent {name}")
            for i, item in enumerate(req["reference"]):
                _check(shared.setdefault((cat, i), item["uid"]) == item["uid"] and
                       shared.setdefault((cat, arm, i), item) == item, "non-nested reference bank")
        scored = {(row.uid, row.method): row for row in rows.itertuples(index=False)}
        yield dict(db=db, category=cat, arm=arm), packets, scored
        _check(not scored, "unmatched scores")
    _check(not tasks, "unmatched packets")


def _collect(jobs, images):
    selections, coverage, spectra, pairs, rings, loo = [], [], [], [], [], []
    for label, packets, records in _read_cells(jobs, images):
        _heldout(packets, label, rings, loo)
        req = packets["Q15"][0]
        for i, key in enumerate(req["support"] + req["queries"]):
            cal = i < len(req["support"])
            uid = key["uid"]
            values, diags = {}, {}
            for op, (_, rows, _) in packets.items():
                row = rows[i]
                payload = row["scores" if cal else "methods"]
                _check(row["uid"] == uid and set(payload) == set(PACKS[op]), "response identity")
                values.update(payload)
                diags[op] = row["meta"]["diagnostics"]
            scored = {} if cal else _join_query(records, uid, values)
            kind = "calibration" if cal else scored["Q15"].kind
            group = uid if cal else scored["Q15"].group
            power = diags["FKurtosis"]
            select = _selection(power, diags["Q15"]["Q15"]["32"], values, scored, cal)
            spectral = _spectrum(diags["FRawMasked"], power, req["size"])
            ring = [_ring(diags, k, False, req["size"]) for k in (4, 16)]
            ident = dict(**label, group=group)
            if kind == "tiny":
                coverage.append(dict(**ident, subset=kind, **_coverage(scored, power["f_kurt_new_band"])))
            subsets = ["calibration"] if cal else ["all"]
            if kind in ("tiny", "normal"):
                subsets.append(kind)
            for subset in subsets:
                header = dict(**ident, subset=subset)
                selections.append(dict(**header, **select))
                spectra.append(dict(**header, **spectral))
                for counts in ring:
                    result = dict(**header, **counts)
                    if subset == "tiny":
                        prefix = f"K{counts['k']}ctx"
                        for suffix in ("F", "T", "Rand"):
                            result[f"delta_{suffix}"] = (scored[prefix+"Ring"+suffix].coverage
                                                       - scored[prefix+"Same"+suffix].coverage)
                        result["interaction_F_T"] = result["delta_F"] - result["delta_T"]
                        result["interaction_F_Rand"] = result["delta_F"] - result["delta_Rand"]
                    rings.append(result)
                if subset in ("all", "tiny"):
                    for m, c in PAIRS:
                        pairs.append(dict(**header, **_overlap(m, c, scored),
                                          n_same_map=int(values[m]["map_sha256"] == values[c]["map_sha256"])))
    return selections, coverage, spectra, pairs, rings, loo


def _rollup(records, extra=(), deltas=()):
    """Per-class, database and equal-database rows. No pooled-frame macro estimates."""
    data = pd.DataFrame(records)
    keys = ["arm", "subset", *extra]
    cells = keys + ["db", "category"]
    raw = data.groupby(cells, observed=True)
    measures = [c for c in data if c not in cells + ["group"]]
    counts = [c for c in measures if c.startswith("n_")]
    maxima = [c for c in measures if c.startswith("max_")]
    means = [c for c in measures if c not in counts + maxima]
    groups = data.groupby(cells + ["group"], observed=True)[means].mean()
    by_class = groups.groupby(level=cells)
    table = by_class.mean()
    table["images"] = raw.size()
    table["groups"] = by_class.size()
    table["classes"] = 1
    if counts:
        table[counts] = raw[counts].sum()
    if maxima:
        table[maxima] = raw[maxima].max()
    for metric in deltas:
        for direction, sign in (("up", 1), ("down", -1)):
            key = f"n_{metric}_{direction}_"
            hits = sign * data[metric] > 1e-12
            table[key+"images"] = hits.groupby([data[k] for k in cells]).sum()
            table[key+"groups"] = (sign * groups[metric] > 1e-12).groupby(level=cells).sum()
            counts.extend([key+"images", key+"groups"])
    counts = ["images", "groups", "classes", *counts]
    table = table.reset_index()

    def collapse(source, by):
        grouped = source.groupby(by, observed=True)
        stats = grouped[means].mean()
        stats[counts] = grouped[counts].sum()
        if maxima:
            stats[maxima] = grouped[maxima].max()
        return stats.reset_index()

    db = collapse(table, keys + ["db"]).assign(category="all")
    both = collapse(db, keys).assign(db="equal-db", category="all")
    result = pd.concat([table, db, both], ignore_index=True)
    return result[cells + counts + means + maxima]


def summarize(jobs, out: Path, images: pd.DataFrame) -> None:
    """Validate all inputs before emitting six compact tables under out."""
    selections, coverage, spectra, pairs, rings, loo = _collect(jobs, images)
    choices = _rollup(selections)
    for name in ("changed", "q15_half_switch", "new_half_switch", "q15_double_switch", "new_double_switch"):
        choices[name+"_raw_rate"] = choices["n_"+name] / choices.images
    offsets = _rollup(rings, extra=("k",))
    offsets["offset_raw_rate"] = offsets.n_nonzero / offsets.n_pairs
    tables = (
        choices, _rollup(coverage, deltas=("delta_q15", "delta_mean")), _rollup(spectra),
        _rollup(pairs, extra=("method", "control")), offsets,
        pd.DataFrame(loo).sort_values(["arm", "db", "category", "k", "method"]),
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, table in zip(COMPACT, tables, strict=True):
        table.to_csv(out / name, index=False, float_format="%.12g")
