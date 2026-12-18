"""P28b transfer with the test cohort held fixed.

GG, GW, WG, WW use the first letter's raw test answers and the second
letter's normal cutoff on the same calibration draw. Subgroups follow actual
endpoint assignment and every alarm uses the strict score > cutoff rule.
"""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import io
import multiprocessing as mp
import os
from pathlib import Path
import tempfile

import numpy as np

import st_run as st
import cp_choices as choices
from analysis6 import tabulate
from common6 import digest, encode, hashfile, keyset, load, require, run_dir, sha


RAW = st.ROOT / "transfer"
OUT = st.OUT / "transfer"
COMBOS = ("GG", "GW", "WG", "WW")
GG, GW, WG, WW = range(len(COMBOS))
ASSIGNMENTS = ("unchanged", "changed")
METRICS = st.cr.COUNT_METRICS
EFFECTS = (
    ("threshold_at_g", GW, GG),
    ("answer_at_g", WG, GG),
    ("threshold_at_w", WW, WG),
    ("answer_at_w", WW, GW),
    ("both", WW, GG),
)
DIRECTIONS = (
    ("g_to_w", GG, GW, WG, WW),
    ("w_to_g", WW, WG, GW, GG),
)
WIDTH = 32
WORK = None


@dataclass
class Inventory:
    cases: list
    pairs: np.ndarray
    changed: np.ndarray
    bounds: np.ndarray
    order: dict
    sources: dict


def assignment(high_mask, canonical, low, high):
    """Express a canonical selection in the case's original endpoint order."""
    names = (canonical["low"], canonical["high"])
    require(low != high and set(names) <= {low, high}
            and canonical["mode"] in ("static", "W"), "route endpoints")
    if names[0] == names[1]:
        require(not high_mask.any(), "static route mask")
    return np.where(high_mask, names[1] == high, names[0] == high)


def inventory(spec):
    cases, roles = st.columns(spec)
    require(Counter(r["group"] for r in cases)
            == {"complete": 1841, "better": 13, "grid": 9, "median": 26}
            and len({r["case"] for r in cases}) == len(cases), "P28 locations")
    pairs = np.stack([roles[k] for k in ("G", "W")], axis=1)
    bank = choices.BANK / "accepted.json"
    rec = load(bank)
    mask_path = choices.BANK / "mask.npz"
    mask_sha = hashfile(mask_path)
    require(mask_sha == rec["masks"] and rec["order"] == [list(v) for v in choices.masks.ORDER],
            "signed mask receipt")
    columns_path = choices.LOC / "columns.csv"
    require(hashfile(columns_path) == rec["files"]["columns"]["sha256"], "signed route descriptors")
    columns = choices.csv_rows(columns_path)
    require([columns[i]["arm"] for i in spec["subset"]] == spec["columns"], "route order")
    inputs = run_dir(choices.TAG) / "inputs.json"
    order = load(inputs)["order"]
    with np.load(mask_path, allow_pickle=False) as data:
        selected, masks = data["selected"], data["column_mask"]
        bounds = np.r_[0, data["stops"]]
    require(bounds.shape == (len(choices.masks.ORDER) + 1,) and bounds[-1] == choices.masks.N
            and np.all(np.diff(bounds) > 0) and masks.dtype == selected.dtype == np.bool_
            and selected.shape == (len(cases), bounds[-1])
            and masks.shape == (len(columns), bounds[-1]), "mask dimensions")
    changed = np.empty_like(selected)
    for i, (row, pair) in enumerate(zip(cases, pairs, strict=True)):
        g, w = [spec["subset"][j] for j in pair]
        high_g, high_w = (assignment(masks[j], columns[j], row["low"], row["high"]) for j in (g, w))
        changed[i] = high_g != high_w
        require(np.array_equal(high_w, selected[i]) and not (high_w & ~high_g).any()
                and high_g.sum() == int(row["triggered"]) and high_w.sum() == int(row["upper"])
                and changed[i].sum() == int(row["changed"]), "signed assignment " + row["case"])
    return Inventory(cases, pairs, changed, bounds, order,
                     dict(bank=hashfile(bank), masks=mask_sha, mask_inputs=hashfile(inputs)))


def id_order(original, prepared):
    lookup = {row["id"]: i for i, row in enumerate(original)}
    ids = [row["id"] for row in prepared]
    require(len(original) == len(lookup) == len(ids) == len(set(ids))
            and set(ids) == lookup.keys(), "test ID join")
    return np.array([lookup[sid] for sid in ids])


def signed_counts(d, stamp, spec, products, nominal, use):
    """Extract the required columns once, independently of transfer shard boundaries."""
    root, rec = st.header(d, stamp, spec)
    size = len(products)
    draws = st.REPS + 1
    require(rec["products"] == list(products), "signed product order")
    cuts = np.empty((len(use), size, draws), np.float64)
    counts = np.empty((len(use), size, len(METRICS), draws), np.int32)
    for a, b in st.blocks(spec):
        left, right = use.searchsorted([a, b])
        if left == right:
            continue
        local = use[left:right] - a
        with st.read(root, rec, a, b) as raw:
            require(set(raw.files) == {"values", "counts", "cuts"}, "signed array fields")
            t, p, v = (raw[k] for k in ("cuts", "counts", "values"))
        require(t.shape == (size, draws, b - a) and t.dtype == np.float64
                and p.shape == (size, len(st.MODES), len(METRICS), draws, b - a)
                and p.dtype == np.int32
                and v.shape == (len(st.MODES), len(st.METRICS), draws, b - a),
                "signed array dimensions")
        c = p[:, st.cr.CALIBRATION_ONLY][..., local]
        fixed = p[:, st.cr.FIXED, :, 0][:, :, local]
        require(np.array_equal(c[:, :, 0], fixed)
                and np.array_equal(c.sum(axis=0), v[st.cr.CALIBRATION_ONLY, :len(METRICS)][..., local])
                and np.array_equal(fixed.sum(axis=0), v[st.cr.FIXED, :len(METRICS), 0][:, local])
                and np.array_equal(t[:, 0, local], nominal[:, use[left:right]])
                and np.isfinite(t[..., local]).all(), "signed cut and alarm identity")
        cuts[left:right] = np.moveaxis(t[..., local], -1, 0)
        counts[left:right] = np.moveaxis(c, -1, 0)
    return cuts, counts, dict(run=root.name, receipt=hashfile(root / "accepted.json"),
                              config=rec["config"], blocks=rec["blocks"])


def recount(labels, scores, cuts, changed):
    """Return arrays in subgroup × combination × metric × draw and subgroup × metric order."""
    counts = np.empty((len(ASSIGNMENTS), len(COMBOS), len(METRICS), cuts.shape[-1]), np.int32)
    eligible = np.empty((len(ASSIGNMENTS), len(METRICS)), np.int32)
    for s in range(len(ASSIGNMENTS)):
        for m, group in enumerate((labels == 1, labels == 0, labels > 0)):
            take = (changed == s) & group
            eligible[s, m] = take.sum()
            for answer in range(2):
                ordered = np.sort(scores[answer, take])
                above = len(ordered) - np.searchsorted(ordered, cuts, side="right")
                counts[s, 2 * answer:2 * answer + 2, m] = above
    return counts, eligible


def panel(test, columns, cuts, signed, changed):
    """Recount the four combinations for one location and verify both matched arms."""
    counts, eligible = [], []
    for j, (product, take) in enumerate(test.products.items()):
        scores = test.scores[np.ix_(take, columns)].T
        split = changed[take]
        require(np.array_equal(scores[0, ~split], scores[1, ~split]), "unchanged scores " + product)
        block, n = recount(test.labels[take], scores, cuts[j], split)
        require(np.array_equal(block.sum(axis=0)[[GG, WW]], signed[j]), "matched alarms " + product)
        require(np.array_equal(block[0, [GG, GW]], block[0, [WG, WW]]),
                "answer-only change on unchanged assignments " + product)
        counts.append(block)
        eligible.append(n)
    return np.stack(counts), np.stack(eligible)


def effect_fields(counts):
    fields = {}
    for name, after, before in EFFECTS:
        delta = counts[after] - counts[before]
        for metric, row in zip(METRICS, delta, strict=True):
            fields[f"{name}_{metric}_observed"] = int(row[0])
            fields[f"{name}_{metric}_mean"] = float(row[1:].mean())
    return fields


def paired_fields(counts):
    fields = {}
    for direction, baseline, threshold, answer, both in DIRECTIONS:
        delta = counts[[threshold, answer, both]] - counts[baseline]
        threshold_ok, answer_ok, both_ok = (delta[:, 0] > 0) & (delta[:, 1] <= 0)
        for action, ok in (("threshold_only", threshold_ok), ("answer_only", answer_ok),
                           ("both", both_ok), ("threshold_and_both", threshold_ok & both_ok),
                           ("answer_and_both", answer_ok & both_ok)):
            fields[f"{direction}_{action}_observed"] = int(ok[0])
            fields[f"{direction}_{action}_n"] = int(ok[1:].sum())
    return fields


def summary(d, case, names, products, counts, eligible):
    combined = counts.sum(axis=(0, 1), dtype=np.int32)
    base = dict(dataset=d, case=case["case"], group=case["group"], g=names[0], w=names[1])
    library = dict(base, draws=counts.shape[-1] - 1)
    for combo, per_metric in zip(COMBOS, combined, strict=True):
        for metric, row in zip(METRICS, per_metric, strict=True):
            library[f"{combo.lower()}_{metric}_observed"] = int(row[0])
    library.update(effect_fields(combined))
    library.update(paired_fields(combined))
    rows = []
    for j, product in enumerate(products):
        for s, status in enumerate(ASSIGNMENTS):
            row = dict(base, product=product, assignment=status)
            row.update({f"eligible_{k}": int(n) for k, n in zip(METRICS, eligible[j, s], strict=True)})
            row.update(effect_fields(counts[j, s]))
            rows.append(row)
    return library, rows


def persist(path, data, verify):
    """Publish once atomically, and compare the bytes on repeat runs and verification."""
    expected = sha(data)
    if not verify and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
            temp.write(data)
            temp.flush()
            os.fchmod(temp.fileno(), 0o400)
            try:
                os.link(temp.name, path)
            except FileExistsError:
                pass
    require(path.is_file() and hashfile(path) == expected, "transfer artifact " + str(path))
    return expected


def shard(bounds):
    d, test, inv, indices, pairs, cuts, signed, changed, dest, verify = WORK
    a, b = bounds
    archive_cuts, archive_counts, archive_n = [], [], []
    library_rows, product_rows = [], []
    for i in range(a, b):
        columns = inv.pairs[indices[i]]
        g, w = pairs[i]
        thresholds = cuts[[g, w]].transpose(1, 0, 2)
        expected = signed[[g, w]].transpose(1, 0, 2, 3)
        values, eligible = panel(test, columns, thresholds, expected, changed[i])
        archive_cuts.append(thresholds)
        archive_counts.append(values)
        archive_n.append(eligible)
        names = [test.arm_ids[j] for j in columns]
        row, breakdown = summary(d, inv.cases[indices[i]], names, test.products, values, eligible)
        library_rows.append(row)
        product_rows.extend(breakdown)
    stream = io.BytesIO()
    np.savez_compressed(stream, positions=indices[a:b], thresholds=np.stack(archive_cuts),
                        counts=np.stack(archive_counts), eligible=np.stack(archive_n))
    archive = persist(dest / f"{a:04}.npz", stream.getvalue(), verify)
    print("transfer", d, a, b, flush=True)
    return a, archive, library_rows, product_rows


def run_dataset(d, stamp, spec, inv, indices, raw, out, workers, verify):
    global WORK
    cal, test, _, nominal, _ = st.data(d, spec, False)
    del cal
    original = st.cohort(d, "test")[1]
    axis = choices.masks.ORDER.index(("test", d))
    left, right = inv.bounds[axis:axis + 2]
    require(right - left == len(original) and inv.order["test-" + d] == keyset(original),
            "signed mask test order " + d)
    order = id_order(original, test.samples)
    changed = inv.changed[indices, left:right][:, order]
    used, inverse = np.unique(inv.pairs[indices], return_inverse=True)
    cuts, signed, source = signed_counts(d, stamp, spec, test.products, nominal, used)
    source["answers"] = hashfile(run_dir(st.cp.source(d)) / "accepted.json")
    source["test_order"] = keyset(test.samples)
    dest = raw / d
    WORK = d, test, inv, indices, inverse.reshape(-1, 2), cuts, signed, changed, dest, verify
    blocks = st.s.rs.pieces(len(indices), WIDTH)
    library, products, archives = [], [], {}
    try:
        with mp.get_context("fork").Pool(workers) as pool:
            for a, archive, rows, detail in pool.imap(shard, blocks):
                archives[f"{a:04}.npz"] = archive
                library.extend(rows)
                products.extend(detail)
    finally:
        WORK = None
    require([r["case"] for r in library] == [inv.cases[i]["case"] for i in indices]
            and len(products) == len(library) * len(test.products) * len(ASSIGNMENTS)
            and len(archives) == len(blocks), "transfer coverage")
    tables = {}
    for kind, rows in (("library", library), ("products", products)):
        path = out / f"{d}-{kind}.csv"
        tables[path.name] = dict(rows=len(rows), sha256=persist(path, tabulate(rows), verify))
    manifest = dict(stamp=stamp, dataset=d, sources=dict(inv.sources, **source),
                    code=hashfile(__file__), products=list(test.products), combos=COMBOS,
                    assignments=ASSIGNMENTS, metrics=METRICS, seed=st.SEED, resamples=st.REPS,
                    cases=[r["case"] for r in library], shards=archives, tables=tables,
                    arrays=dict(positions=["zero_based_p28_location"],
                                thresholds=["position", "product", "G_or_W", "draw"],
                                counts=["position", "product", "assignment", "combo", "metric", "draw"],
                                eligible=["position", "product", "assignment", "metric"]))
    key = persist(dest / "accepted.json", encode(dict(spec=manifest, sha256=digest(manifest)))
                  + b"\n", verify)
    print("transfer verified" if verify else "transfer accepted", d, len(indices), key, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    st.install()
    stamp, spec = st.check()
    inv = inventory(spec)
    indices = np.arange(len(inv.cases))
    for d in st.DS:
        run_dataset(d, stamp, spec, inv, indices, RAW, OUT, args.workers, args.verify)


if __name__ == "__main__":
    main()
