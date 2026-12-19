"""Replay the per-image routing on measured answers, calibrate, and score: the library behind
``e007.tables``.

Nothing here touches the labels during routing: every route reads only its own image's visual
signals and the two pick orders. Labels are used by the metrics only. Thresholds come from the
normal calibration images of the same product and configuration.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .common import ARMS, R, ROUTE_NAMES, log
from .select import divergence

CENTER = 0.435696935861624
LR, FO_, FR, FO2, B3, B5 = 0, 1, 2, 3, 4, 5  # X_RO_2_LR, X_RO_2_FO, X_OO_8_FR, X_OO_8_FO, A5_side_3, A5_side_5
SIGNALS = ("pkb", "tm", "ms", "pkb_w", "tm_w", "ms_w", "cp31", "cp31_plain")
REFERENCE_BUDGET = 192  # the 672 x 672 budget that every carried position and count refers to
A5_PHYSICAL_CELLS = 1296  # from here on 3 * sqrt(N / 576) rounds to 5: the 3x3 window grows to 5x5
VARIANT_LABEL = {
    "default": "默认搬法",
    "prefix_plain": "前缀位置和换格数照搬 192 步时的数值",
    "cp_plain": "CP31 的前 48 格和前 192 格照搬",
    "prefix_and_cp_plain": "前缀、换格数和 CP31 都照搬",
    "wide_peaks": "风险的 v1、v2、v3 改取前 round(k·N/576) 格",
    "physical_a5": "背景支的 A5 窗按物理范围放大（N ≥ 1296 时取 5×5）",
}

# low: ('ms', gate) -> X_RO_2_FO where the signal reaches the gate; ('cp', gate) -> X_RO_2_LR where
# CP31 reaches the gate; 'LR' -> always X_RO_2_LR. swap: (k, h, 'ge'|'lt') -> X_OO_8_FO when
# x(k) >= h (or < h). u and t are the concentration and risk gates.
ROUTES = {
    "P61_160510": dict(signal="pkb", t=1.255, u=CENTER, low=("ms", 0.75), swap=(178, 4, "ge")),
    "P61_160690": dict(signal="pkb", t=1.26, u=CENTER, low=("ms", 0.75), swap=(178, 4, "ge")),
    "P61_36231": dict(signal="pkb", t=1.255, u=CENTER, low="LR", swap=(41, 1, "lt")),
    "P61_36096": dict(signal="pkb", t=1.24, u=CENTER, low="LR", swap=(41, 1, "lt")),
    # The two P58 low gates are the midpoints of the archived E006 intervals (t_open, t_closed].
    "P58_95916": dict(signal="tm", t=1.32, u=CENTER, low=("cp", 0.5 * (0.4331963421505856 + 0.43320692891178414)),
                      swap=(180, 4, "ge")),
    "P58_15776": dict(signal="tm", t=1.32, u=CENTER, low=("cp", 0.5 * (0.4340168534038154 + 0.43402740099836734)),
                      swap=None),
    "P53_72463": dict(signal="tm", t=1.32, u=CENTER, low=("cp", CENTER), swap=None),
}
assert set(ROUTES) == set(ROUTE_NAMES)
# (prefix positions and swap counts, CP31 pair, risk peaks, background window)
VARIANTS = {
    "default": ("scaled", "scaled", "", "3"),
    "prefix_plain": ("plain", "scaled", "", "3"),
    "cp_plain": ("scaled", "plain", "", "3"),
    "prefix_and_cp_plain": ("plain", "plain", "", "3"),
    "wide_peaks": ("scaled", "scaled", "_w", "3"),
    "physical_a5": ("scaled", "scaled", "", "physical"),
}
VARIANTS_USED = tuple(VARIANTS)
BRANCH = {LR: "L_LR", FO_: "L_FO", FR: "U_FR", FO2: "U_FO", B3: "B_A5_3", B5: "B_A5_5"}


class Split:
    """One cohort in a fixed image order. ``group`` is the shared source unit of each image
    (several images of one object stay together in a draw); it defaults to the image itself."""

    def __init__(self, ids, cat, gold, micro, scores, sig, div, cells, keep, group=None):
        self.ids, self.cat, self.gold, self.micro = ids, cat, gold, micro
        self.scores, self.sig, self.div = scores, sig, div
        self.cells, self.keep = cells, keep
        self.group = np.array([str(g) for g in group]) if group is not None else np.array([str(i) for i in ids])
        assert len(self.group) == len(ids) and len(cat) == len(ids) and len(scores) == len(ids)
        self.products = sorted(set(cat.tolist()))
        self.index = {c: np.flatnonzero(cat == c) for c in self.products}
        self.label = np.where(gold == 0, 0, np.where(micro, 1, 2)).astype(np.int8)

    def x_at(self, k):
        """x(k) for every image; k is a per-image array of prefix lengths (1-based)."""
        assert all(1 <= int(k[i]) <= len(self.div[i]) for i in range(len(k))), "prefix beyond the budget"
        return np.array([self.div[i][int(k[i]) - 1] for i in range(len(k))], dtype=np.int64)


def carried(value, keep, mode):
    """A position or count defined on a 192-pick budget, carried to each image's budget."""
    keep = np.asarray(keep)
    if mode == "plain":
        return np.minimum(value, keep)
    return np.maximum(1, (value * keep + REFERENCE_BUDGET // 2) // REFERENCE_BUDGET)


def route(split, spec, variant="default"):
    """The arm index every image takes under one route and one way of carrying its quantities."""
    prefix, cp, risk, window = VARIANTS[variant]
    z = split.sig[:, SIGNALS.index(spec["signal"] + risk)]
    conc = split.sig[:, SIGNALS.index("cp31" if cp == "scaled" else "cp31_plain")]
    low = z < spec["t"]
    concentrated = conc >= spec["u"]
    if spec["swap"]:
        k0, h0, direction = spec["swap"]
        x = split.x_at(carried(k0, split.keep, prefix))
        choose = x >= carried(h0, split.keep, prefix) if direction == "ge" else x < carried(h0, split.keep, prefix)
        upper = np.where(choose, FO2, FR)
    else:
        upper = np.full(len(low), FR, dtype=np.int64)
    if spec["low"] == "LR":
        lower = np.full(len(low), LR, dtype=np.int64)
    else:
        cue, gate = spec["low"]
        use = split.sig[:, SIGNALS.index("cp31" if cue == "cp" else cue)] >= gate
        lower = np.where(use, FO_ if cue == "ms" else LR, LR if cue == "ms" else FO_)
    if window == "physical":
        background = np.where(split.cells >= A5_PHYSICAL_CELLS, B5, B3)
    else:
        background = np.full(len(low), B3, dtype=np.int64)
    return np.where(low, lower, np.where(concentrated, upper, background))


def metrics(cal, test, columns, cal_columns):
    """Per configuration: product-wise calibration and test readings, then pooled counts and
    product-macro AUROC/AP. ``columns`` (test rows) and ``cal_columns`` (calibration rows) hold
    the arm index each image uses under each configuration."""
    assert columns.shape[1] == cal_columns.shape[1] and len(cal_columns) == len(cal.ids) and len(columns) == len(test.ids)
    from .metrics import average_precision_score, roc_auc_score
    width = columns.shape[1]
    out = dict(micro=np.zeros(width, int), fp=np.zeros(width, int), tp=np.zeros(width, int),
               auroc=np.zeros(width), ap=np.zeros(width), cuts={}, cal_n={}, test_n={},
               micro_n=int((test.label == 1).sum()), normal_n=int((test.label == 0).sum()),
               positive_n=int((test.label > 0).sum()))
    per_product = []
    for product in test.products:
        ti, ci = test.index[product], cal.index[product]
        n = len(ci)
        rank = (95 * n + 99) // 100
        cuts = np.empty(width)
        hit = np.zeros((len(ti), width), dtype=bool)
        for j in range(width):
            score = cal.scores[ci, cal_columns[ci, j]]
            cuts[j] = float(np.partition(score, rank - 1)[rank - 1])
            hit[:, j] = test.scores[ti, columns[ti, j]] > cuts[j]
        label = test.label[ti]
        micro, normal, positive = label == 1, label == 0, label > 0
        auroc = np.array([roc_auc_score(positive, test.scores[ti, columns[ti, j]]) for j in range(width)])
        ap = np.array([average_precision_score(positive, test.scores[ti, columns[ti, j]]) for j in range(width)])
        out["micro"] += (hit & micro[:, None]).sum(0)
        out["fp"] += (hit & normal[:, None]).sum(0)
        out["tp"] += (hit & positive[:, None]).sum(0)
        out["auroc"] += auroc / len(test.products)
        out["ap"] += ap / len(test.products)
        out["cuts"][product], out["cal_n"][product], out["test_n"][product] = cuts, n, len(ti)
        per_product.append(dict(product=product, hit=hit, micro=int(micro.sum()), normal=int(normal.sum()),
                                positive=int(positive.sum()), auroc=auroc, ap=ap))
    return out, per_product


def evaluate(cal, test, variants=VARIANTS_USED):
    """Every fixed arm followed by every route under each variant. Returns the configuration
    names, the arm index tables of the test and calibration rows, the readings, the per-product
    readings, the branch decision of every route variant on the test rows, and the calibration
    column table."""
    test_columns = [np.tile(np.arange(len(ARMS)), (len(test.ids), 1))]
    cal_columns = [np.tile(np.arange(len(ARMS)), (len(cal.ids), 1))]
    names, actions = list(ARMS), {}
    for name in ROUTE_NAMES:
        for variant in variants:
            actions[f"{name}@{variant}"] = route(test, ROUTES[name], variant)
            test_columns.append(actions[f"{name}@{variant}"][:, None])
            cal_columns.append(route(cal, ROUTES[name], variant)[:, None])
            names.append(f"{name}@{variant}" if variant != "default" else name)
    columns, cal_col = np.concatenate(test_columns, axis=1), np.concatenate(cal_columns, axis=1)
    result, per_product = metrics(cal, test, columns, cal_col)
    return names, columns, result, per_product, actions, cal_col


def load_ref672(ds):
    """The 672 x 672 answers and signals of E006, packed by ``e007.ref672``."""
    from .data import Dataset
    data = Dataset(ds)
    out = {}
    for phase in ("cal", "test"):
        z = np.load(R / "ref672" / f"{ds}-{phase}.npz", allow_pickle=False)
        rows = getattr(data, phase)
        assert list(z["ids"]) == [s["id"] for s in rows], "672 reference order"
        fr, fo = z["X_OO_8_FR"], z["X_OO_8_FO"]
        div = [divergence(fr[i].astype(np.int64), fo[i].astype(np.int64)) for i in range(len(fr))]
        out[phase] = Split(z["ids"], z["category"], np.array([bool(s["gold"]) for s in rows]),
                           np.array([bool(s.get("micro", False)) for s in rows]), z["scores"].astype(np.float64),
                           z["signals"].astype(np.float64), div, z["cells"], z["keep"],
                           group=[s["group_id"] for s in rows])
    return out


def load_native(ds):
    """The E007 answers and signals, in the manifest order of every measured image."""
    from .data import Dataset
    data = Dataset(ds)
    out = {}
    for phase in ("cal", "test"):
        rows = getattr(data, phase)
        position = {s["id"]: i for i, s in enumerate(rows)}
        scores = np.full((len(rows), len(ARMS)), np.nan)
        sig = np.full((len(rows), len(SIGNALS)), np.nan)
        div, cells, keep = [None] * len(rows), np.zeros(len(rows), int), np.zeros(len(rows), int)
        for path in sorted((R / "out" / ds).glob(f"*/{phase}/*.jsonl")):
            if not (R / "queue/done" / (path.name[:-6] + ".json")).exists():
                continue  # a shard whose completion record is not published yet
            orders = np.load(path.with_suffix(".npz"), allow_pickle=False)
            lines = path.read_text().splitlines()
            assert len(lines) == len(orders["ids"]), "record/order alignment"
            for i, line in enumerate(lines):
                rec = json.loads(line)
                assert rec["id"] == str(orders["ids"][i]), "record/order alignment"
                j = position[rec["id"]]
                assert np.isnan(sig[j, 0]), "duplicate image"
                scores[j] = [rec["yes"][a] - rec["no"][a] for a in ARMS]
                sig[j] = [rec["sig"][k] for k in SIGNALS]
                div[j] = divergence(orders["X_OO_8_FR"][i].astype(np.int64), orders["X_OO_8_FO"][i].astype(np.int64))
                cells[j], keep[j] = rec["n"], rec["k"]
        have = np.flatnonzero(~np.isnan(sig[:, 0]))
        if len(have) != len(rows):
            log(f"native {ds} {phase}: {len(rows) - len(have)} of {len(rows)} images are not measured yet")
        out[phase] = Split(np.array([rows[j]["id"] for j in have]), np.array([rows[j]["category"] for j in have]),
                           np.array([bool(rows[j]["gold"]) for j in have]),
                           np.array([bool(rows[j].get("micro", False)) for j in have]),
                           scores[have], sig[have], [div[j] for j in have], cells[have], keep[have],
                           group=[rows[j]["group_id"] for j in have])
    return out


PREFIX_POSITIONS = (41, 178, 180)  # the 192-step prefix positions the routes read


def prefix_values(div, keep):
    """x(k) at the prefix positions the routes read: carried to this image's budget, and plain."""
    return {key: int(div[position - 1]) for k0 in PREFIX_POSITIONS
            for key, position in ((f"x{k0}", int(carried(k0, keep, "scaled"))), (f"x{k0}_plain", k0))}


def per_image_rows(ds, data):
    """Per-image scores (Yes minus No), signals, the prefix positions the routes read and the
    default route decision of every route."""
    out = []
    for phase, split in data.items():
        decisions = {name: route(split, ROUTES[name]) for name in ROUTE_NAMES}
        for i, sid in enumerate(split.ids):
            out.append(dict(dataset=ds, split=phase, id=sid, group_id=split.group[i], category=split.cat[i],
                            gold=int(split.gold[i]), micro=int(split.micro[i]),
                            visual_rows=int(split.cells[i]), kept_rows=int(split.keep[i]),
                            **{f"s_{n}": float(split.scores[i, j]) for j, n in enumerate(ARMS)},
                            **{f"sig_{k}": float(split.sig[i, c]) for c, k in enumerate(SIGNALS)},
                            **prefix_values(split.div[i], int(split.keep[i])),
                            **{f"route_{n}": ARMS[int(decisions[n][i])] for n in ROUTE_NAMES}))
    return out


class Prefix:
    """The divergence prefix of one image as far as ``scores_<dataset>.csv`` keeps it: x(k) at
    the 1-based positions the routes read, indexed like the full array. Any other position is
    a KeyError, not a wrong number."""

    def __init__(self, row, keep):
        self.keep = keep
        self.values = {int(carried(k0, keep, "scaled")) - 1: int(row[f"x{k0}"]) for k0 in PREFIX_POSITIONS}
        self.values.update({k0 - 1: int(row[f"x{k0}_plain"]) for k0 in PREFIX_POSITIONS})

    def __len__(self):
        return self.keep

    def __getitem__(self, index):
        return self.values[index]


def load_scores(ds, folder):
    """The measured splits rebuilt from ``scores_<ds>.csv``: every number of the native tables
    can be replayed from the repository alone once the run tree is gone."""
    with (Path(folder) / f"scores_{ds}.csv").open(newline="", encoding="utf-8") as fp:
        rows = [row for row in csv.DictReader(fp) if row["dataset"] == ds]
    out = {}
    for phase in ("cal", "test"):
        mine = [row for row in rows if row["split"] == phase]
        assert len({row["id"] for row in mine}) == len(mine), "duplicate image"
        out[phase] = Split(
            np.array([row["id"] for row in mine]), np.array([row["category"] for row in mine]),
            np.array([bool(int(row["gold"])) for row in mine]), np.array([bool(int(row["micro"])) for row in mine]),
            np.array([[float(row[f"s_{n}"]) for n in ARMS] for row in mine]),
            np.array([[float(row[f"sig_{k}"]) for k in SIGNALS] for row in mine]),
            [Prefix(row, int(row["kept_rows"])) for row in mine], np.array([int(row["visual_rows"]) for row in mine]),
            np.array([int(row["kept_rows"]) for row in mine]), group=[row["group_id"] for row in mine])
    return out


def write_csv(path, rows):
    """CSV with the union of the keys, in the order of their first appearance."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grid_rows_for(ds, product, test, cal):
    """Actual grid of one product: original size, aligned size, visual rows, kept rows."""
    from .data import Dataset, cells
    ti, ci = test.index[product], cal.index[product]
    assert len(set(test.cells[ti].tolist())) == 1 and len(set(test.keep[ti].tolist())) == 1, "product grid"
    assert int(test.cells[ti[0]]) == int(cal.cells[ci[0]]), "calibration and test grids differ"
    size = Dataset(ds).size[product]
    height, width = cells(size)
    return [dict(dataset=ds, product=product, original_width=size[0], original_height=size[1],
                 aligned_width=width * 28, aligned_height=height * 28, grid_rows=height, grid_columns=width,
                 visual_rows=int(test.cells[ti[0]]), kept_rows=int(test.keep[ti[0]]),
                 kept_fraction=round(int(test.keep[ti[0]]) / int(test.cells[ti[0]]), 5),
                 ref672_visual_rows=576, ref672_kept_rows=192, calibration_images=len(ci), test_images=len(ti))]
