"""Index archived E002 development measurements, with no model or Run access.

All rates are fractions. The original 10% two-window endpoint and 1% hotspot
are fixed. A row is a recorded readout, possibly a control or ablation. There
is no deployment ranking. Repeated studies and timing blocks are not replications.
"""

import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


_ROOT = Path(__file__).resolve().parents[1] / "results"
_POST = ("postmap", "regrid")
_REFERENCE_VIEWS = {"P2b_controls": "main", "P2b_ref2": "ref2", "P2b_ref3": "ref3", "P2b_M": "M"}
_STUDIES = ("P2b", "extension", "frequency", "mechanism", "sifting", "binding",
            "dispersion", "redistribution", "harmonics", *_POST, *_REFERENCE_VIEWS)
_DIRECT = ("frequency", "mechanism", "sifting", "binding", "redistribution", "harmonics")
_CONTROLS = {"Q19", "Q06", "K16Near", "K4Near"}
_CLASSES = {"a2": ("fabric", "rice", "sheet_metal", "vial"),
            "real": ("bottle_cap", "mint", "usb_adaptor")}
_METRICS = ("coverage", "miss", "ap", "gated_coverage", "false_open", "iauroc",
            "first", "actual", "gated_actual", "tiny_open")
_COUNTS = ("images_available", "tiny_images_scored", "tiny_groups_scored",
           "tiny_regions_scored", "empty_images")
_COSTS = ("p50_ms", "p95_ms", "peak_bytes", "samples", "calls", "precompute_ms")
_ORIGINAL = {
    f"{family}{i:02d}": name
    for family, names in (
        ("Q", "梯度 曲率 局部离差 高斯残差 差分高斯 色度偏离 同态滤波 固定Fourier频带 局部DCT "
              "Haar PHOT简化 谱残差 单演相位 方向纹理 跨窗谱峭度 保护环CFAR 局部RX 低秩背景 "
              "非局部图残差 周期预测 点状极性 双环对比 线状累积 重采样残差"),
        ("R", "直接差 配准差 光度校正差 局部谱减 方向分布差 正常块匹配 局部容错差 结构相似性"),
    )
    for i, name in enumerate(names.split(), 1)
}


def _paths(study):
    if study in _REFERENCE_VIEWS:
        names = dict(main="macro_metrics.csv.gz", classes="class_metrics.csv.gz")
        if study == "P2b_controls":
            names["timing"] = "timing.csv.gz"
        return {k: _ROOT / "P2b/tables" / name for k, name in names.items()}
    if study == "P2b":
        names = dict(main="base.csv", classes="by-class.csv", timing="tables/timing.csv.gz")
    else:
        names = dict(main="main.csv", classes="tables/class_metrics.csv.gz")
        if study not in _POST:
            names["timing"] = "timing.csv"
        if study in _DIRECT:
            names["controls"] = "contrasts.csv"
    return {k: _ROOT / study / name for k, name in names.items()}


SOURCES = [path for study in _STUDIES for path in _paths(study).values()]


def _read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _number(value):
    if value in (None, ""):
        return None
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"nonfinite measurement {value}")
    return x


def _measure(row):
    return {**{k: _number(row[k]) for k in _METRICS},
            **{k: int(row[k]) for k in _COUNTS}}


def _key(row):
    return row["arm"], row["method"]


def _identity(study, row):
    arm, method = _key(row)
    family = row["family"]
    ref = row.get("ref", "main")
    n = {"Q": 0, "R": 1, "K4": 4, "K16": 16, "postmap": 1, "regrid": 1}[family]
    query = "RGB"
    if study in _POST:
        query = "E001_block16"
        if study == "regrid" and method not in ("Raw", "Smooth", "Sharpen"):
            query += "+RGB"
    small = study in ("extension", *_POST)
    gpu39 = study in ("redistribution", "harmonics")
    return dict(study=study, cohort="P2b_first8" if small else "P2b_full",
                host="gpu39" if gpu39 else "gpu41", device="RTX2080Ti" if gpu39 else "RTX3090",
                arm=arm, method=method, original_label=_ORIGINAL.get(method),
                ref=ref, family=family, role=row["role"], query=query, normal_refs=n,
                reference_arm="M" if study in _POST or study == "P2b_M" else arm if n else None,
                area_pct=10, hotspot_pct=1)


def _classes(path, main, study):
    by_method = defaultdict(dict)
    for r in _read(path):
        if "area" in r and (float(r["area"]), float(r["hot"])) != (10, 1):
            continue
        key = _key(r)
        if study in _REFERENCE_VIEWS and (r["ref"] != _REFERENCE_VIEWS[study] or key not in main):
            continue
        if key not in main and key[1] in ("gt", "uniform", "random"):
            continue
        if key not in main or r.get("ref", "main") != main[key].get("ref", "main"):
            raise ValueError(f"{path} unexpected method/reference {key}")
        pair = r["db"], r["category"]
        if pair in by_method[key]:
            raise ValueError(f"{path} duplicate class {key} {pair}")
        by_method[key][pair] = _measure(r)
    return by_method


def _sensitivity(study, method, classes):
    expected = {(db, c) for db, cats in _CLASSES.items() for c in cats}
    if set(classes) != expected:
        raise ValueError(f"{study} class support mismatch for {method['method']}")
    result = {}
    for metric in ("coverage", "miss"):
        dbs = {db: mean(classes[db, c][metric] for c in cats) for db, cats in _CLASSES.items()}
        if not math.isclose(mean(dbs.values()), method[metric], abs_tol=1e-9):
            raise ValueError(f"{study} macro {metric} mismatch for {method['method']}")
        for db, value in dbs.items():
            result[f"{db}_{metric}"] = value
        a2 = mean(classes["a2", c][metric] for c in _CLASSES["a2"] if c != "vial")
        result[f"without_vial_{metric}"] = (a2 + dbs["real"]) / 2
    return result


def _timings(study, path, main):
    records = defaultdict(list)
    seen = set()
    for r in _read(path):
        key = _key(r)
        platform = r["platform"]
        if study in ("P2b", "P2b_controls"):
            if (r["db"], r["category"], r["ref"]) != ("all", "all", "main"):
                continue
            # The original timing file pools 32 base methods and 23 controls.
            if (r["method"] in _ORIGINAL) != (study == "P2b"):
                continue
            block, gpu = "P2b", platform.rsplit("/", 1)[-1]
            r["calls"] = r["repeats"]
        else:
            # Timing family denotes a scheduling block, distinct from input permissions.
            block, gpu = r["family"], r["gpu"]
        if key not in main or (key, block) in seen:
            raise ValueError(f"{path} unmatched or repeated timing {key} {block}")
        seen.add((key, block))
        costs = {k: _number(r.get(k)) for k in _COSTS}
        if study == "P2b":
            for k in ("p50_ms", "p95_ms"):
                if not math.isclose(costs[k], float(main[key][k]), abs_tol=1e-7):
                    raise ValueError(f"{path} pooled timing mismatch {key} {k}")
        records[key].append(dict(timing_block=block, platform=platform, gpu=gpu, **costs))
    return records


def _direct(path, main, identity):
    """Retain source deltas (also miss, false_open, gated_coverage) and support flags."""
    for r in _read(path):
        if r["control"] not in _CONTROLS:
            continue
        for method, mean in ((r["method"], "candidate_mean"), (r["control"], "opponent_mean")):
            source = main[r["arm"], method]
            if not math.isclose(float(r[mean]), float(source["coverage"]), abs_tol=1e-9):
                raise ValueError(f"{path} comparison support mismatch {method}")
        cols = ("candidate_mean", "opponent_mean", "delta", "ci_low", "ci_high",
                "miss", "miss_lo", "miss_hi", "first", "region_miss", "gated_coverage",
                "gated_coverage_lo", "gated_coverage_hi", "gated_actual", "false_open",
                "false_open_lo", "false_open_hi", "tiny_open", "a2", "a2_miss", "a2_gated",
                "real", "real_miss", "real_gated", "without_vial", "worst_omission")
        counts = ("paired_groups", "group_increased", "group_decreased", "change_groups",
                  "group_tied", "bootstrap_valid", "better_classes", "worse_classes")
        flags = ("interval_positive", "both_positive", "miss_not_higher", "fixed_support",
                 "gated_conditions", "gated_support", "focal")
        yield {**identity[_key(r)], "control": r["control"], "status": r["status"],
               "omitted_at_min": r["omitted_at_min"],
               **{k: _number(r[k]) for k in cols}, **{k: int(r[k]) for k in counts},
               **{k: {"True": True, "False": False}[r[k]] for k in flags}}


def _study(study, tables):
    paths = _paths(study)
    main = {}
    for r in _read(paths["main"]):
        if study in _REFERENCE_VIEWS:
            if (r["db"], r["ref"], float(r["area"]), float(r["hot"])) != (
                    "equal-db", _REFERENCE_VIEWS[study], 10, 1):
                continue
            if r["method"] in ("gt", "uniform", "random"):
                continue
            if study == "P2b_controls" and r["method"] in _ORIGINAL:
                continue
            if r["method"].split("_")[0] not in _ORIGINAL:
                raise ValueError(f"unknown P2b control {r['method']}")
            r.update(family=r["method"][0], role="auxiliary" if study=="P2b_controls" else "reference")
        if r["family"] == "geometry":
            continue
        if _key(r) in main:
            raise ValueError(f"{study} duplicate main row {_key(r)}")
        main[_key(r)] = r
    methods = {method for _, method in main}
    arms = "LHN" if study == "P2b_M" else "LMHN"
    if not methods or set(main) != {(arm, m) for arm in arms for m in methods}:
        raise ValueError(f"{study} incomplete four-arm matrix")
    if study == "P2b" and methods != set(_ORIGINAL):
        raise ValueError("P2b original panel mismatch")
    identity = {key: _identity(study, row) for key, row in main.items()}
    if study in _REFERENCE_VIEWS:
        refs = {m for m in _ORIGINAL if m.startswith("R")}
        if not (len(methods)==50 if study=="P2b_controls" else methods==refs):
            raise ValueError(f"{study} unexpected panel")
    classes = _classes(paths["classes"], main, study)
    timing = _timings(study, paths["timing"], main) if "timing" in paths else {}
    if study=="P2b_controls" and len(timing)!=4*23:
        raise ValueError("incomplete pooled P2b control timings")
    blank = dict.fromkeys(("timing_block", "platform", "gpu", *_COSTS))
    for key, raw in main.items():
        info, measured = identity[key], _measure(raw)
        split = _sensitivity(study, {**info, **measured}, classes[key])
        times = timing.get(key, [])
        if study == "P2b" and len(times) != 1:
            raise ValueError(f"missing original timing {key}")
        tables["atlas"].append({**info, **measured, **split, "timing_rows": len(times),
                                **(times[0] if len(times) == 1 else blank)})
        for (db, category), observed in sorted(classes[key].items()):
            tables["atlas_class"].append({**info, "db": db, "category": category, **observed})
        tables["atlas_timing"].extend({**info, **t} for t in times)
    if "controls" in paths:
        tables["atlas_controls"].extend(_direct(paths["controls"], main, identity))


def build() -> "dict[str, list[dict]]":
    """Keep each study separate, including partial development panels and frozen-model grids.

    Ignore geometry rows, including GT. The two model studies have no comparable query
    timing here. Multiple timing blocks leave summary costs blank. The full blocks,
    including hybrid runs, remain available for matched inspection in atlas_timing.
    """
    tables = {k: [] for k in ("atlas", "atlas_class", "atlas_timing", "atlas_controls")}
    for study in _STUDIES:
        _study(study, tables)
    return tables
