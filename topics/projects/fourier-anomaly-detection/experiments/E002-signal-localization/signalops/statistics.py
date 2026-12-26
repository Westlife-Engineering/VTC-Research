"""Score panels and freeze E002 comparisons after sealed scores join ground truth."""

import argparse
from collections import defaultdict
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pandas as pd


ARMS = ("L", "M", "H", "N")
FAMILIES = {
    "Q": ([f"Q{index:02}" for index in range(8, 16)] + ["Q20"], ["Q01", "Q03", "Q04"]),
    "R": (["R04", "R05"], ["R01", "R02"]),
}
STRATA = ("normal", "tiny", "other")
CLASS_KEYS = ("db", "category")
PANEL_KEYS = ("arm", "method", "ref", "area", "hot")
ROSTER_COLUMNS = ("db", "category", "group", "light", "kind", "stratum", "pixels", "regions")
SCORE_COLUMNS = (
    "coverage", "miss", "region_miss", "weighted", "first", "actual",
    "score", "threshold", "opened", "empty",
)
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 42
EPSILON = 1e-12
PRIMARY_PAIRS = frozenset((arm, family) for arm in ARMS for family in FAMILIES)


def write_csv(rows, path, columns=()):
    frame = pd.DataFrame(rows) if len(rows) else pd.DataFrame(columns=columns)
    frame.to_csv(path, index=False, encoding="utf-8")


def load_roster(path):
    roster = pd.read_csv(path, dtype={key: str for key in ("uid", "db", "category", "group", "light")})
    roster = roster.set_index("uid", verify_integrity=True)[list(ROSTER_COLUMNS)].sort_index()
    if roster.empty or roster.index.hasnans or roster[list(CLASS_KEYS) + ["group", "kind", "stratum"]].isna().any().any():
        raise ValueError("Roster must have unique UIDs and complete class, group and stratum identities")
    if set(roster["db"]) != {"a2", "real"}:
        raise ValueError("Roster must include both frozen libraries, a2 and real")
    if not set(roster["kind"]) <= set(STRATA) or not set(roster["stratum"]) <= set(STRATA):
        raise ValueError("Unknown kind/stratum in roster")
    strata = roster.groupby("group")[list(CLASS_KEYS) + ["stratum"]].nunique()
    if strata.gt(1).any().any():
        raise ValueError("Each independent group must belong to exactly one class and stratum")
    expected = roster["kind"].map(dict(zip(STRATA, range(len(STRATA))))).groupby(roster["group"]).max()
    supplied = roster.groupby("group")["stratum"].first()
    if not np.array_equal(supplied.map(dict(zip(STRATA, range(len(STRATA))))), expected):
        raise ValueError("Group stratum must be the maximum image kind")
    return roster


def load_panels(path, roster):
    images = pd.read_pickle(path)
    images = images.astype({"area": int, "hot": float})
    keys = [*PANEL_KEYS, "uid"]
    if images[keys].isna().any().any():
        raise ValueError("Missing panel identity")
    if images.duplicated(keys).any():
        raise ValueError("Repeated score record for a UID and panel")
    if not images["uid"].isin(roster.index).all():
        raise ValueError("Score contains UID outside frozen roster")
    if not set(images["arm"]) <= set(ARMS):
        raise ValueError("Unexpected input arm")
    text_fields = {key: "string" for key in ROSTER_COLUMNS if key not in ("pixels", "regions")}
    identities = images[["uid", *ROSTER_COLUMNS]].astype(text_fields).drop_duplicates().set_index("uid", verify_integrity=True)
    expected = roster.loc[identities.index].astype(text_fields)
    matches = identities.eq(expected).fillna(False) | (identities.isna() & expected.isna())
    if not matches.all().all():
        raise ValueError(f"Score disagrees with roster identity fields: {matches.columns[~matches.all()].tolist()}")
    panels = {}
    for key, frame in images.groupby(list(PANEL_KEYS), sort=True):
        panel = frame.set_index("uid")[list(SCORE_COLUMNS)].reindex(roster.index)
        invalid = panel[list(SCORE_COLUMNS)].isin([np.inf, -np.inf]).any().any()
        if invalid:
            raise ValueError(f"Nonfinite score in panel {key}")
        panel["available"] = panel["actual"].notna()
        panels[key] = panel
    return panels


def diagnostic_auc(scores, abnormal):
    """Empirical AUROC with half credit for tied pairs, plus exact denominators."""
    valid = scores.notna()
    scores = scores[valid]
    abnormal = abnormal[valid]
    positive = int(abnormal.sum())
    negative = len(scores) - positive
    if not positive or not negative:
        return np.nan, positive, negative
    positive_ranks = scores.rank(method="average")[abnormal].sum()
    wins = positive_ranks - positive * (positive + 1) / 2
    return wins / (positive * negative), positive, negative


def group_mean(values, groups):
    return values.groupby(groups, sort=True).mean().dropna()


def mean_for_groups(values, groups):
    return float(group_mean(values, groups).mean())


def gated_values(panel):
    opened = panel["opened"]
    return {
        "gated_coverage": panel["coverage"] * opened,
        "gated_actual": panel["actual"] * opened,
        "false_open": opened,
        "tiny_open": opened,
        "saved_windows": 2 * (1 - opened),
    }


def class_metrics(roster, panel, repetitions):
    tiny = roster["kind"].eq("tiny")
    normal = roster["kind"].eq("normal")
    abnormal = ~normal
    groups = roster["group"]
    available = panel["available"]
    gated = gated_values(panel)
    calibrated = panel["opened"].notna()
    auc, auc_abnormal, auc_normal = diagnostic_auc(panel["score"], abnormal)
    n_regions = roster.loc[tiny, "regions"]
    metrics = {
        "images_expected": len(roster), "images_available": int(available.sum()),
        "groups_expected": groups.nunique(), "groups_available": groups[available].nunique(),
        "tiny_images_expected": int(tiny.sum()), "tiny_images_scored": int((tiny & panel["coverage"].notna()).sum()),
        "tiny_groups_expected": groups[tiny].nunique(),
        "tiny_groups_scored": groups[tiny & panel["coverage"].notna()].nunique(),
        "tiny_regions_expected": int(roster.loc[tiny, "regions"].sum()),
        "tiny_regions_scored": int(roster.loc[tiny & panel["coverage"].notna(), "regions"].sum()),
        "tiny_pixels_expected": int(roster.loc[tiny, "pixels"].sum()),
        "abnormal_images_expected": int(abnormal.sum()),
        "abnormal_regions_expected": int(roster.loc[abnormal, "regions"].sum()),
        "normal_images_expected": int(normal.sum()), "normal_groups_expected": groups[normal].nunique(),
        "normal_images_calibrated": int((normal & calibrated).sum()),
        "normal_groups_calibrated": groups[normal & calibrated].nunique(),
        "tiny_images_calibrated": int((tiny & calibrated).sum()),
        "tiny_groups_calibrated": groups[tiny & calibrated].nunique(),
        "tiny_open_images": int((gated["tiny_open"].eq(1) & tiny).sum()),
        "false_open_images": int((gated["false_open"].eq(1) & normal).sum()),
        "windows_saved": int(gated["saved_windows"].sum()),
        "gated_images": int(calibrated.sum()), "empty_images": int(panel["empty"].sum()),
        "window_draws_per_image": repetitions,
        "tiny_complete_miss_draws": round(repetitions * panel.loc[tiny, "miss"].sum()),
        "tiny_image_draws_scored": repetitions * int(panel.loc[tiny, "miss"].count()),
        "tiny_regions_covered_50_draws": round(repetitions * (panel.loc[tiny, "coverage"] * n_regions).sum()),
        "tiny_regions_untouched_draws": round(repetitions * (panel.loc[tiny, "region_miss"] * n_regions).sum()),
        "tiny_region_draws_scored": repetitions * int(n_regions[panel.loc[tiny, "coverage"].notna()].sum()),
        "tiny_miss_images_scored": int((panel["miss"].notna() & tiny).sum()),
        "auc_abnormal_images": auc_abnormal, "auc_normal_images": auc_normal, "iauroc": auc,
    }
    subsets = {
        "coverage": tiny, "miss": tiny, "region_miss": tiny, "weighted": tiny, "first": tiny,
        "actual": available, "gated_coverage": tiny, "false_open": normal, "tiny_open": tiny,
        "gated_actual": available, "saved_windows": available,
    }
    for key, subset in subsets.items():
        source = gated[key] if key in gated else panel[key]
        metrics[key] = mean_for_groups(source[subset], groups[subset])
        if key in ("coverage", "miss", "region_miss", "weighted", "first"):
            metrics[f"abnormal_{key}"] = mean_for_groups(source[abnormal], groups[abnormal])
    metrics["region_touch"] = 1 - metrics["region_miss"]
    metrics["abnormal_region_touch"] = 1 - metrics["abnormal_region_miss"]
    return metrics


def bootstrap_class(table, rng):
    """Draw as many original groups as each stratum contains, reusing pairs."""
    totals = np.zeros(BOOTSTRAP_DRAWS)
    valid = np.zeros(BOOTSTRAP_DRAWS, dtype=np.int64)
    for stratum in STRATA:
        values = table.loc[table["stratum"].eq(stratum), "delta"].to_numpy()
        if not len(values) or np.isnan(values).all():
            continue
        # Chunk the resample axis so classes with many full-roster groups do not
        # allocate the product of all group IDs and all 2,000 replicates at once.
        chunk = max(1, min(BOOTSTRAP_DRAWS, 200_000 // len(values)))
        for start in range(0, BOOTSTRAP_DRAWS, chunk):
            stop = min(start + chunk, BOOTSTRAP_DRAWS)
            selected = values[rng.integers(len(values), size=(stop - start, len(values)))]
            totals[start:stop] += np.nansum(selected, axis=1)
            valid[start:stop] += np.isfinite(selected).sum(axis=1)
    return np.divide(totals, valid, where=valid > 0, out=np.full(BOOTSTRAP_DRAWS, np.nan))


def macro_class_means(values):
    """Class equal weight within each represented library, then library equal weight."""
    if not values:
        return np.nan
    by_db = defaultdict(list)
    for (db, _category), value in values.items():
        by_db[db].append(value)
    if set(by_db) != {"a2", "real"}:
        return np.nan
    return np.stack([np.stack(items).mean(axis=0) for items in by_db.values()]).mean(axis=0)


def n_change(values):
    return {
        "improved": int((values > EPSILON).sum()),
        "worsened": int((values < -EPSILON).sum()),
        "unchanged": int((np.abs(values) <= EPSILON).sum()),
    }


def paired_metric(roster, candidate, opponent, eligible, m=0, *, bootstrap=True):
    """Estimate candidate minus opponent, preserving the independently frozen roster."""
    columns = [*CLASS_KEYS, "group", "stratum"]
    shared = eligible & candidate.notna() & opponent.notna()
    table = roster[columns].copy()
    table["candidate"] = candidate.where(shared)
    table["opponent"] = opponent.where(shared)
    table["delta"] = table["candidate"] - table["opponent"]
    class_groups = [*CLASS_KEYS, "group", "stratum"]
    grouped = table.groupby(class_groups, sort=True)[["candidate", "opponent", "delta"]].mean().reset_index()
    class_values = {}
    group_counts = {}
    draws = {}
    candidate_values = {}
    opponent_values = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for key, groups in grouped.groupby(list(CLASS_KEYS), sort=True):
        n_groups = int(groups["delta"].count())
        if not n_groups:
            continue
        class_values[key] = float(groups["delta"].mean())
        candidate_values[key] = float(groups["candidate"].mean())
        opponent_values[key] = float(groups["opponent"].mean())
        if bootstrap:
            draws[key] = bootstrap_class(groups, rng)
        group_counts[key] = n_groups
    classes = {db: sum(key[0] == db for key in class_values) for db in ("a2", "real")}
    delta = float(macro_class_means(class_values))
    image_changes = n_change(table["delta"])
    group_changes = n_change(grouped["delta"])
    n_changed = group_changes["improved"] + group_changes["worsened"]
    iterations = np.asarray(macro_class_means(draws)).reshape(-1)
    iterations = iterations[np.isfinite(iterations)]
    complete = bool(shared.sum() == eligible.sum())
    mathematical_interval = len(iterations) > 1 and np.ptp(iterations) > EPSILON
    status = "eligible"
    if not complete:
        status = "missing-pairs"
    elif min(classes.values()) < 2:
        status = "too-few-classes"
    elif n_changed < 5:
        status = "too-few-change-groups"
    elif bootstrap and not mathematical_interval:
        status = "degenerate-bootstrap"
    confidence = status == "eligible" and bootstrap
    low, high = np.quantile(iterations, [0.025, 0.975]) if confidence else (np.nan, np.nan)
    if confidence and high - low <= EPSILON:
        confidence = False
        status = "degenerate-interval"
        low, high = np.nan, np.nan
    simultaneous_low, simultaneous_high = (
        np.quantile(iterations, [0.025 / m, 1 - 0.025 / m]) if confidence and m else (np.nan, np.nan)
    )
    if m and confidence and simultaneous_high - simultaneous_low <= EPSILON:
        simultaneous_low, simultaneous_high = np.nan, np.nan
        status = "degenerate-simultaneous-interval"
    sensitivity = []
    for key, count in group_counts.items():
        if count >= 5:
            continue
        dropped_delta = float(macro_class_means({target: val for target, val in class_values.items() if target != key}))
        sensitivity.append({
            "db": key[0], "category": key[1], "paired_groups": count,
            "full_delta": delta, "without_class_delta": dropped_delta,
            "reversal": bool((delta > EPSILON and dropped_delta < -EPSILON)
                             or (delta < -EPSILON and dropped_delta > EPSILON)),
        })
    summary = {
        "candidate_mean": float(macro_class_means(candidate_values)),
        "opponent_mean": float(macro_class_means(opponent_values)), "delta": delta,
        "expected_images": int(eligible.sum()), "paired_images": int(shared.sum()),
        "expected_groups": roster.loc[eligible, "group"].nunique(), "paired_groups": sum(group_counts.values()),
        "a2_classes": classes["a2"], "real_classes": classes["real"],
        "image_increased": image_changes["improved"], "image_decreased": image_changes["worsened"],
        "image_tied": image_changes["unchanged"], "group_increased": group_changes["improved"],
        "group_decreased": group_changes["worsened"], "group_tied": group_changes["unchanged"],
        "change_groups": n_changed, "bootstrap_valid": len(iterations), "ci_low": low, "ci_high": high,
        "bonferroni_m": m, "simultaneous_low": simultaneous_low, "simultaneous_high": simultaneous_high,
        "status": status, "unstable": any(row["reversal"] for row in sensitivity),
    }
    return summary, sensitivity


def metric_records(roster, panels, pixel):
    if not panels:
        return pd.DataFrame(columns=[*PANEL_KEYS, *CLASS_KEYS]), pd.DataFrame(columns=[*PANEL_KEYS, "db"])
    pixel_index = pixel.set_index([*CLASS_KEYS, "arm", "method", "ref"], verify_integrity=True)
    class_rows = []
    classes = list(roster.groupby(list(CLASS_KEYS), sort=True))
    for panel_key, panel in panels.items():
        arm, method, ref, area, hot = panel_key
        for (db, category), rows in classes:
            values = class_metrics(rows, panel.loc[rows.index], 20 if method == "random" else 1)
            values["ap"] = np.nan
            if area == 10 and hot == 1 and (db, category, arm, method, ref) in pixel_index.index:
                values["ap"] = pixel_index.at[(db, category, arm, method, ref), "ap"]
            values["ap_positive_pixels_expected"] = int(rows["pixels"].sum())
            class_rows.append({**dict(zip(PANEL_KEYS, panel_key)), "db": db, "category": category, **values})
    by_class = pd.DataFrame(class_rows)
    # Counts are pooled independently of means. Inferential support is established
    # separately for each pair against the full test roster.
    counts = by_class.select_dtypes(include="integer").columns.difference(["area", "window_draws_per_image"]).tolist()
    means = by_class.select_dtypes(include="floating").columns.difference(["hot"]).tolist()
    value_columns = [*counts, *means]
    by_db = by_class.groupby([*PANEL_KEYS, "db"], sort=True)
    db_counts = by_db[counts].sum()
    db_means = by_db[means].mean()
    db_support = by_db[means].count().add_suffix("_classes")
    pooled = db_counts.join(db_means).join(db_support)
    overall_counts = by_class.groupby(list(PANEL_KEYS), sort=True)[counts].sum()
    overall_means = db_means.groupby(level=list(PANEL_KEYS)).mean().where(
        db_means.groupby(level=list(PANEL_KEYS)).count().eq(2)
    )
    overall_support = by_class.groupby(list(PANEL_KEYS), sort=True)[means].count().add_suffix("_classes")
    overall = overall_counts.join(overall_means).join(overall_support).assign(db="equal-db").reset_index()
    macro = pd.concat([pooled.reset_index(), overall], ignore_index=True)[
        [*PANEL_KEYS, "db", *value_columns, *db_support.columns]
    ]
    return by_class, macro


def summarize_timing(timing):
    timing = timing.copy()
    if "platform" not in timing:
        timing["platform"] = "unspecified"
    if timing.empty:
        return pd.DataFrame(columns=["arm", "method", "ref", "platform", "samples", "repeats", "p50_ms", "p95_ms", "peak_bytes"]), {}
    valid = np.isfinite(timing["ms"]) & (timing["ms"] >= 0)
    finite = timing.loc[valid]
    by_platform = finite.groupby(["arm", "method", "ref", "platform"], sort=True)
    platform_rows = by_platform.agg(samples=("uid", "nunique"), repeats=("ms", "size"), p50_ms=("ms", "median"), peak_bytes=("peak_bytes", "max"))
    platform_rows["p95_ms"] = by_platform["ms"].quantile(.95)
    by_class = finite.groupby(["arm", "method", "ref", "platform", *CLASS_KEYS], sort=True)
    class_rows = by_class.agg(samples=("uid", "nunique"), repeats=("ms", "size"), p50_ms=("ms", "median"), peak_bytes=("peak_bytes", "max"))
    class_rows["p95_ms"] = by_class["ms"].quantile(.95)
    all_rows = platform_rows.reset_index().assign(db="all", category="all")
    summary = pd.concat([all_rows, class_rows.reset_index()], ignore_index=True)
    comparability = {}
    for key, frame in finite.groupby(["arm", "method", "ref"], sort=True):
        platform = frame["platform"].unique()
        counts = frame.groupby("uid")["ms"].size()
        if len(platform) == 1 and platform[0] != "unspecified" and counts.eq(4).all():
            comparability[key] = (platform[0], tuple(counts.index), float(frame["ms"].median()))
    return summary, comparability


def primary_key(arm, method, ref="main"):
    return arm, method, ref, 10, 1.0


def exact_rank_values(roster, panel):
    """Recover exact rational coverages before breaking ties on miss/latency.

    Base methods have one deterministic pair of windows per image. Tiny-image
    coverage denominators are component counts, and miss is an indicator.
    """
    rows = roster.loc[roster["kind"].eq("tiny"), ["db", "category", "group", "regions"]].join(
        panel[["coverage", "miss"]]
    ).dropna()
    def average(series):
        return sum(series, Fraction(0)) / len(series)
    def aggregate(column):
        groups = defaultdict(list)
        for db, category, group, regions, coverage, miss in rows.itertuples(index=False, name=None):
            value = coverage if column == "coverage" else miss
            x = Fraction(float(value)).limit_denominator(1_000_000)
            if abs(float(x)-value)>1e-12:
                raise ValueError("Could not recover image-level rational")
            groups[(db,category,group)].append(x)
        classes = defaultdict(list)
        for (db, category, _), items in groups.items():
            classes[db,category].append(average(items))
        databases = defaultdict(list)
        for (db, _), group_values in classes.items():
            databases[db].append(average(group_values))
        return average([average(items) for items in databases.values()])
    return {k+"_exact":str(aggregate(k)) for k in ("coverage","miss")}


def ordered_methods(rows, arm, timing, prefix):
    tied_by_quality = defaultdict(list)
    eligible = ("eligible", "descriptive-only")
    for row in rows:
        if row["status"] in eligible and pd.notna(row["coverage"]) and pd.notna(row["miss"]):
            cover=Fraction(row.get("coverage_exact",row["coverage"]))
            miss=Fraction(row.get("miss_exact",row["miss"]))
            tied_by_quality[(-cover, miss)].append(row)
    ordered = []
    for quality in sorted(tied_by_quality):
        tied = tied_by_quality[quality]
        stats = [timing.get((arm, row["method"], "main")) for row in tied]
        use_time = len(tied) > 1 and all(stats) and all(entry[:2] == stats[0][:2] for entry in stats)
        if use_time:
            tied.sort(key=lambda row: (timing[(arm, row["method"], "main")][2], row["method"]))
        else:
            tied.sort(key=lambda row: row["method"])
        for row in tied:
            row[f"{prefix}tiebreak"] = "same-platform-p50-then-id" if use_time else "id"
        ordered.extend(tied)
    for rank, row in enumerate(ordered, start=1):
        row[f"{prefix}rank"] = rank
    return ordered


def stage_rankings(stage, roster, classes, macro, catalog, timing, panels=None):
    rank_rows = []
    locked = []
    slots = []
    values = macro[macro["db"].eq("equal-db")].set_index(list(PANEL_KEYS), verify_integrity=True)
    class_values = classes.set_index(list(PANEL_KEYS), verify_integrity=False).sort_index()
    for arm in ARMS:
        for family, (candidates, opponents) in FAMILIES.items():
            rows = []
            for method in sorted(method for method in catalog["base"] if method.startswith(family)):
                key = primary_key(arm, method)
                if key not in values.index:
                    row = {"coverage": np.nan, "miss": np.nan, "status": "missing-panel"}
                else:
                    result = values.loc[key]
                    by_class = class_values.loc[[key]]
                    complete = (result["images_available"] == len(roster)
                                and result["tiny_images_scored"] == result["tiny_images_expected"]
                                and result["tiny_miss_images_scored"] == result["tiny_images_expected"])
                    comparable = (by_class[by_class["coverage"].notna()]
                                  .groupby("db")["category"].nunique().reindex(["a2", "real"], fill_value=0).ge(2).all())
                    status = "eligible" if comparable else "descriptive-only"
                    row = {key: result[key] for key in (
                        "coverage", "miss", "ap", "iauroc", "false_open", "images_available", "images_expected",
                        "tiny_images_scored", "tiny_images_expected", "tiny_groups_scored", "tiny_regions_scored",
                    )}
                    row["status"] = status if complete else "incomplete-roster"
                    if complete and panels is not None and key in panels and pd.notna(row["coverage"]):
                        row.update(exact_rank_values(roster,panels[key]))
                        for col in ("coverage","miss"):
                            assert abs(row[col]-float(Fraction(row[col+"_exact"])))<EPSILON
                role = "frequency" if method in candidates else "simple" if method in opponents else "full-ranking-only"
                rows.append({"arm": arm, "family": family, "method": method, "role": role, **row})
            ordered = ordered_methods(rows, arm, timing, "")
            frequency = ordered_methods([row for row in rows if row["role"] == "frequency"], arm, timing, "role_")
            simple = ordered_methods([row for row in rows if row["role"] == "simple"], arm, timing, "role_")
            best = ordered[0] if ordered else None
            candidate = frequency[0] if frequency else None
            opponent = simple[0] if simple else None
            for row in rows:
                row["coverage_delta_vs_simple"] = row["coverage"] - opponent["coverage"] if opponent else np.nan
                row["best_all_method"] = best["method"] if best else None
                row["coverage_gap_to_best_all"] = best["coverage"] - row["coverage"] if best else np.nan
                measured = timing.get((arm, row["method"], "main"))
                row["comparable_timing_platform"] = measured[0] if measured else None
                row["comparable_timing_p50_ms"] = measured[2] if measured else np.nan
            rank_rows.extend(sorted(rows, key=lambda row: (row.get("rank", len(rows) + 1), row["method"])))
            slot = {"arm": arm, "family": family, "status": "incomplete"}
            if candidate and opponent:
                comparable = candidate["status"] == opponent["status"] == "eligible"
                slot.update(candidate=candidate["method"], opponent=opponent["method"],
                            status="eligible" if comparable else "descriptive-only")
                if stage == "P2b" and comparable:
                    support = class_values.loc[[primary_key(arm, candidate["method"])]]
                    fields = ["db", "category", "tiny_images_scored", "tiny_groups_scored", "tiny_regions_scored"]
                    support = support.loc[support["tiny_images_scored"].gt(0), fields]
                    locked.append({
                        "arm": arm, "family": family, "candidate": candidate["method"],
                        "opponent": opponent["method"], "development_support": support.to_dict("records"),
                    })
            slots.append(slot)
    return rank_rows, locked, slots


def false_open_groups(roster, candidate_opened, opponent_opened, eligible):
    frame = roster[[*CLASS_KEYS, "group", "kind", "stratum"]].copy()
    frame["candidate"] = candidate_opened
    frame["opponent"] = opponent_opened
    rows = []
    normal = eligible & frame["kind"].eq("normal")
    for (db, category), cls in frame.loc[normal].groupby(list(CLASS_KEYS), sort=True):
        shared = cls["candidate"].notna() & cls["opponent"].notna()
        added = cls["candidate"].eq(1) & cls["opponent"].eq(0) & shared
        reduced = cls["candidate"].eq(0) & cls["opponent"].eq(1) & shared
        independent = cls["stratum"].eq("normal")
        n_groups = cls.loc[shared & independent, "group"].nunique()
        expected_groups = cls.loc[independent, "group"].nunique()
        n_added = cls.loc[added & independent, "group"].nunique()
        rows.append({
            "db": db, "category": category, "normal_images_expected": len(cls),
            "normal_images_paired": int(shared.sum()),
            "candidate_false_open_images": int((cls["candidate"].eq(1) & shared).sum()),
            "opponent_false_open_images": int((cls["opponent"].eq(1) & shared).sum()),
            "new_false_open_images": int(added.sum()), "removed_false_open_images": int(reduced.sum()),
            "independent_normal_groups_expected": expected_groups,
            "independent_normal_groups_paired": n_groups,
            "groups_with_new_false_open": n_added,
            "groups_with_removed_false_open": cls.loc[reduced & independent, "group"].nunique(),
            "zero_new_group_upper_95": 1 - .05 ** (1 / n_groups) if n_groups and not n_added and shared.all() else np.nan,
        })
    return rows


def frozen_comparisons(lock):
    comparisons = lock["comparisons"]
    keys = [(pair["arm"], pair["family"]) for pair in comparisons]
    if len(set(keys)) != len(keys) or not set(keys) <= PRIMARY_PAIRS or lock.get("m") != len(keys):
        raise ValueError("Malformed comparison lock or Bonferroni multiplicity")
    for pair in comparisons:
        candidates, opponents = FAMILIES[pair["family"]]
        if pair["candidate"] not in candidates or pair["opponent"] not in opponents:
            raise ValueError(f"Locked method outside eligible family: {pair}")
    return comparisons


def evaluate_pairs(stage, roster, panels, catalog, slots, lock):
    paired_rows = []
    weak_rows = []
    normal_rows = []
    comparisons = []
    alternate_rows = []
    empty = pd.DataFrame(np.nan, index=roster.index, columns=list(SCORE_COLUMNS)).assign(available=False)
    tiny = roster["kind"].eq("tiny")
    normal = roster["kind"].eq("normal")
    class_groupers = [roster["db"], roster["category"]]

    def pair_metric(relation, candidate_key, opponent_key, metric, eligible, m=0):
        candidate = panels.get(candidate_key, empty)
        opponent = panels.get(opponent_key, empty)
        keys = {"relation": relation, **dict(zip(PANEL_KEYS, candidate_key))}
        keys.update({f"opponent_{name}": val for name, val in zip(PANEL_KEYS, opponent_key)})
        keys["metric"] = metric
        candidate_values = candidate[metric] if metric in candidate else gated_values(candidate)[metric]
        opponent_values = opponent[metric] if metric in opponent else gated_values(opponent)[metric]
        record, weak = paired_metric(roster, candidate_values, opponent_values, eligible, m)
        paired_rows.append({**keys, **record})
        if metric in ("coverage", "gated_coverage") or (metric == "miss" and relation == "main"):
            weak_rows.extend({**keys, **row} for row in weak)
        return record

    def coverage_and_miss(relation, candidate_key, opponent_key, eligible):
        if candidate_key in panels and opponent_key in panels:
            pair_metric(relation, candidate_key, opponent_key, "coverage", eligible)
            pair_metric(relation, candidate_key, opponent_key, "miss", eligible)

    for slot in slots:
        arm, family = slot["arm"], slot["family"]
        candidate = slot.get("candidate")
        opponent = slot.get("opponent")
        main_keys = {"arm": arm, "family": family, "candidate": candidate, "opponent": opponent}
        if not candidate or not opponent:
            comparisons.append({**main_keys, "confirmation": "unfilled-slot"})
            continue
        key = primary_key(arm, candidate)
        against = primary_key(arm, opponent)
        candidate_panel = panels.get(key, empty)
        opponent_panel = panels.get(against, empty)
        m = lock["m"] if stage == "P3" else 0
        fixed = pair_metric("main", key, against, "coverage", tiny, m)
        missed = pair_metric("main", key, against, "miss", tiny)
        roster_complete = bool(candidate_panel["available"].all() and opponent_panel["available"].all())
        locked_primary_eligible = fixed["status"] == "eligible"
        missed_complete = (missed["expected_images"] == missed["paired_images"]
                           and missed["real_classes"] >= 2 and missed["a2_classes"] >= 2)
        missed_nonincrease = bool(missed_complete and missed["delta"] <= EPSILON)
        confirm = "descriptive-development"
        if stage == "P3":
            if lock.get("confirmation_independence") is not True:
                confirm = "independence-unverified-or-ineligible"
            elif not (roster_complete and missed_complete):
                confirm = "incomplete-fixed-evidence"
            elif not locked_primary_eligible:
                confirm = fixed["status"]
            elif not (fixed["simultaneous_low"] > EPSILON):
                confirm = "coverage-bound-not-positive"
            elif not missed_nonincrease:
                confirm = "complete-miss-rate-increased"
            else:
                confirm = "confirmed"

        candidate_gate = candidate_panel["opened"]
        opponent_gate = opponent_panel["opened"]
        candidate_calibrated = (candidate_panel["threshold"].notna() | candidate_gate.notna()).groupby(class_groupers).transform("any")
        opponent_calibrated = (opponent_panel["threshold"].notna() | opponent_gate.notna()).groupby(class_groupers).transform("any")
        jointly_calibrated = candidate_calibrated & opponent_calibrated
        gate = pair_metric("main-gated", key, against, "gated_coverage", tiny & jointly_calibrated)
        gate_area = pair_metric("main-gated", key, against, "gated_actual", jointly_calibrated)
        gate_errors = pair_metric("main-gated", key, against, "false_open", normal & jointly_calibrated)
        gate_tiny_open = pair_metric("main-gated", key, against, "tiny_open", tiny & jointly_calibrated)
        gate_saved = pair_metric("main-gated", key, against, "saved_windows", jointly_calibrated)
        false_opens = false_open_groups(roster, candidate_gate.where(jointly_calibrated), opponent_gate.where(jointly_calibrated), normal)
        normal_rows.extend({**main_keys, **row} for row in false_opens)
        complete_gate = all(record["expected_images"] == record["paired_images"] and min(record["a2_classes"], record["real_classes"]) >= 2
                            for record in (gate, gate_area, gate_errors))
        gate_criteria = (complete_gate and gate["status"] == "eligible" and gate["delta"] > EPSILON
                         and gate_area["delta"] <= EPSILON and gate_errors["delta"] <= .02 + EPSILON)
        if not complete_gate:
            gate_state = "insufficient-common-calibrated-support"
        elif gate["status"] != "eligible":
            gate_state = gate["status"]
        elif not gate_criteria:
            gate_state = "coverage-area-or-false-open-criterion-failed"
        elif confirm == "confirmed":
            gate_state = "recommended"
        else:
            gate_state = "fixed-comparison-unconfirmed" if stage == "P3" else "descriptive-development"

        comparisons.append({
            **main_keys, "confirmation": confirm, "fixed_roster_complete": roster_complete,
            "bonferroni_m": m, "coverage_delta": fixed["delta"],
            "coverage_ci_low": fixed["ci_low"], "coverage_ci_high": fixed["ci_high"],
            "coverage_simultaneous_low": fixed["simultaneous_low"], "coverage_simultaneous_high": fixed["simultaneous_high"],
            "coverage_change_groups": fixed["change_groups"], "coverage_bootstrap_valid": fixed["bootstrap_valid"],
            "coverage_weak_class_reversal": fixed["unstable"], "miss_delta": missed["delta"],
            "miss_nonincrease": missed_nonincrease, "miss_weak_class_reversal": missed["unstable"],
            "gate_result": gate_state, "gate_coverage_delta": gate["delta"],
            "gate_actual_area_delta": gate_area["delta"], "gate_false_open_delta": gate_errors["delta"],
            "gate_tiny_open_delta": gate_tiny_open["delta"], "gate_saved_windows_delta": gate_saved["delta"],
            "gate_weak_class_reversal": gate["unstable"],
        })

        controls = [*FAMILIES[family][1], "uniform", "random", "gt"]
        for method in controls:
            control_key = primary_key(arm, method)
            if method != opponent and control_key in panels:
                pair_metric("geometric-reference" if method == "gt" else "simple-control", key, control_key, "coverage", tiny)
        if stage != "P3":
            for area, hot in ((5, 1.), (20, 1.), (10, .1), (10, .5), (10, 2.)):
                pair_key = (arm, candidate, "main", area, hot)
                opponent_key = (arm, opponent, "main", area, hot)
                relation = "area-sensitivity" if hot == 1 else "hotspot-sensitivity"
                coverage_and_miss(relation, pair_key, opponent_key, tiny)

    mechanism_bases = {arm: set(catalog["base"]) if stage != "P3" else set() for arm in ARMS}
    if stage == "P3":
        for slot in slots:
            if slot.get("candidate"):
                mechanism_bases[slot["arm"]].update([slot["candidate"], slot["opponent"]])
    mechanism_catalog = {base: [(base, variant) for variant in variants] for base, variants in catalog["mech"].items()}
    extra_mechanisms = {
        "Q08": [(f"Q08_b{band}", "Q08_union") for band in range(1, 4)],
        "Q10": [("Q10", "Q03")],
        "R02": [("R02", "R01")],
        "R04": [("R04", "R02"), ("R04_zero", "R04_total_zero"), ("R04_total", "R04_total_zero")],
        "R05": [("R05", "R02"), ("R05_zero", "R05_scale_zero"), ("R05_scale", "R05_scale_zero")],
    }
    mechanism_catalog["R04"] = [pair for pair in mechanism_catalog.get("R04", []) if pair[1] != "R04_total_zero"]
    mechanism_catalog["R05"] = [pair for pair in mechanism_catalog.get("R05", []) if pair[1] != "R05_scale_zero"]
    for base, pairs in extra_mechanisms.items():
        mechanism_catalog[base] = sorted(set(mechanism_catalog.get(base, []) + pairs))
    for arm, methods in mechanism_bases.items():
        if methods.intersection(FAMILIES["R"][0]):
            methods.add("R02")
        for base in sorted(methods):
            for candidate, opponent in mechanism_catalog.get(base, []):
                relation = "registration" if (candidate, opponent) == ("R02", "R01") else "mechanism"
                coverage_and_miss(relation, primary_key(arm, candidate), primary_key(arm, opponent), tiny)
    if stage == "P2b":
        for arm in ARMS:
            for base, variants in catalog["param"].items():
                for variant in variants:
                    baseline = base
                    if base in ("Q15", "R04") and variant.startswith(f"{base}_w"):
                        window, _, suffix = variant.partition("_w")[2].partition("_")
                        if suffix:
                            baseline = f"{base}_{suffix}"
                        if suffix in ("mean", "total", "total_zero"):
                            matched = f"{base}_w{window}"
                            if suffix == "total_zero":
                                matched += "_zero"
                            coverage_and_miss("parameter-matched-mechanism", primary_key(arm, matched), primary_key(arm, variant), tiny)
                    if variant != baseline:
                        coverage_and_miss("parameter", primary_key(arm, variant), primary_key(arm, baseline), tiny)
            for method in catalog["base"]:
                for hot in (.1, .5, 2.):
                    coverage_and_miss("hotspot-parameter", (arm, method, "main", 10, hot), primary_key(arm, method), tiny)
            for method in sorted(item for item in catalog["base"] if item.startswith("R")):
                key = primary_key(arm, method)
                if key not in panels:
                    continue
                for ref in ("ref2", "ref3", "M"):
                    variant_key = primary_key(arm, method, ref)
                    if variant_key not in panels:
                        continue
                    available = panels[variant_key]["available"].groupby(class_groupers).transform("any")
                    coverage_and_miss("reference-sensitivity", variant_key, key, tiny & available)
            slot = next((slot for slot in slots if slot["family"] == "R" and slot["arm"] == arm and slot.get("candidate")), None)
            if slot is None:
                continue
            for ref in ("ref2", "ref3", "M"):
                candidate = primary_key(arm, slot["candidate"], ref)
                opponent = primary_key(arm, slot["opponent"], ref)
                main_candidate = primary_key(arm, slot["candidate"])
                main_opponent = primary_key(arm, slot["opponent"])
                if arm == "M" and ref == "M":
                    candidate, opponent = main_candidate, main_opponent
                candidate_available = panels.get(candidate, empty)["available"].groupby(class_groupers).transform("any")
                opponent_available = panels.get(opponent, empty)["available"].groupby(class_groupers).transform("any")
                support = tiny & candidate_available & opponent_available
                estimate = pair_metric("alternate-reference", candidate, opponent, "coverage", support)
                same_support_main = pair_metric("main-on-alternate-reference-support", main_candidate, main_opponent, "coverage", support)
                alternate_rows.append({
                    "arm": arm, "candidate": slot["candidate"], "opponent": slot["opponent"], "ref": ref,
                    "alternate_delta": estimate["delta"], "main_same_support_delta": same_support_main["delta"],
                    "ref_expected_tiny_images": estimate["expected_images"], "ref_paired_tiny_images": estimate["paired_images"],
                    "a2_classes": estimate["a2_classes"], "real_classes": estimate["real_classes"],
                    "reversal": bool(estimate["delta"] * same_support_main["delta"] < 0),
                    "reuse_main": arm == "M" and ref == "M",
                })
    return paired_rows, weak_rows, normal_rows, comparisons, alternate_rows


def run(stage, input_dir, output_dir, lock_path=None):
    # An execution-directory invocation must use the sealed score receipt. The
    # in-memory unit tests also exercise the standalone, synthetic score path.
    if (input_dir / "score.json").exists():
        from .dispatch import STAGES, gate
        from .provenance import checked, read
        current=gate(stage)
        if stage=="P3":
            canonical_lock=STAGES/"P2b"/"candidate-lock.json"
            if not lock_path or lock_path.resolve()!=canonical_lock.resolve() or read(lock_path)!=current:
                raise ValueError("P3 must use the audited P2b lock")
        receipt=read(input_dir/"score.json")
        if receipt["stage"]!=stage or receipt["phase"]!="time":
            raise ValueError("Unexpected stage or incomplete score inputs")
        for name,fp in receipt["files"].items():
            checked(input_dir/name,fp)
    roster = load_roster(input_dir / "roster.csv")
    panels = load_panels(input_dir / "images.pkl", roster)
    pixel = pd.read_csv(input_dir / "pixel.csv")
    raw_timing = pd.read_csv(input_dir / "timing.csv", dtype={"uid": str})
    catalog = json.loads((input_dir / "catalog.json").read_text(encoding="utf-8"))
    classes, macro = metric_records(roster, panels, pixel)
    timing, comparable_timing = summarize_timing(raw_timing)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(classes, output_dir / "class_metrics.csv")
    write_csv(macro, output_dir / "macro_metrics.csv")
    write_csv(timing, output_dir / "timing.csv")
    if stage != "P3":
        ranks, comparisons, slots = stage_rankings(stage, roster, classes, macro, catalog, comparable_timing, panels)
        write_csv(ranks, output_dir / "rankings.csv")
        lock = {"schema": 1, "development_stage": stage, "m": len(comparisons), "comparisons": comparisons, "slots": slots,
                "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
                "endpoint": "10% area, 1% hotspot, tiny-image 50%-region-coverage, equal-library", "bonferroni_alpha": .05}
        if stage == "P2b":
            (output_dir / "candidate-lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    else:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        comparisons = frozen_comparisons(lock)
        occupied = {(pair["arm"], pair["family"]) for pair in comparisons}
        slots = [*comparisons, *[dict(arm=arm, family=family) for arm in ARMS for family in FAMILIES if (arm, family) not in occupied]]
    paired, weak, normal, main, reference = evaluate_pairs(stage, roster, panels, catalog, slots, lock)
    write_csv(paired, output_dir / "paired_metrics.csv", [*PANEL_KEYS, "relation", "metric", "status"])
    write_csv(weak, output_dir / "weak_class_sensitivity.csv", [*PANEL_KEYS, "relation", *CLASS_KEYS, "reversal"])
    write_csv(normal, output_dir / "normal_group_false_opens.csv", ["arm", "family", *CLASS_KEYS, "zero_new_group_upper_95"])
    write_csv(main, output_dir / "main_comparisons.csv", ["arm", "family", "confirmation"])
    if stage == "P2b":
        write_csv(reference, output_dir / "alternate_reference_comparisons.csv", ["arm", "candidate", "opponent", "ref", "reversal"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("P2a", "P2b", "P3"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--lock", type=Path)
    args = parser.parse_args()
    if args.stage == "P3" and args.lock is None:
        parser.error("--lock is required for P3")
    run(args.stage, args.input, args.out, args.lock)


if __name__ == "__main__":
    main()
