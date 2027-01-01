"""Compact, same-budget E003 dev1 evidence for changes in routed cells."""

import argparse
from collections import Counter, defaultdict
import math
import os
from pathlib import Path

import bridge_results as bridge
import diagnostics


_FIELDS = ("vis", "type", "loc")
_STRATA = ("visible_tiny", "visible_other", "normal", "invisible")
_CONTRASTS = (
    ("wide_a", "wide_b"), ("wide_a", "wide_ab"), ("wide_b", "wide_ab"),
    ("wide_ab", "wide_abcd"), ("wide_a", "r2_a"), ("wide_b", "r2_b"),
    ("wide_ab", "r2_ab"), ("wide_abcd", "r2_abcd"), ("r2_ab", "r2_abcd"),
    ("r2_ab", "r2_shuffle"), ("r2_mean", "r3_r2"),
)
_RULES = (
    "coverage_gain_still_wrong",
    "covered_localization_lost",
    "coverage_loss_localization_rescued",
    "first_coverage_localization_rescued",
    "same_cells_answer_changed",
    "alarm_added_after_boundary_increase",
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def quota_checkpoint(state):
    if state is None:
        return
    if (state / "LOW").exists():
        raise SystemExit("E003 LOW quota marker is active")
    latest = bridge.read(state / "latest.json")
    # The session record may predate a real account reset. Use the live RPC result.
    values = [latest["remaining"]]
    if (state / "LOW").exists() or any(not math.isfinite(x) or x <= 1 for x in values):
        raise SystemExit("E003 quota is at or below 1%")


def _planned_pairs():
    return [(f"k{k}.{a}", f"k{k}.{b}") for k in (16, 64) for a, b in _CONTRASTS]


def _pairs(panel, requested):
    names = panel.specs
    if requested is None:
        planned = _planned_pairs()
        pairs = [pair for pair in planned if all(n in names for n in pair)]
        unavailable = [pair for pair in planned if pair not in pairs]
    else:
        pairs = [tuple(pair) for pair in requested]
        unavailable = []
    _check(pairs and len(pairs) == len(set(pairs)), "no distinct, complete routing contrasts")
    for a, b in pairs:
        _check(a != b and a in names and b in names, f"unknown routing contrast {a}/{b}")
        left, right = names[a], names[b]
        _check(left["k"] == right["k"] and left["k"] in (16, 64)
               and left["model"] == right["model"]
               and left.get("position", "p0") == right.get("position", "p0") == "p0"
               and left.get("controls", {}) == right.get("controls", {}),
               f"routing contrast must share K, Adapter, P0 and controls: {a}/{b}")
    return pairs, unavailable


def _checked_bridge(panel, attempt, manifest_dir):
    _check(panel.seed == 42 and not panel.reorder, "bridge requires seed 42 and the original question order")
    found = bridge.workers(Path(attempt), "extensions")
    _check(len(found) == 1, "expected a single accepted bridge worker")
    worker = found[0]
    bridge.check_ready(worker, "routing bridge")
    bridge.locked_manifests(worker, manifest_dir, bridge.DEV)
    samples = bridge.dev_panel(manifest_dir)
    rows = {row["group_id"]: row for row in panel.rows}
    _check(samples.keys() == rows.keys()
           and all(s["view_id"] == rows[g]["view_id"] and s["questions"] == rows[g]["questions"]
                   and s["router_ids"] == [link[1] for link in rows[g]["refs"][:2]]
                   for g, s in samples.items()), "bridge and quality row identities differ")

    quality, checked = {}, {}
    for source in panel.sources:
        path = Path(source["path"])
        if path.parent not in checked:
            checked[path.parent] = {w["path"].resolve(): w for w in bridge.workers(path.parent, "study")}
        actual = checked[path.parent][path.resolve()]
        bridge.same_protocol(worker, actual)
        _check(bridge.digest(path.parent / "config.json") == source["config"]
               and bridge.digest(path / "arms.json") == source["files"]["arms.json"],
               f"quality config or runtime arms changed after collection: {path}")
        runtime = {r["name"]: r for r in bridge.read(path / "arms.json")}
        for name in source["arms"]:
            _check(name not in quality, f"duplicate quality provenance for {name}")
            quality[name] = dict(
                spec=panel.specs[name], runtime=runtime[name],
                rows={gid: {"layout": item} for gid, item in panel.layout[name].items()},
            )
    _check(quality.keys() == panel.specs.keys(), "quality provenance is incomplete")
    receipt = bridge.check_neighbors(worker, samples, quality)
    _check(receipt is not None, "bridge has no accepted nearest-neighbor evidence")
    path = Path(receipt["path"])
    by_group = bridge.indexed(bridge.records(path), lambda item: item["group_id"], "accepted nearest evidence")
    _check(bridge.digest(path) == receipt["sha256"], "bridge nearest evidence changed")
    return receipt, by_group


def _bridge_mode(panel, left, right, receipt):
    if receipt is None:
        return None
    a, b = panel.specs[left], panel.specs[right]
    if any(s["which"] != "AB" or s.get("weight", .25) != .25 for s in (a, b)):
        return None
    if not all(receipt["quality_matches"].get(n, {}).get("selected_rasters") == len(panel.rows)
               for n in (left, right)):
        return None
    return {
        ("wide", "r2"): "wide_r2",
        ("r2_mean", "r3_r2"): "r3_weight",
    }.get((a["mode"], b["mode"]))


def _bridge_measures(row, mode, k):
    budget = row["budgets"][str(k)]
    if mode == "wide_r2":
        n_top = len(row["router_support_ids"]) * k * 4
        return {
            "all_nearest_changes": row["nearest_changes"],
            "all_nearest_opportunities": row["opportunities"],
            "r2_selected_nearest_changes": round(budget["first_nearest_change"] * n_top),
            "r2_selected_nearest_opportunities": n_top,
            "best_reference_switches": row["r2_best_ref_switch"],
            "best_reference_opportunities": 256,
            "mean_r2_selected_content_increase": budget["r2_larger_center"],
            "mean_r2_selected_relation_distance": budget["r2_relation"],
        }
    return {
        "r3_vs_equal_exchanged": budget["r3_vs_equal_exchanged"],
        "mean_absolute_weight_departure_from_half": row["r3_mean_abs_weight_change"],
        "mean_absolute_score_change": row["r3_mean_score_change"],
    }


def _case(case, row, left, right, selected, masks, bridges, bridge_mode, k):
    gid = row["group_id"]
    a, b = (set(selected[name][gid]) for name in (left, right))
    entered, dropped = sorted(b - a), sorted(a - b)
    occupied = set(masks[gid]["occupied"])
    old = case["before_answers"]
    new = case["after_answers"]
    correct_a = {f: old[f]["correct"] for f in _FIELDS}
    correct_b = {f: new[f]["correct"] for f in _FIELDS}
    correct_a["joint"], correct_b["joint"] = all(correct_a.values()), all(correct_b.values())
    outcomes = {f: (correct_a[f], correct_b[f]) for f in correct_a}
    positive = case["visibility"] == "visible"
    values = dict(
        group_id=gid, view_id=row["view_id"], camera=row["camera"], defect_type=row["code"],
        stratum=("visible_tiny" if case["tiny"] else "visible_other") if positive else case["visibility"],
        entered=entered, dropped=dropped, jaccard=len(a & b) / len(a | b),
        entered_positive=sorted(occupied.intersection(entered)),
        dropped_positive=sorted(occupied.intersection(dropped)),
        boundary_delta=case["after_boundary"] - case["before_boundary"], outcomes=outcomes,
        changed_fields=[f for f in _FIELDS if old[f]["semantic"] != new[f]["semantic"]],
        alarm=(old["vis"]["semantic"] == "Yes", new["vis"]["semantic"] == "Yes"),
    )
    if positive:
        x, y = case["before_coverage"], case["after_coverage"]
        values.update(
            coverage=case["coverage_transition"], covered_positive_cells=[
                x["cell_recall"]["numerator"], y["cell_recall"]["numerator"],
            ],
            covered_pixels=[x["pixel_recall"]["numerator"], y["pixel_recall"]["numerator"]],
            mask_pixels=row["mask_pixels"], mask_positive_cells=len(occupied),
            main_quadrant=case["main_quadrant"],
            covered_main_quadrant_pixels=[x["main_quadrant_pixels"]["numerator"],
                                           y["main_quadrant_pixels"]["numerator"]],
        )
        _check(values["covered_positive_cells"][1] - values["covered_positive_cells"][0]
               == len(values["entered_positive"]) - len(values["dropped_positive"]),
               f"positive-cell accounting drift: {gid}")
    if bridge_mode:
        values["bridge"] = _bridge_measures(bridges[gid], bridge_mode, k)
    return values


def _summaries(cases, visible):
    n = len(cases)
    result = dict(
        n=n, exchanged_workpieces=sum(bool(c["entered"]) for c in cases),
        exchanged_cells=sum(len(c["entered"]) for c in cases),
        mean_jaccard=sum(c["jaccard"] for c in cases) / n if n else None,
        boundary_slots_delta=sum(c["boundary_delta"] for c in cases),
    )
    if visible:
        result.update(
            entered_positive=sum(len(c["entered_positive"]) for c in cases),
            dropped_positive=sum(len(c["dropped_positive"]) for c in cases),
            pixel_coverage_delta=sum(c["covered_pixels"][1] - c["covered_pixels"][0] for c in cases),
            main_quadrant_pixel_coverage_delta=sum(c["covered_main_quadrant_pixels"][1]
                                                   - c["covered_main_quadrant_pixels"][0] for c in cases),
            coverage_transitions=dict(sorted(Counter(c["coverage"] for c in cases).items())),
        )
    strata = {"exchanged": [c for c in cases if c["entered"]],
              "same_cells": [c for c in cases if not c["entered"]]}
    result["answer_events"] = {}
    for group, current in strata.items():
        metrics = {}
        if visible:
            for field in (*_FIELDS, "joint"):
                out = [c["outcomes"][field] for c in current]
                metrics[field] = dict(rescued=out.count((False, True)), lost=out.count((True, False)),
                                      both_covered_still_wrong=sum(
                                          c["coverage"] == "11" and c["outcomes"][field] == (False, False)
                                          for c in current))
        else:
            out = [c["alarm"] for c in current]
            metrics["alarm"] = dict(added=out.count((False, True)), removed=out.count((True, False)))
        result["answer_events"][group] = dict(n=len(current), **metrics)
    if cases and "bridge" in cases[0]:
        measures = {key: sum(c["bridge"][key] for c in cases) for key in cases[0]["bridge"]}
        result["bridge"] = {key: value / n if key.startswith("mean_") else value
                            for key, value in measures.items()}
    return result


def _subgroups(cases, key, visible):
    groups = defaultdict(list)
    for case in cases:
        groups[case[key]].append(case)
    result = {}
    for value, subset in sorted(groups.items()):
        row = dict(n=len(subset), exchanged=sum(bool(c["entered"]) for c in subset))
        if visible:
            loc = [c["outcomes"]["loc"] for c in subset]
            row.update(loc_rescued=loc.count((False, True)), loc_lost=loc.count((True, False)),
                       newly_covered=sum(c["coverage"] == "01" for c in subset),
                       both_covered_loc_wrong=sum(c["coverage"] == "11" and c["outcomes"]["loc"] == (False, False)
                                                  for c in subset))
        else:
            alarm = [c["alarm"] for c in subset]
            row.update(alarm_added=alarm.count((False, True)), alarm_removed=alarm.count((True, False)))
        result[value] = row
    return result


def _rules(case):
    award = {}
    same_cells = not case["entered"]
    if same_cells and case["changed_fields"]:
        field = case["changed_fields"][0]
        award["same_cells_answer_changed"] = (field, len(case["changed_fields"]))
    if not case["stratum"].startswith("visible_"):
        if case["alarm"] == (False, True) and case["boundary_delta"] > 0:
            award["alarm_added_after_boundary_increase"] = ("vis", case["boundary_delta"])
        return award
    loc = case["outcomes"]["loc"]
    delta_pixels = case["covered_pixels"][1] - case["covered_pixels"][0]
    delta_cells = case["covered_positive_cells"][1] - case["covered_positive_cells"][0]
    if delta_pixels > 0 and delta_cells > 0 and loc == (False, False):
        award["coverage_gain_still_wrong"] = ("loc", delta_pixels / case["mask_pixels"])
    if case["coverage"] == "11" and loc == (True, False):
        award["covered_localization_lost"] = ("loc", len(case["entered"]))
    if delta_pixels < 0 and loc == (False, True):
        award["coverage_loss_localization_rescued"] = ("loc", -delta_pixels / case["mask_pixels"])
    if case["coverage"] == "01" and loc == (False, True):
        award["first_coverage_localization_rescued"] = ("loc", delta_pixels / case["mask_pixels"])
    return award


def _case_record(case, field, panel, left, right, rule, score):
    gid = case["group_id"]
    row = next(row for row in panel.rows if row["group_id"] == gid)
    question = row["questions"][field]
    sources = {}
    for name in (left, right):
        layout = panel.layout[name][gid]
        pred = panel.pred[name][question["question_id"]]
        semantic = question["option_ids"].get(pred["pred"])
        sources[name] = dict(layout_id=layout["layout_id"], answer=semantic)
    keys = ("group_id", "view_id", "camera", "defect_type", "stratum", "entered", "dropped",
            "entered_positive", "dropped_positive", "coverage", "covered_positive_cells",
            "covered_pixels", "mask_pixels", "main_quadrant", "boundary_delta", "bridge")
    return dict(rule=rule, strength=score, base=left, other=right, field=field,
                truth=question["semantic_answer"], question_id=question["question_id"], sources=sources,
                **{key: case[key] for key in keys if key in case})


def _contrast(panel, record, selected, masks, rows, bridge_receipt, bridges):
    left, right, k = record["base"], record["other"], record["k"]
    bridge_mode = _bridge_mode(panel, left, right, bridge_receipt)
    cases = [_case(case, rows[case["group_id"]], left, right, selected, masks, bridges, bridge_mode, k)
             for case in record["cases"]]
    strata = {}
    for group in _STRATA:
        subset = [c for c in cases if c["stratum"] == group]
        visible = group.startswith("visible_")
        entry = _summaries(subset, visible)
        entry["by_camera"] = _subgroups(subset, "camera", visible)
        if visible:
            entry["by_defect_type"] = _subgroups(subset, "defect_type", True)
        strata[group] = entry

    candidates = defaultdict(list)
    for case in cases:
        for rule, (field, strength) in _rules(case).items():
            candidates[rule].append((case, field, strength))
    examples = {}
    for rule in _RULES:
        if not candidates[rule]:
            continue
        case, field, strength = min(candidates[rule], key=lambda x: (-x[2], x[0]["group_id"]))
        examples[rule] = dict(n=len(candidates[rule]),
                              example=_case_record(case, field, panel, left, right, rule, strength))
    return dict(base=left, other=right, k=k, bridge_scope=bridge_mode, strata=strata, examples=examples)


def summarize(panel, mask_path, *, bridge_attempt=None, pairs=None, quota_root=None):
    """Use a quality.collect dev1 Panel. Return compact evidence and SVG strings."""
    if quota_root is not None:
        quota_checkpoint(quota_root)
    _check(panel.split == "dev1", "route evidence accepts only dev1")
    comparisons, missing = _pairs(panel, pairs)
    active = sorted({a for pair in comparisons for a in pair})
    original = panel.selections()
    selected = {a: original[a] for a in active}
    rows = {row["group_id"]: row for row in panel.rows}
    coverage = diagnostics.summarize(
        panel.rows, selected, comparisons, {a: panel.pred[a] for a in active}, mask_path,
    )
    if quota_root is not None:
        quota_checkpoint(quota_root)
    receipt, bridges = (None, {}) if bridge_attempt is None else _checked_bridge(
        panel, bridge_attempt, Path(mask_path).parent,
    )

    summaries = []
    for pair in coverage["pairs"]:
        if quota_root is not None:
            quota_checkpoint(quota_root)
        summaries.append(_contrast(panel, pair, selected, coverage["mask_grid"], rows, receipt, bridges))
    report = dict(
        split=panel.split, support_seed=panel.seed, reorder=panel.reorder,
        mask_manifest=coverage["mask_manifest"], quality_sources=panel.sources,
        bridge=receipt, arms={a: coverage["arms"][a] for a in active},
        figure_rules=list(_RULES), missing_default_contrasts=missing, contrasts=summaries,
        scope="Dev1 paired observations; cell changes and correctness may co-occur without establishing causality.",
    )
    figures, shown = {}, set()
    for rule in _RULES:
        cases = [p["examples"][rule]["example"] for p in summaries if rule in p["examples"]]
        chosen = next((c for c in sorted(cases, key=lambda c: (-c["strength"], c["base"], c["other"], c["group_id"]))
                       if c["group_id"] not in shown), None)
        if chosen is not None:
            gid = chosen["group_id"]
            shown.add(gid)
            name = f"case-{len(shown):02d}-{rule}.svg"
            figures[name] = diagnostics.selection_svg(
                coverage, selected, [gid], arms=[chosen["base"], chosen["other"]],
            )
            chosen["figure"] = name
    return report, figures


def main():
    import quality

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", nargs="+", type=Path, required=True)
    parser.add_argument("--bridge", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ["LT_ROOT"])
    ops = Path(os.environ["E003_OPS"]) if os.environ.get("E003_OPS") else None
    quota_checkpoint(ops)
    pairs = _planned_pairs()
    available = set()
    for attempt in args.quality:
        cfg = bridge.read(attempt / "config.json")
        jobs = cfg["spec"]["jobs"]
        _check(jobs and all(j["module"] == "study" and j["split"] == "dev1" for j in jobs),
               f"quality attempt must contain only dev1 evaluation workers: {attempt}")
        available.update(a["name"] for j in jobs for a in j["arms"])
    names = {a for pair in pairs if all(n in available for n in pair) for a in pair}
    _check(names, "no complete formal route contrasts in accepted input")
    panel = quality.collect(args.quality, names)
    report, figures = summarize(
        panel, root / "manifests/dev1-masks.jsonl", bridge_attempt=args.bridge, quota_root=ops,
    )
    quota_checkpoint(ops)
    args.out.mkdir(exist_ok=False, parents=True)
    quality.write(args.out / "routing-mechanism.json", report)
    for name, content in figures.items():
        (args.out / name).write_text(content, encoding="utf-8")
    print(f"dev1: {len(report['contrasts'])} matched contrasts, {len(figures)} selection figures")


if __name__ == "__main__":
    main()
