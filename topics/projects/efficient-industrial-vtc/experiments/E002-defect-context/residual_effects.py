"""Exploratory, receipt-backed comparisons of the three design heads' D edits."""
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from io import StringIO
from itertools import product
import math

import numpy as np

from diagnostics import effects
from diagnostics.analysis import BOOTSTRAPS
from diagnostics.editplan import DIVISORS
from diagnostics.effects_reads import finite, question_scores, require
from diagnostics.effects_stats import (
    ALARM, BOOTSTRAP_SEED, CORRECT, View, _intervals, make_outcome, pair, stability, summarize,
)
from diagnostics.operators import SEEDS
from diagnostics.residual_summary import _shape, eligibility


HEADS = ("pointwise", "local", "global")
POOLS = ("available", "common-editable", "common-same-swaps")
CONTRASTS = (
    pair("ordinary", "target", "matched"),
    pair("original", "target", "original-reference"),
    pair("original", "ordinary", "original-reference"),
)
KINDS = {"visible": ("binary", "location", "type"), "normal": ("binary",)}
IDENTITY = ("view_id", "mate_view_id", "pair_id", "pair", "case", "regions",
            "image_sha256", "feature_sha256", "cohort_sha256", "seeds")
MAX_CSV_BYTES = 800_000


@dataclass
class Edit:
    selected: int
    geometry_rows: int
    area_fraction: float
    candidate_rows: int
    swaps: tuple
    reason: tuple
    paths: tuple
    full_removal: bool

    @property
    def eligible(self):
        return bool(self.swaps)


@dataclass
class Image:
    view: View
    truth: frozenset
    edits: dict
    outcomes: dict


def _inspect(plan, start, rows, scope, reasons, name, divisor):
    regions = plan["regions"]
    target = set(regions["target"])
    protected = set(regions["protected"])
    weights = regions["geometry_coverage"]
    original = set(plan["unique"][start])
    k = 576 // divisor
    require(len(original) == k and target and len(weights) == 576 and sum(weights) > 0,
            "Invalid frozen original budget or target geometry")
    selected = original & target
    removing = name == "defect-remove"
    candidates = (selected if removing else target - original) - protected
    common = dict(selected=len(selected), geometry_rows=len(target),
                  area_fraction=sum(weights[i] for i in sorted(selected)) / sum(weights),
                  candidate_rows=len(candidates))
    if scope is None:
        return Edit(**common, swaps=(), reason=tuple(reasons), paths=(), full_removal=False)
    paths, swaps, remaining = [], [], []
    for row, realized in zip(rows, scope, strict=True):
        arms = effects._arms(row)
        require(set(arms) == {"original", "full", "target", "ordinary"},
                "Expected one target arm and one matched ordinary arm")
        edited, control = (set(plan["unique"][arms[name]]) for name in ("target", "ordinary"))
        added, control_added = edited - original, control - original
        removed, control_removed = original - edited, original - control
        m = realized.swaps
        require(0 < m and realized.original_rows == realized.treated_rows == len(edited) == len(control) == k
                and all(len(change) == m for change in (added, control_added, removed, control_removed))
                and not (added | control_added | removed | control_removed) & protected,
                "D intervention does not have the recorded dose, equal length or protected rows")
        if removing:
            hits, ordinary = removed, control_removed
            shared = added == control_added and not added & target
        else:
            hits, ordinary = added, control_added
            shared = removed == control_removed and not removed & target
        require(shared and hits <= candidates and not ordinary & target
                and {match["target"] for match in row["matches"]} == hits
                and {match["ordinary"] for match in row["matches"]} == ordinary
                and len(row["matches"]) == m, "D intervention differs from the matched raster edits")
        paths.append(arms)
        swaps.append(m)
        remaining.append(len(edited & target))
    return Edit(**common, swaps=tuple(swaps), reason=(), paths=tuple(paths),
                full_removal=removing and not any(remaining))


def _questions(item):
    questions = item["questions"]
    result = {q["kind"]: q for q in questions}
    require(len(result) == len(questions), "Expected one frozen automatic question per kind and image")
    return result


def _image(items, threshold, band, replays):
    require(items.keys() == set(HEADS), "Expected all three frozen design heads on one view")
    first = items[HEADS[0]]
    plan = first["plan"]
    require(all(all(item["plan"][key] == plan[key] for key in IDENTITY)
                and item["category"] == first["category"] for item in items.values()),
            "Heads differ in frozen image, pair, merger features, or geometry")
    case, regions = plan["case"], plan["regions"]
    vis = case["visibility"]
    require(case["split"] == "design" and vis in KINDS and tuple(plan["seeds"]) == SEEDS
            and case["category"] == first["category"], "Expected the frozen design geometry and seeds")
    if vis == "normal":
        require(regions["geometry_source"] == "frozen-geometry"
                and regions["geometry_view_id"] == plan["mate_view_id"]
                and regions["geometry_sensitivity"] == "paired-view-grid-without-part-registration"
                and not any(regions["coverage"]), "Normal edits require the paired sham raster")
    else:
        require(regions["geometry_source"] is None and regions["geometry_view_id"] == plan["view_id"],
                "Visible edits require the view's own defect raster")
    view = View(plan["view_id"], case["piece"], plan["pair_id"], first["category"], case["view"],
                vis, plan["pair"]["visible_area_bin"])
    reference = _questions(first)
    gold = frozenset(kind for kind, q in reference.items() if q["truth"] in q["labels"])
    image = Image(view, gold, {}, {})
    for head in HEADS:
        item = items[head]
        head_plan = item["plan"]
        by_kind = _questions(item)
        require(by_kind.keys() == reference.keys() and all(
            all(q[field] == reference[kind][field] for field in ("question_id", "kind", "labels", "truth"))
            for kind, q in by_kind.items()), "Heads differ in frozen question, options or truth")
        starts, _, rows_by_edit = _shape(item)
        groups = {frozenset(("full", path)) for path in starts.values()}
        for divisor, name in product(DIVISORS, effects.DEFECT):
            rows = rows_by_edit[divisor, name]
            scope, reasons = eligibility(rows)
            image.edits[head, divisor, name] = _inspect(
                head_plan, starts[divisor], rows, scope, reasons, name, divisor)
            groups.update(frozenset(effects._arms(row).values()) for row in rows if row["reason"] is None)
        paths = frozenset().union(*groups)
        for kind in KINDS[vis]:
            if kind not in gold:
                continue
            q = by_kind[kind]
            answers, repeats = ({path: value for path, value in q[field].items() if path in paths}
                                for field in ("answers", "replays"))
            require(answers.keys() == paths, "Verified D paths are missing initial outputs")
            scores, counts = question_scores(q | {"answers": answers, "replays": repeats},
                                              head_plan | {"unique": {p: head_plan["unique"][p] for p in paths}},
                                              groups, threshold, band, lambda _: None)
            replays[vis, kind, head].update(counts)
            replays[vis, kind, head]["views"] += 1
            for divisor, name in product(DIVISORS, effects.DEFECT):
                edit = image.edits[head, divisor, name]
                if not edit.eligible:
                    continue
                values = tuple(make_outcome(view, spec, edit.paths, scores) for spec in CONTRASTS)
                require(all(value is not None for value in values), "A verified edit lost a readout")
                image.outcomes[head, divisor, name, kind] = values
    return image


def _pool(image, head, divisor, name, pool):
    if pool == "available":
        return image.edits[head, divisor, name].eligible
    edits = [image.edits[h, divisor, name] for h in HEADS]
    return all(edit.eligible for edit in edits) and (
        pool == "common-editable" or len({edit.swaps for edit in edits}) == 1)


def _denominator(image, head, divisor, name, pool, removal):
    if not _pool(image, head, divisor, name, pool):
        return False
    if removal == "all-matched":
        return True
    heads = (head,) if pool == "available" else HEADS
    return all(image.edits[h, divisor, name].full_removal for h in heads)


def _key(visibility, divisor, name):
    return dict(visibility=visibility, geometry="defect-raster" if visibility == "visible" else "paired-sham-raster",
                k=576 // divisor, comparison=name)


def _coverage(roster, vis, divisor, name, head, category):
    selected = [image.edits[head, divisor, name] for image in roster]
    edited = [edit for edit in selected if edit.eligible]
    swaps = [m for edit in edited for m in edit.swaps]
    common, exact = (sum(_pool(image, head, divisor, name, pool) for image in roster) for pool in POOLS[1:])
    reasons = Counter(reason for edit in selected for reason in edit.reason)
    editable_fractions = [
        np.mean(edit.swaps) / (edit.selected if name == "defect-remove" else edit.geometry_rows - edit.selected)
        for edit in edited
    ]
    return dict(**_key(vis, divisor, name), head=head, category=category, roster_views=len(roster),
                target_present=sum(edit.selected > 0 for edit in selected),
                target_fully_selected=sum(edit.selected == edit.geometry_rows for edit in selected),
                mean_target_coverage=(float(np.mean([edit.selected / edit.geometry_rows for edit in selected]))
                                      if selected else None),
                mean_target_area_coverage=(float(np.mean([edit.area_fraction for edit in selected]))
                                           if selected else None),
                has_candidate=sum(edit.candidate_rows > 0 for edit in selected),
                no_candidate=sum(edit.candidate_rows == 0 for edit in selected),
                candidate_unmatched=sum(edit.candidate_rows > 0 and not edit.eligible for edit in selected),
                eligible=len(edited), unmatched=len(roster) - len(edited),
                common_editable=common, common_same_swaps=exact, common_different_swaps=common - exact,
                outside_common_editable=len(edited) - common,
                all_target_rows_removed=(sum(edit.full_removal for edit in edited)
                                         if name == "defect-remove" else None),
                partial_target_removal=(sum(not edit.full_removal for edit in edited)
                                        if name == "defect-remove" else None),
                min_swaps=min(swaps, default=None), max_swaps=max(swaps, default=None),
                mean_swaps=float(np.mean(swaps)) if swaps else None,
                mean_target_removed_fraction=(float(np.mean(editable_fractions))
                                              if editable_fractions and name == "defect-remove" else None),
                mean_missing_target_restored_fraction=(float(np.mean(editable_fractions))
                                                       if editable_fractions and name == "defect-add" else None),
                exclusion_reasons="|".join(f"{r}={n}" for r, n in sorted(reasons.items())))


def _supported(image, heads, divisor, name, kind):
    return all(all(value.stable for value in image.outcomes[head, divisor, name, kind]) for head in heads)


def _columns(kind):
    if kind == "binary":
        return (("s", 1), ("s_minus_tau", 2), ("margin", 0), ("alarm_tau", ALARM.start + 2),
                ("alarm_zero", ALARM.start + 3), ("alarm_strict", ALARM.start))
    return (("margin", 0), ("correct_strict", CORRECT.start), ("correct_tolerant", CORRECT.start + 1))


def _main_column(kind):
    return ALARM.start + 2 if kind == "binary" else CORRECT.start


def _effect_row(report, metric, spec):
    if not report["n"]:
        return {}
    effect = report["effects"]["s" if metric == "s_minus_tau" else metric]
    ci = effect["ci95"] or (None, None)
    first, last = (report["arms"][label] for label, _ in spec.terms)
    info = dict(delta=effect["mean"], ci95_lo=ci[0], ci95_hi=ci[1], class_macro_delta=effect["class_macro"])
    if not metric.startswith(("correct_", "alarm_")):
        return dict(**info, before=first[metric], after=last[metric])
    method, rule = metric.split("_", 1)
    transition = report["transitions"][rule]
    before, after = (arm["reads"][rule][method] for arm in (first, last))
    n = report["n"]
    result = dict(**info, before=before, after=after, before_eq=before*n, after_eq=after*n,
                  wrong_to_right_eq=transition["wrong_to_right"], right_to_wrong_eq=transition["right_to_wrong"],
                  before_invalid_eq=(1 - first["reads"][rule]["valid"])*n,
                  after_invalid_eq=(1 - last["reads"][rule]["valid"])*n)
    if method == "alarm":
        moves = report["alarm_transitions"][rule]
        boundary = "tau" if rule == "tau" else "zero" if rule == "zero" else None
        result.update(new_alarm_eq=moves["new_yes"], removed_alarm_eq=moves["removed_yes"],
                      before_equal_eq=first[f"{boundary}_equal"]*n if boundary else None,
                      after_equal_eq=last[f"{boundary}_equal"]*n if boundary else None,
                      before_band_eq=first[f"{boundary}_band"]*n if boundary else None,
                      after_band_eq=last[f"{boundary}_band"]*n if boundary else None,
                      before_option_tie_eq=first["option_tie"]*n, after_option_tie_eq=last["option_tie"]*n)
    return result


def _values(roster, head, divisor, name, kind, contrast):
    return [image.outcomes[head, divisor, name, kind][contrast] for image in roster]


def _class_effect(entries, kind):
    index = _main_column(kind)
    return float(np.mean([out.means[1, index] - out.means[0, index] for out in entries])) if entries else None


def _head_readouts(tables, roster, base, head, pool, removal, key):
    divisor, name, kind = key
    valid = [image for image in roster if kind in image.truth]
    relevant_heads = (head,) if pool == "available" else HEADS
    clean = [image for image in valid if _supported(image, relevant_heads, *key)]
    within_head_stable = sum(_supported(image, (head,), *key) for image in valid)
    matched = _values(valid, head, *key, 0)
    replay = stability(matched)
    tables["d-task-coverage"].append(dict(
        **base, edit_eligible=len(roster), missing_truth=len(roster) - len(valid), comparable=len(valid),
        matched_unstable=replay["unstable_n"], matched_missing_replay=replay["missing_replay_n"],
        within_head_stable=within_head_stable, stable=len(clean)))
    table = "d-visible-choices" if kind != "binary" else (
        "d-visible-detection" if base["visibility"] == "visible" else "d-normal-sham-alarms")
    for phase, selection in (("first", valid), ("stable", clean)):
        for i, spec in enumerate(CONTRASTS):
            report = summarize(_values(selection, head, *key, i), spec, kind)
            for metric, _ in _columns(kind):
                tables[table].append(dict(**base, contrast=spec.name, phase=phase, metric=metric,
                                          n=report["n"], pieces=report["pieces"],
                                          bootstrap_draws=report["bootstrap_draws"], **_effect_row(report, metric, spec)))
    if removal == "all-matched":
        by_category = defaultdict(list)
        for image in roster:
            by_category[image.view.category].append(image)
        clean_views = {image.view.view for image in clean}
        for category, group in sorted(by_category.items()):
            category_valid = [image for image in group if kind in image.truth]
            category_clean = [image for image in category_valid if image.view.view in clean_views]
            tables["d-category-effects"].append(dict(
                **base, category=category, contrast=CONTRASTS[0].name,
                metric="alarm_tau" if kind == "binary" else "correct_strict", edit_eligible=len(group),
                missing_truth=len(group) - len(category_valid), n=len(category_valid), stable_n=len(category_clean),
                delta=_class_effect(_values(category_valid, head, *key, 0), kind),
                stable_delta=_class_effect(_values(category_clean, head, *key, 0), kind)))


def _head_differences(tables, roster, base, key):
    kind = key[-1]
    eligible = [image for image in roster if kind in image.truth]
    clean = [image for image in eligible if _supported(image, HEADS, *key)]
    columns = _columns(kind)
    for head, (phase, selection) in product(HEADS[1:], (("first", eligible), ("stable", clean))):
        other = _values(selection, head, *key, 0)
        reference = _values(selection, HEADS[0], *key, 0)
        info = dict(pieces=0, bootstrap_draws=0)
        results = [{} for _ in columns]
        if selection:
            indices = [index for _, index in columns]
            x, y = (np.stack([out.means[1] - out.means[0] for out in group])[:, indices]
                    for group in (reference, other))
            delta = y - x
            cluster, bounds = _intervals(delta, reference, True)
            info = {k: cluster[k] for k in info}
            for i, limits in enumerate(bounds):
                lo, hi = limits or (None, None)
                results[i] = dict(pointwise_delta=float(x[:, i].mean()), head_delta=float(y[:, i].mean()),
                                  difference=float(delta[:, i].mean()), ci95_lo=lo, ci95_hi=hi)
        for (metric, _), result in zip(columns, results, strict=True):
            tables["d-paired-head-differences"].append(dict(
                **base, head=head, reference=HEADS[0], contrast=CONTRASTS[0].name,
                phase=phase, metric=metric, n=len(selection), **info, **result))


def _record_tables(images, replays):
    tables = defaultdict(list)
    groups = {vis: [image for image in images if image.view.visibility == vis] for vis in KINDS}
    for vis, divisor, name in product(KINDS, DIVISORS, effects.DEFECT):
        roster = groups[vis]
        key = _key(vis, divisor, name)
        categories = sorted({image.view.category for image in roster})
        for head in HEADS:
            tables["d-coverage"].append(_coverage(roster, vis, divisor, name, head, "all"))
            for category in categories:
                subset = [image for image in roster if image.view.category == category]
                tables["d-coverage"].append(_coverage(subset, vis, divisor, name, head, category))
            schedules = Counter(image.edits[head, divisor, name].swaps for image in roster
                                if image.edits[head, divisor, name].eligible)
            for schedule, n in sorted(schedules.items()):
                tables["d-swap-schedules"].append(dict(**key, head=head, views=n,
                                                      **{f"seed_{s}": m for s, m in zip(SEEDS, schedule, strict=True)}))
        removals = ("all-matched", "all-target-removed") if name == "defect-remove" else ("all-matched",)
        for pool, removal, kind in product(POOLS, removals, KINDS[vis]):
            base = dict(**key, pool=pool, removal_scope=removal, kind=kind)
            shared = None if pool == "available" else [
                image for image in roster if _denominator(image, HEADS[0], divisor, name, pool, removal)
            ]
            for head in HEADS:
                members = shared if shared is not None else [
                    image for image in roster if _denominator(image, head, divisor, name, pool, removal)
                ]
                _head_readouts(tables, members, dict(**base, head=head), head, pool, removal, (divisor, name, kind))
            if shared is not None:
                _head_differences(tables, shared, base, (divisor, name, kind))
    for vis, kinds in KINDS.items():
        for kind, head in product(kinds, HEADS):
            counts = replays[vis, kind, head]
            tables["d-replays"].append(dict(visibility=vis, kind=kind, head=head, **dict(sorted(counts.items()))))
    return tables


def _serialize(output, table, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(field for row in rows for field in row))
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fields, lineterminator="\n")
    writer.writeheader()
    header = buffer.getvalue()
    lines, byte_count, shard = [header], len(header.encode("utf-8")), 1
    for row in rows:
        buffer.seek(0)
        buffer.truncate(0)
        for value in row.values():
            require(not isinstance(value, float) or math.isfinite(value), "Nonfinite CSV value")
        writer.writerow({key: format(value, ".9g") if isinstance(value, float) else value for key, value in row.items()})
        line = buffer.getvalue()
        size = len(line.encode("utf-8"))
        require(len(header.encode("utf-8")) + size <= MAX_CSV_BYTES, "Oversized CSV record")
        if byte_count + size > MAX_CSV_BYTES:
            with (output / f"{table}-{shard:02d}.csv").open("x", encoding="utf-8", newline="") as stream:
                stream.writelines(lines)
            shard += 1
            lines, byte_count = [header], len(header.encode("utf-8"))
        lines.append(line)
        byte_count += size
    filename = f"{table}.csv" if shard == 1 else f"{table}-{shard:02d}.csv"
    with (output / filename).open("x", encoding="utf-8", newline="") as stream:
        stream.writelines(lines)


def export(items, threshold, band, output):
    """Consume verified same-view triples once and write aggregate CSVs in an existing empty directory."""
    require(output.is_dir() and not any(output.iterdir()), "Expected an existing empty output directory")
    require(finite(threshold) and finite(band) and band >= 0, "Invalid fixed calibration")
    images, seen, replays = [], set(), defaultdict(Counter)
    for items_by_head in items:
        image = _image(items_by_head, threshold, band, replays)
        require(image.view.view not in seen, "Duplicate verified design view")
        seen.add(image.view.view)
        images.append(image)
    require(images, "No verified design views")
    images.sort(key=lambda image: image.view.view)
    tables = _record_tables(images, replays)
    for table, rows in tables.items():
        _serialize(output, table, rows)
    return dict(schema="e002-design-residual-d-effects-v1", provenance="local-measurement", role="design",
                scope="exploratory", heads=list(HEADS), views=len(images),
                views_by_visibility=dict(sorted(Counter(image.view.visibility for image in images).items())),
                categories=len({image.view.category for image in images}),
                seeds=list(SEEDS), threshold=threshold, band=band, alarm_rule="s > threshold",
                bootstrap=dict(draws=BOOTSTRAPS, seed=BOOTSTRAP_SEED, unit="physical-object", strata="category"),
                pools=list(POOLS), stable_arms=["original", "ordinary", "target"],
                common_stability="all-three-heads",
                rows={table: len(rows) for table, rows in tables.items() if rows})
