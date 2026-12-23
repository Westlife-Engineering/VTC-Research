"""Summarize E002 paired interventions from locked plan and result streams."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import asdict, dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

from .analysis import BOOTSTRAPS, REPLAYS
from .editplan import DIVISORS, SCHEMA as PLAN_SCHEMA, SELECTORS
from .effects_reads import finite, identified, question_scores, require
from .effects_stats import (BOOTSTRAP_SEED, CORRECT, Contrast, View, directional_stats, make_outcome,
                            pair, stability, summarize)
from .operators import SEEDS


SCHEMA = "e002-effects-v1"
BASELINE = "full-vs-original"
DEFECT = ("defect-add", "defect-remove")
CONTEXT = tuple(f"context-dose-{zone}" for zone in ("near1", "near2", "far"))
FACTORIAL = tuple(f"factorial-{zone}" for zone in ("near1", "near2", "far"))
BACKGROUND = ("background-remove", "background-reverse", "background-full-remove", "background-short-add")
COMPARISONS = (BASELINE, *DEFECT, *CONTEXT, *FACTORIAL, *BACKGROUND)
EXACT_ONLY = (*CONTEXT, "background-full-remove", "background-short-add")
DIRECTION_FAMILIES = {
    "defect-add-and-remove": (("defect-add", 1), ("defect-remove", -1)),
    "background-fixed-remove-and-reverse": (("background-remove", 1), ("background-reverse", -1)),
    "background-fixed-full-and-short": (("background-remove", 1), ("background-full-remove", 1),
                                       ("background-short-add", -1)),
}
MATCH_FIELDS = ("row_delta", "column_delta", "edge_delta", "distance_delta", "norm_delta", "cosine_gap")


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def _writer(stream):
    def write(row):
        stream.write(_json(row) + "\n")
    return write


@dataclass(frozen=True, slots=True)
class Scope:
    original_rows: int
    treated_rows: int
    swaps: int
    factor_d: int | None
    factor_c: int | None
    doses: tuple

    @classmethod
    def from_row(cls, row):
        factors = row.get("factor_rows", {})
        return cls(row["k"], row["stratum"]["intervention_rows"], row["m"],
                   factors.get("d"), factors.get("c"), tuple(tuple(dose) for dose in row["actual_doses"]))

    def describe(self):
        result = asdict(self)
        if self.doses:
            low = self.doses[0][1]
            result.update(dose_m=self.swaps, dose_offset=low, true_zero_dose=low == 0,
                          dose_fractions={arm: k / self.original_rows for arm, k in self.doses})
        return result


def _scope(scope):
    if scope is None:
        return None
    if len(set(scope)) == 1:
        return scope[0].describe()
    return {"by_seed": {seed: details.describe() for seed, details in zip(SEEDS, scope, strict=True)}}


def _contrast_specs(name, scope):
    if name == BASELINE:
        return (pair("full", "original", "baseline"),)
    if name in DEFECT:
        return (pair("ordinary", "target", "matched"), pair("original", "target", "original-reference"),
                pair("original", "ordinary", "original-reference"), pair("full", "target", "full-reference"),
                pair("full", "ordinary", "full-reference"))
    if name in BACKGROUND:
        anchor = "full" if name == "background-full-remove" else "original"
        return (pair("ordinary", "high-similarity", "matched"),
                pair(anchor, "high-similarity", "anchor-reference"), pair(anchor, "ordinary", "anchor-reference"))
    if name in FACTORIAL:
        return (
            Contrast("interaction", "interaction", (("neither", 1), ("d", -1), ("c", -1), ("both", 1))),
            pair("d", "both", "context-with-defect"), pair("neither", "c", "context-without-defect"),
            pair("c", "both", "defect-with-context"), pair("neither", "d", "defect-without-context"),
            *(pair("original", arm, "original-reference") for arm in ("neither", "d", "c", "both")),
        )
    if name in CONTEXT:
        # An actually different dose per seed has no one fixed-dose estimand.
        if len(set(scope)) != 1:
            return ()
        doses = [label for label, _ in scope[0].doses]
        require(len(doses) >= 2 and doses[0] == "dose-0", "Expected a nested dose sequence")
        return (
            *(pair(doses[0], arm, "dose-endpoint" if arm == doses[-1] else "dose-vs-control")
              for arm in doses[1:]),
            *(pair(lo, hi, "dose-step") for lo, hi in zip(doses[1:], doses[2:])),
            *(pair("original", arm, "original-reference") for arm in doses),
        )
    raise ValueError(f"Unknown intervention: {name}")


def _arms(row):
    result = {arm["name"]: arm["path_id"] for arm in row["arms"]}
    require(len(result) == len(row["arms"]), "Repeated arm label in one plan entry")
    result.update(full=row["full_path_id"], original=row["original_path_id"])
    return result


def _rate(n, total):
    return n / total if total else None


def _slices(views):
    groups = defaultdict(set)
    for view in views:
        groups[view.visibility, "all"].add(view.view)
        if view.area is not None:
            groups[view.visibility, view.area].add(view.view)
    return groups


def _match_values(rows, plan, path_coverage):
    values = defaultdict(list)
    geometry = plan["regions"]["geometry_coverage"]
    known = plan["unique"]
    total_coverage = sum(geometry)
    for row in rows:
        for field in MATCH_FIELDS:
            observed = [abs(m[field]) for m in row["matches"] if m[field] is not None]
            if observed:
                values[f"mean_abs_{field}"].append(sum(observed) / len(observed))
                values[f"max_abs_{field}"].append(max(observed))
        for arm in row["arms"]:
            label = arm["name"]
            values[f"{label}_target_kept"].append(arm["target_kept"])
            path = arm["path_id"]
            if path not in path_coverage:
                rows_kept = known[path]
                path_coverage[path] = sum(geometry[i] for i in rows_kept) if rows_kept is not None else total_coverage
            if total_coverage:
                values[f"{label}_target_area_retained"].append(path_coverage[path] / total_coverage)
            fraction = arm["target_remove_fraction"]
            if fraction is not None:
                values[f"{label}_target_removed_fraction"].append(fraction)
    return {name: float(np.mean(items)) if not name.startswith("max_") else max(items)
            for name, items in values.items()}


@dataclass(slots=True)
class Eligibility:
    scope: tuple[Scope, ...] | None
    reasons: set[str]
    observed: bool
    match: dict


class Analysis:
    def __init__(self, threshold, band, output):
        self.threshold, self.band, self.output = threshold, band, output
        self.views = {}
        self.pieces = {}
        self.questions = set()
        self.by_question = defaultdict(Counter)
        self.annotation_gaps = Counter()
        self.coverage = defaultdict(dict)
        self.effects = defaultdict(dict)
        self.selectors = set()
        self.cohort = None

    def add(self, item):
        plan = item["plan"]
        case, pair_info = plan["case"], plan["pair"]
        visibility, pair_id = case["visibility"], plan["pair_id"]
        view_id = plan["view_id"]
        category, micro = item["category"], item["micro"]
        require(plan["schema"] == PLAN_SCHEMA and tuple(plan["seeds"]) == SEEDS,
                "Expected a manifest with the locked E002 schema and intervention seeds")
        require(view_id == case["image"] and pair_id == pair_info["pair_id"] and category == case["category"]
                and case["view"] == pair_info["camera"] and category == pair_info["category"]
                and visibility in {"visible", "normal"} and view_id == pair_info[visibility + "_view_id"]
                and case["piece"] == pair_info[visibility + "_group_id"] and type(micro) is bool
                and identified(view_id) and view_id not in self.views
                and identified(case["piece"]) and identified(category),
                "Duplicate view or inconsistent frozen view, piece, category or pair")
        locked_area = pair_info.get("visible_area_bin")
        if locked_area is not None:
            require(locked_area in {"tiny", "larger"} and (visibility == "normal" or micro == (locked_area == "tiny")),
                    "Supplied micro flag contradicts the frozen visible area bin")
        area = locked_area
        if area is None and visibility == "visible":
            area = "tiny" if micro else "larger"
        view = View(view_id, case["piece"], pair_id, category, case["view"], visibility, area)
        require(self.pieces.setdefault(view.piece, category) == category,
                "Physical object appears under two categories")
        self.views[view_id] = view
        context = (plan["cohort_sha256"], plan["design_pair_count"], case["split"], case["revision"],
                   case["annotation"], tuple(case["grid"]["shape"]), _json(plan["code_sha256"]))
        if self.cohort is None:
            self.cohort = context
        require(context == self.cohort, "Keep revisions, splits, plans, grids and annotation tiers separate")
        self.annotation_gaps.update(plan["annotation_gaps"].values())

        selectors, unique = plan["selectors"], plan["unique"]
        starts = {(s["selector"], s["divisor"]): s["path_id"] for s in plan["starts"]}
        require(selectors and len(set(selectors)) == len(selectors) and set(selectors) <= set(SELECTORS)
                and len(starts) == len(plan["starts"])
                and starts.keys() == {(s, d) for s in selectors for d in DIVISORS}
                and set(starts.values()) <= unique.keys() and "full" in unique and unique["full"] is None,
                "Original paths do not match the locked selector/budget roster")
        self.selectors.update(selectors)
        groups = {frozenset(("full", path)) for path in starts.values()}
        series = defaultdict(dict)
        for row in plan["trace"]:
            selector, divisor, name, seed = (row[key] for key in ("selector", "divisor", "name", "seed"))
            ident = selector, divisor, name
            require((selector, divisor) in starts and name in COMPARISONS and seed in SEEDS
                    and seed not in series[ident] and row["original_path_id"] == starts[selector, divisor]
                    and row["full_path_id"] == "full" and (row["reason"] is None) == bool(row["arms"]),
                    "Unexpected, duplicate or inconsistent frozen comparison entry")
            series[ident][seed] = row
            if row["reason"] is None:
                paths = frozenset(_arms(row).values())
                require(paths <= unique.keys(), "Unknown comparison arm path")
                groups.add(paths)
        require(series.keys() == {(*start, name) for start in starts for name in COMPARISONS}
                and all(set(seeds) == set(SEEDS) for seeds in series.values()),
                "Require one comparison entry per frozen seed, method and budget")

        scored, qids = {}, {}
        for question in item["questions"]:
            kind, qid = question["kind"], question["question_id"]
            require(qid not in self.questions and kind not in scored, "Repeated question ID or view/question kind")
            self.questions.add(qid)
            results, counts = question_scores(question, plan, groups, self.threshold, self.band,
                                              self.output["replay-details"])
            scored[kind] = results
            qids[kind] = qid
            self.by_question[view.visibility, kind].update(counts)
            self.by_question[view.visibility, kind]["questions"] += 1
        require("binary" in scored, "Each frozen view requires a binary question")

        path_coverage = {}
        for ident, by_seed in series.items():
            reasons = {row["reason"] for row in by_seed.values()} - {None}
            if reasons:
                self.coverage[ident][view_id] = Eligibility(None, reasons, False, {})
                continue
            self._record(view, plan, ident, [by_seed[seed] for seed in SEEDS], scored, qids, path_coverage)

    def _record(self, view, plan, ident, rows, scored, qids, path_coverage):
        selector, divisor, name = ident
        scope = tuple(Scope.from_row(row) for row in rows)
        arms_by_seed = [_arms(row) for row in rows]
        require(all(arm.keys() == arms_by_seed[0].keys() for arm in arms_by_seed) or name in CONTEXT,
                "Intervention arm labels changed across seeds")
        paths = set().union(*(arms.values() for arms in arms_by_seed))
        observed = all(paths <= results.keys() for results in scored.values())
        self.coverage[ident][view.view] = Eligibility(scope, set(), observed, _match_values(rows, plan, path_coverage))
        if name == BASELINE:
            self._baseline_cases(selector, divisor, view, arms_by_seed[0]["original"], scored, qids)
        specs = _contrast_specs(name, scope)
        for contrast in specs:
            for kind, results in scored.items():
                outcome = make_outcome(view, contrast, arms_by_seed, results)
                self.effects[ident, contrast, kind][view.view] = (scope, outcome)

    def _baseline_cases(self, selector, divisor, view, original, scored, qids):
        """Preserve both directions of strict disagreements for qualitative inspection."""
        first_rule = CORRECT.start
        for kind, results in scored.items():
            if not {"full", original} <= results.keys():
                continue
            full, short = results["full"].vector, results[original].vector
            if full[first_rule] == short[first_rule]:
                continue
            self.output["baseline-cases"](dict(view_id=view.view, question_id=qids[kind], kind=kind,
                                               visibility=view.visibility, selector=selector, divisor=divisor,
                                               original_path_id=original, full_correct=bool(full[first_rule]),
                                               original_correct=bool(short[first_rule]), full_margin=float(full[0]),
                                               original_margin=float(short[0]),
                                               full_s=float(full[1]) if kind == "binary" else None,
                                               original_s=float(short[1]) if kind == "binary" else None))

    def _coverage(self, slices, planned, full_count):
        for selector in sorted(self.selectors):
            for divisor in DIVISORS:
                for name in COMPARISONS:
                    ident = selector, divisor, name
                    options = self.coverage[ident]
                    for (visibility, area), ids in sorted(slices.items()):
                        records = [options[v] for v in sorted(ids) if v in options]
                        eligible = [r for r in records if r.scope is not None]
                        reasons = Counter(reason for r in records for reason in r.reasons)
                        if len(ids) > len(records):
                            reasons["selector-not-planned"] += len(ids) - len(records)
                        exact = Counter(_json(_scope(r.scope)) for r in eligible)
                        common = self._common_eligibility(ids, divisor, name)
                        stable_scope = sum(len(set(r.scope)) == 1 for r in eligible)
                        row = dict(selector=selector, divisor=divisor, comparison=name, visibility=visibility, area=area,
                                   n=len(ids), design_total=full_count if area == "all" else None, planned=len(records),
                                   eligible=len(eligible), excluded=len(ids) - len(eligible),
                                   eligible_rate=_rate(len(eligible), len(ids)),
                                   design_rate=_rate(len(eligible), full_count) if area == "all" else None,
                                   eligible_all_selectors=len(common), observed_all_questions=sum(r.observed for r in eligible),
                                   varying_seed_scope=len(eligible) - stable_scope,
                                   excluded_reasons=dict(sorted(reasons.items())),
                                   exact_scopes=[dict(scope=json.loads(key), n=count)
                                                 for key, count in sorted(exact.items())])
                        if area == "all":
                            pair_ids = {self.views[v].pair for v in ids if v in options and options[v].scope is not None}
                            mate_ids = {self.views[v].pair for v, item in options.items()
                                        if self.views[v].visibility != visibility and item.scope is not None}
                            row.update(eligible_pairs=len(pair_ids & mate_ids), planned_pairs=len(planned),
                                       design_pairs=full_count)
                        self.output["coverage"](row)
                        if name != BASELINE and eligible:
                            self._matching(ident, visibility, area, eligible)

    def _common_eligibility(self, roster, divisor, comparison):
        common = set(roster)
        for selector in self.selectors:
            records = self.coverage[selector, divisor, comparison]
            common.intersection_update(view for view, row in records.items() if row.scope is not None)
        return common

    def _matching(self, ident, visibility, area, records):
        by_scope = defaultdict(list)
        for rec in records:
            by_scope[rec.scope].append(rec)
        selector, divisor, name = ident
        for scope, group in by_scope.items():
            values = defaultdict(list)
            for entry in group:
                for field, value in entry.match.items():
                    values[field].append(value)
            metrics = {field: dict(n=len(items), mean=float(np.mean(items)), minimum=min(items), maximum=max(items))
                       for field, items in sorted(values.items())}
            self.output["matching"](dict(selector=selector, divisor=divisor, comparison=name,
                                         visibility=visibility, area=area, scope=_scope(scope),
                                         n=len(group), metrics=metrics))

    def _stat(self, key, candidates, subset, visibility, area, scope, *, stable_ids=None):
        (selector, divisor, comparison), contrast, kind = key
        point = [o for _, o in candidates.values() if o is not None]
        audit = stability(point)
        stable = [o for o in point if o.stable and (stable_ids is None or o.view.view in stable_ids)]
        categories = area == "all" and scope is None and contrast.role in {"baseline", "matched", "interaction"}
        first = summarize(point, contrast, kind, categories=categories)
        sensitivity = None if len(stable) == len(point) else summarize(stable, contrast, kind)
        table = "baseline" if comparison == BASELINE else "effects"
        self.output[table](dict(selector=selector, divisor=divisor, comparison=comparison, kind=kind,
                                visibility=visibility, area=area, subset=subset, scope=_scope(scope),
                                contrast=contrast.name, contrast_role=contrast.role, terms=contrast.terms,
                                eligible=len(candidates), missing_initial=len(candidates) - len(point),
                                **audit, sensitivity_n=len(stable), first=first, stable=sensitivity))

    def _effect_tables(self, slices):
        for key, candidates in sorted(self.effects.items(), key=lambda item: (item[0][0], item[0][1].name, item[0][2])):
            (_, divisor, name), contrast, kind = key
            peers = [self.effects.get(((selector, divisor, name), contrast, kind), {})
                     for selector in sorted(self.selectors)]
            for (visibility, area), roster in sorted(slices.items()):
                selected = {v: candidates[v] for v in sorted(roster & candidates.keys())}
                if not selected:
                    continue
                by_scope = defaultdict(dict)
                for v, entry in selected.items():
                    by_scope[entry[0]][v] = entry
                if name not in EXACT_ONLY:
                    self._effect_subset(key, selected, candidates, peers, visibility, area, None)
                if name != BASELINE:
                    for scope, group in by_scope.items():
                        self._effect_subset(key, group, candidates, peers, visibility, area, scope)

    def _effect_subset(self, key, own, candidates, peers, visibility, area, scope):
        _, contrast, _ = key
        self._stat(key, own, "available", visibility, area, scope)
        if len(peers) > 1:
            shared = set(own).intersection(*(p.keys() for p in peers))
            if scope is not None:
                shared = {v for v in shared if all(p[v][0] == scope for p in peers)}
            if shared:
                observed = {v for v in shared if all(p[v][1] is not None for p in peers)}
                stable = {v for v in observed if all(p[v][1].stable for p in peers)}
                subset = {v: (own[v][0], own[v][1] if v in observed else None) for v in sorted(shared)}
                self._stat(key, subset, "common-selectors", visibility, area, scope, stable_ids=stable)
        # Report both members on an identical roster of eligible physical pairs.
        # Separate intervals preserve the physical-object unit within each outcome.
        if area == "all" and contrast.role in {"baseline", "matched", "interaction", "dose-endpoint"}:
            other = {self.views[v].pair: entry for v, entry in candidates.items()
                     if self.views[v].visibility != visibility and (scope is None or entry[0] == scope)}
            linked = {v: self.views[v].pair for v in own if self.views[v].pair in other}
            if linked:
                subset, stable = {}, set()
                for v, pair_id in linked.items():
                    study, mate = own[v][1], other[pair_id][1]
                    subset[v] = (own[v][0], study if study is not None and mate is not None else None)
                    if study is not None and mate is not None and study.stable and mate.stable:
                        stable.add(v)
                self._stat(key, subset, "matched-visible-normal", visibility, area, scope, stable_ids=stable)

    def _direction_tables(self, slices):
        primary = {(*ident, kind): (spec, outcomes) for (ident, spec, kind), outcomes in self.effects.items()
                   if spec.role == "matched"}
        kinds = sorted({kind for _, _, _, kind in primary})
        for selector in sorted(self.selectors):
            for divisor in DIVISORS:
                for kind in kinds:
                    for design, comparisons in DIRECTION_FAMILIES.items():
                        family = [primary.get((selector, divisor, name, kind)) for name, _ in comparisons]
                        if any(part is None for part in family):
                            continue
                        for (visibility, area), roster in sorted(slices.items()):
                            common = roster.intersection(*(outcomes for _, outcomes in family))
                            if not common:
                                continue
                            by_scope = defaultdict(list)
                            for view in sorted(common):
                                scope = tuple(outcomes[view][0] for _, outcomes in family)
                                by_scope[scope].append(view)
                            if not any(name in EXACT_ONLY for name, _ in comparisons):
                                self._direction(selector, divisor, kind, design, visibility, area,
                                                comparisons, family, sorted(common), None)
                            for scope, eligible in by_scope.items():
                                self._direction(selector, divisor, kind, design, visibility, area,
                                                comparisons, family, eligible, scope)

    def _direction(self, selector, divisor, kind, design, visibility, area, comparisons, family, eligible, scope):
        by_view = [[outcomes[v][1] for _, outcomes in family] for v in eligible]
        available = [group for group in by_view if all(o is not None for o in group)]
        accepted = [group for group in available if all(o.stable for o in group)]
        signs = tuple(sign for _, sign in comparisons)

        def read(groups):
            concordance = defaultdict(lambda: [0, 0])
            for group in groups:
                for metric, (supports, opposes) in directional_stats(group, signs, kind).items():
                    concordance[metric][0] += supports
                    concordance[metric][1] += opposes
            members = {}
            for i, ((name, sign), (spec, _)) in enumerate(zip(comparisons, family, strict=True)):
                result = summarize([o[i] for o in groups], spec, kind)
                members[name] = dict(expected_sign=sign, effect=result.get("effects", {}))
            return dict(n=len(groups), effects=members,
                        expected_direction={key: dict(all_support=n[0], any_oppose=n[1])
                                            for key, n in sorted(concordance.items())})

        first = read(available)
        stable = read(accepted) if len(available) != len(accepted) else None
        self.output["directions"](dict(selector=selector, divisor=divisor, kind=kind, direction_family=design,
                                       visibility=visibility, area=area, eligible=len(eligible),
                                       scope=None if scope is None else {
                                           name: _scope(details) for (name, _), details
                                           in zip(comparisons, scope, strict=True)},
                                       first=first, stable=stable, stable_n=len(accepted)))

    def finish(self):
        require(self.views and self.cohort is not None, "Require a nonempty locked cohort stream")
        cohort_sha, full_count, split, revision, annotation, shape, code = self.cohort
        views = list(self.views.values())
        pair_groups = defaultdict(dict)
        for view in views:
            slots = pair_groups[view.pair]
            require(view.visibility not in slots, "More than one view of the same role in one frozen pair")
            slots[view.visibility] = view
            if len(slots) == 2:
                left, right = slots.values()
                require((left.category, left.camera) == (right.category, right.camera) and left.piece != right.piece,
                        "Same-camera matched roles must be distinct objects in the same category")
        visibility_counts = Counter(v.visibility for v in views)
        require(full_count > 0 and all(n <= full_count for n in visibility_counts.values()),
                "View roster exceeds the frozen design denominator")
        paired = {key for key, group in pair_groups.items() if len(group) == 2}
        slices = _slices(views)
        self._coverage(slices, paired, full_count)
        self._effect_tables(slices)
        self._direction_tables(slices)
        for (visibility, kind), counts in sorted(self.by_question.items()):
            self.output["replays"](dict(visibility=visibility, kind=kind, **counts))
        return dict(schema=SCHEMA, cohort_sha256=cohort_sha, split=split, revision=revision, annotation=annotation,
                    grid_shape=shape, plan_code_sha256=json.loads(code),
                    views=len(views), visibility_counts=dict(sorted(visibility_counts.items())),
                    pieces=len(self.pieces), pairs=len(paired), frozen_pairs=full_count, questions=len(self.questions),
                    selectors=[s for s in SELECTORS if s in self.selectors], divisors=DIVISORS,
                    threshold=self.threshold, band=self.band, alarm_rule="s > threshold",
                    intervention_seeds=SEEDS, replay_repeats=REPLAYS, bootstrap_draws=BOOTSTRAPS,
                    bootstrap_seed=BOOTSTRAP_SEED, question_gaps=dict(sorted(self.annotation_gaps.items())),
                    scope_gaps={"varying_seed_dose": "reported in coverage, no fixed-dose contrast"},
                    normal_geometry="paired-view-grid-without-part-registration",
                    data_unit="one view per question kind; resample whole physical objects within category")


def analyze(items, threshold, band, output: Path):
    """Consume locked E002 results and atomically publish diagnostic tables in a new directory."""
    require(finite(threshold) and finite(band) and band >= 0, "Expected a finite frozen threshold and nonnegative band")
    output = Path(output)
    require(not output.exists(), "Use a new E002 effects output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".e002-effects-", dir=output.parent) as tmp:
        root = Path(tmp) / "effects"
        root.mkdir()
        tables = ("baseline", "effects", "coverage", "matching", "directions", "replays")
        compressed = ("replay-details", "baseline-cases")
        with ExitStack() as stack:
            writers = {}
            for name in tables:
                writers[name] = _writer(stack.enter_context((root / (name + ".jsonl")).open("w", encoding="utf-8")))
            for name in compressed:
                stream = gzip.open(root / (name + ".jsonl.gz"), "wt", encoding="utf-8", compresslevel=3)
                writers[name] = _writer(stack.enter_context(stream))
            analysis = Analysis(threshold, band, writers)
            for item in items:
                analysis.add(item)
            summary = analysis.finish()
        code = ("effects.py", "effects_reads.py", "effects_stats.py")
        summary["analysis_code_sha256"] = {
            name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in code}
        summary["files"] = {path.name: {"bytes": path.stat().st_size, "sha256": _hash_file(path)}
                            for path in sorted(root.iterdir())}
        (root / "summary.json").write_text(_json(summary) + "\n", encoding="utf-8")
        require(not output.exists(), "E002 effects output directory already exists")
        root.rename(output)
    return summary


def _hash_file(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
