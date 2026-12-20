"""Audit residual row-matching imbalance using the frozen E002 manifests."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import statistics
import tempfile

from .editplan import DIVISORS, FEATURE_SHAPE, GRID
from .effects import (Analysis, BACKGROUND, BASELINE, COMPARISONS, CONTEXT, DEFECT, EXACT_ONLY,
                      MATCH_FIELDS, Scope, _arms, _contrast_specs, _hash_file, _json, _rate, _scope, _writer)
from .effects_reads import finite, require
from .effects_stats import make_outcome, stability, summarize
from .geometry import _distance
from .operators import SEEDS


SCHEMA = "e002-matchcheck-v1"
COMPARISON_NAMES = tuple(name for name in COMPARISONS if name != BASELINE)
CONTRAST_ROLES = {"matched", "dose-endpoint", "dose-vs-control", "dose-step", "interaction",
                  "context-with-defect", "context-without-defect", "defect-with-context",
                  "defect-without-context"}
NORM_SCALE = math.sqrt(FEATURE_SHAPE[1])
LIMITS = {"edge_delta": 1, "norm_delta_per_sqrt_width": 0.10, "background_distance_delta": 2,
          "defect_context_displacement": 4, "local_context_control_distance": 4,
          "far_context_distance_delta": 2}
FIELDS = (*MATCH_FIELDS, "norm_delta_per_sqrt_width", "chebyshev_displacement")


@dataclass(frozen=True, slots=True)
class Imbalance:
    seeds: int
    pairs: int
    signed: float
    absolute: float
    minimum: float
    maximum: float
    max_absolute: float


@dataclass(slots=True)
class MatchDesign:
    scope: tuple[Scope, ...]
    failures: frozenset[str]
    components: dict


def _grid_distances(plan):
    shape = tuple(plan["case"]["grid"]["shape"])
    require(shape == GRID.shape, "Match sensitivity requires the locked 24 × 24 merger grid")
    target = set(plan["regions"]["target"])
    require(target and all(type(i) is int and 0 <= i < GRID.n for i in target),
            "Require frozen target indices within the grid")
    return _distance(shape, target), target


def _match(match, name, distances, target):
    i, j = match["target"], match["ordinary"]
    require(all(type(x) is int and 0 <= x < GRID.n for x in (i, j)) and i != j,
            "Expected distinct target and ordinary indices in the frozen grid")
    h, w = GRID.shape
    yi, xi = divmod(i, w)
    yj, xj = divmod(j, w)
    edge_i, edge_j = (min(y, x, h - 1 - y, w - 1 - x) for y, x in ((yi, xi), (yj, xj)))
    dy, dx, edge, distance = (match[f] for f in MATCH_FIELDS[:4])
    norm, gap = (match[f] for f in MATCH_FIELDS[4:])
    background = name in BACKGROUND
    require(all(type(value) is int for value in (dy, dx, edge, distance))
            and (dy, dx, edge, distance) == (yj - yi, xj - xi, edge_j - edge_i, distances[j] - distances[i])
            and finite(norm) and (finite(gap) and gap > 0 if background else gap is None)
            and distances[j] >= 3, "Frozen match has inconsistent geometry, norm or cosine separation")
    displacement = max(abs(dy), abs(dx))
    values = dict(zip(FIELDS, (dy, dx, edge, distance, norm, gap, norm / NORM_SCALE, displacement), strict=True))
    checks = {"edge_delta": abs(edge), "norm_delta_per_sqrt_width": abs(values["norm_delta_per_sqrt_width"])}
    if background:
        require(distances[i] >= 3, "Background target overlaps the target or local context")
        role = "background"
        checks["background_distance_delta"] = abs(distance)
    else:
        checks["defect_context_displacement"] = displacement
        role = "defect" if i in target else "context"
        if name in DEFECT:
            require(role == "defect", "Defect intervention match must use a defect target")
        if name in CONTEXT:
            require(role == "context", "Context dose match must use a context target")
        if role == "context":
            if name.endswith("-far"):
                checks["far_context_distance_delta"] = abs(distance)
            else:
                near = 1 if name.endswith("-near1") else 2
                require(distances[i] == near, "Context match is outside its declared ring")
                checks["local_context_control_distance"] = int(distances[j])
    return role, values, {name for name, value in checks.items() if value > LIMITS[name]}


def _measure(by_seed, field):
    seeds = [[match[field] for match in group if match[field] is not None] for group in by_seed]
    seeds = [group for group in seeds if group]
    if not seeds:
        return None
    values = [value for group in seeds for value in group]
    return Imbalance(len(seeds), len(values), statistics.mean(statistics.mean(g) for g in seeds),
                     statistics.mean(statistics.mean(map(abs, g)) for g in seeds), min(values),
                     max(values), max(map(abs, values)))


def _match_design(rows, name, scope, distances, target):
    components = defaultdict(lambda: defaultdict(list))
    failures = set()
    for row in rows:
        require(row["m"] == len(row["matches"]) > 0, "Eligible row must record every frozen match")
        roles = Counter()
        for match in row["matches"]:
            role, values, errors = _match(match, name, distances, target)
            roles[role] += 1
            components[role][row["seed"]].append(values)
            failures.update(errors)
        if name.startswith("factorial-"):
            require(roles["defect"] == row["factor_rows"]["d"] > 0
                    and roles["context"] == row["factor_rows"]["c"] > 0,
                    "Factorial match slots disagree with the frozen defect/context allocation")
    measurements = {role: {field: _measure(by_seed.values(), field) for field in FIELDS}
                    for role, by_seed in sorted(components.items())}
    return MatchDesign(scope, frozenset(failures), measurements)


def _balance(records, component, field):
    measured = [m for rec in records if (m := rec.components[component][field]) is not None]
    result = {"views": len(measured), "seeds": sum(m.seeds for m in measured), "pairs": sum(m.pairs for m in measured)}
    if not measured:
        return result | dict(mean_signed=None, mean_absolute=None, minimum=None, maximum=None, max_absolute=None)
    return result | dict(mean_signed=statistics.mean(m.signed for m in measured),
                         mean_absolute=statistics.mean(m.absolute for m in measured),
                         minimum=min(m.minimum for m in measured), maximum=max(m.maximum for m in measured),
                         max_absolute=max(m.max_absolute for m in measured))


def _effect(candidates, spec, kind, *, categories=False):
    outcomes = [value for value in candidates if value is not None]
    accepted = [value for value in outcomes if value.stable]
    return dict(eligible=len(candidates), missing_initial=len(candidates) - len(outcomes), **stability(outcomes),
                first=summarize(outcomes, spec, kind, categories=categories),
                stable=None if len(outcomes) == len(accepted) else summarize(accepted, spec, kind))


def _component_names(name):
    if name in BACKGROUND:
        return ("background",)
    if name in DEFECT:
        return ("defect",)
    if name in CONTEXT:
        return ("context",)
    return ("defect", "context")


class MatchAnalysis(Analysis):
    """Use the same manifest/prompt validation and readouts as the primary effects."""

    def __init__(self, threshold, band, output):
        super().__init__(threshold, band, output | {"replay-details": lambda row: None, "replays": lambda row: None})
        self.designs = defaultdict(dict)
        self._geometry = None

    def add(self, item):
        self._geometry = _grid_distances(item["plan"])
        super().add(item)

    def _record(self, view, plan, ident, rows, scored, qids, path_coverage):
        name = ident[2]
        if name == BASELINE:
            return
        scope = tuple(Scope.from_row(row) for row in rows)
        self.designs[ident][view.view] = _match_design(rows, name, scope, *self._geometry)
        paths = [_arms(row) for row in rows]
        for contrast in _contrast_specs(name, scope):
            if contrast.role in CONTRAST_ROLES:
                for kind, results in scored.items():
                    self.effects[ident, contrast, kind][view.view] = make_outcome(view, contrast, paths, results)

    def _coverage(self, slices, planned, full_count):
        for selector in sorted(self.selectors):
            for divisor in DIVISORS:
                for name in COMPARISON_NAMES:
                    ident = selector, divisor, name
                    records = self.designs[ident]
                    exclusions = self.coverage[ident]
                    tight_roster = {v for v, r in records.items() if not r.failures}
                    common = tight_roster.intersection(*(
                        {v for v, r in self.designs[peer, divisor, name].items() if not r.failures}
                        for peer in self.selectors if peer != selector
                    ))
                    pair_counts = Counter(self.views[v].pair for v in tight_roster)
                    components = _component_names(name)
                    for visibility in ("visible", "normal"):
                        for area in ("all", "tiny", "larger"):
                            roster = slices.get((visibility, area), set())
                            eligible = {v: records[v] for v in sorted(roster & records.keys())}
                            tight = roster & tight_roster
                            missing = Counter(reason for v in roster & exclusions.keys()
                                              for reason in exclusions[v].reasons)
                            unplanned = len(roster) - len(eligible) - len(roster & exclusions.keys())
                            if unplanned:
                                missing["selector-not-planned"] = unplanned
                            group = dict(selector=selector, divisor=divisor, comparison=name,
                                         visibility=visibility, area=area)
                            self._match_group(group, None, list(eligible.values()), components,
                                              roster_views=len(roster), frozen_views=full_count if area == "all" else None,
                                              planned_views=len(roster) - unplanned,
                                              tight_rate_roster=_rate(len(tight), len(roster)),
                                              tight_rate_frozen=_rate(len(tight), full_count) if area == "all" else None,
                                              excluded_reasons=dict(sorted(missing.items())),
                                              tight_all_selectors=len(tight & common),
                                              tight_views_with_tight_mate=sum(pair_counts[self.views[v].pair] == 2
                                                                             for v in tight))
                            scopes = defaultdict(list)
                            for record in eligible.values():
                                scopes[record.scope].append(record)
                            for scope, scoped in scopes.items():
                                self._match_group(group, scope, scoped, components)

    def _match_group(self, group, scope, eligible, components, **coverage):
        tight = [rec for rec in eligible if not rec.failures]
        failures = Counter(fail for rec in eligible for fail in rec.failures)
        key = group | dict(scope=_scope(scope))
        self.output["coverage"](key | coverage | dict(eligible=len(eligible), tight=len(tight),
                                                       tight_rate_eligible=_rate(len(tight), len(eligible)),
                                                       outside_tight=len(eligible) - len(tight),
                                                       failures=dict(sorted(failures.items())),
                                                       varying_seed_scope=sum(len(set(r.scope)) > 1 for r in eligible)))
        imbalance = {subset: {component: {field: _balance(records, component, field) for field in FIELDS}
                              for component in components}
                     for subset, records in (("eligible", eligible), ("tight", tight))}
        self.output["imbalance"](key | imbalance)

    def _effect_tables(self, slices):
        for (ident, contrast, kind), outcomes in sorted(
                self.effects.items(), key=lambda item: (item[0][0], item[0][1].name, item[0][2])):
            selector, divisor, name = ident
            designs = self.designs[ident]
            for (visibility, area), roster in sorted(slices.items()):
                population = sorted(roster & designs.keys())
                # Outcomes can be absent by path. A missing question kind is an
                # independent coverage gap, so the design denominator is retained.
                if not population or (visibility, kind) not in self.by_question:
                    continue
                scopes = defaultdict(list)
                for v in population:
                    scopes[designs[v].scope].append(v)
                # A dose contrast is only defined for scopes where its two
                # prespecified labels coexist and the realized doses are fixed.
                groups = [(scope, members) for scope, members in scopes.items()
                          if contrast in _contrast_specs(name, scope)]
                if name not in EXACT_ONLY:
                    groups.insert(0, (None, population))
                for scope, members in groups:
                    tight = [v for v in members if not designs[v].failures]
                    categories = scope is None and area == "all"
                    first = _effect([outcomes.get(v) for v in members], contrast, kind, categories=categories)
                    sensitive = first if len(tight) == len(members) else _effect(
                        [outcomes.get(v) for v in tight], contrast, kind, categories=categories)
                    self.output["effects"](dict(selector=selector, divisor=divisor, comparison=name, kind=kind,
                                                visibility=visibility, area=area, scope=_scope(scope),
                                                contrast=contrast.name, contrast_role=contrast.role,
                                                terms=contrast.terms, eligible=first, tight=sensitive))

    def _direction_tables(self, slices):
        pass


def analyze(items, threshold, band, output: Path):
    """Summarize the unchanged paired contrasts on the fixed tight-match subset."""
    require(finite(threshold) and finite(band) and band >= 0, "Expected finite frozen threshold and nonnegative band")
    output = Path(output)
    require(not output.exists(), "Use a new E002 matchcheck output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".e002-matchcheck-", dir=output.parent) as tmp:
        root = Path(tmp) / "matchcheck"
        root.mkdir()
        tables = ("coverage", "imbalance", "effects")
        with ExitStack() as stack:
            streams = {name: stack.enter_context((root / (name + ".jsonl")).open("w", encoding="utf-8"))
                       for name in tables}
            analysis = MatchAnalysis(threshold, band, {name: _writer(s) for name, s in streams.items()})
            for item in items:
                analysis.add(item)
            summary = analysis.finish()
        code = ("matchcheck.py", "effects.py", "effects_reads.py", "effects_stats.py", "geometry.py")
        summary.update(schema=SCHEMA, limits=LIMITS.copy(), norm_width=FEATURE_SHAPE[1],
                       membership="Every frozen slot passes in every seed of one complete comparison plan",
                       component_sign="ordinary minus target, except target minus ordinary cosine gap",
                       analysis_code_sha256={name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                             for name in code},
                       files={path.name: {"bytes": path.stat().st_size, "sha256": _hash_file(path)}
                              for path in sorted(root.iterdir())})
        (root / "summary.json").write_text(_json(summary) + "\n", encoding="utf-8")
        require(not output.exists(), "E002 matchcheck output directory already exists")
        root.rename(output)
    return summary
