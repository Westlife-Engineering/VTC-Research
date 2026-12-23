"""Publish E002 exact-range neighbourhood C comparisons from pinned exhibit tables."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory


LIMIT = 840_000
KINDS = ("binary", "type", "location")
SELECTORS = ("uniform", "visionselector", "s0")
ZONES = ("context-dose-near1", "context-dose-near2", "context-dose-far")
SIDES = ("visible", "normal")
SLICES = ("available", "common-selectors", "matched-visible-normal", "tight", "tight-common")
DOSE_ROLES = ("dose-endpoint", "dose-vs-control", "dose-step", "original-reference")
SEEDS = (42, 43, 44)
LABELS = {"pilot": "先导", "design": "设计组", "review": "复核组"}
EXAMPLE_RULE = ("Use near1 or near2, available / first and at least two physical objects in each batch. "
                "Prefer complete trajectories, then maximize the smaller n and then total n. "
                "Break ties by zone, selector, decreasing K, M, offset and dose vector.")
TOL = 1e-7


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as f:
        return sha256_file(f)


def sha256_file(f):
    digest = sha256()
    for block in iter(lambda: f.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def pin(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)


def integer(value):
    check(type(value) is int or isinstance(value, str) and re.fullmatch(r"[0-9]+", value),
          f"Invalid count {value!r}")
    value = int(value)
    check(value >= 0, f"Negative count {value}")
    return value


def number(value, *, optional=False, bounds=(-math.inf, math.inf)):
    if optional and value in ("", None):
        return None
    check(type(value) in (float, int, str) and value != "", f"Missing or invalid number {value!r}")
    value = float(value)
    check(math.isfinite(value) and bounds[0] <= value <= bounds[1], f"Out of range {value}")
    return value


def compact(value):
    if isinstance(value, (dict, tuple, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
    return format(value, ".10g") if isinstance(value, float) else value


def index(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        check(k not in result, f"Duplicate input key {k}")
        result[k] = row
    return result


class Exhibit:
    def __init__(self, root, digest, label):
        self.root, self.digest, self.label = root.resolve(), digest, label
        path = self.root / "manifest.json"
        check(pin(digest) and sha(path) == digest, f"Wrong exhibit manifest SHA-256 at {root}")
        self.manifest = json.loads(path.read_bytes())
        m = self.manifest
        check(m["schema"] == "e002-exhibit-v1" and pin(m["calibration_sha256"]), "Unknown exhibit")
        sources = index(m["sources"], lambda r: r["method"])
        check(set(sources) in ({"effects"}, {"effects", "matchcheck"}), "Expected main exhibit")
        self.source = s = sources["effects"]
        self.has_match = "matchcheck" in sources
        check(s["schema"] == "e002-effects-v1" and pin(s["cohort_sha256"])
              and tuple(s["intervention_seeds"]) == SEEDS and s["divisors"] == [3, 8]
              and s["bootstrap_draws"] == 2000 and s["bootstrap_seed"] == 42
              and set(s["selectors"]) <= set(SELECTORS)
              and 0 < len(set(s["selectors"])) == len(s["selectors"]), "Unrecognized dose protocol")
        number(s["threshold"])
        number(s["band"], bounds=(0, math.inf))
        n = integer(s["pairs"])
        frozen = integer(s["frozen_pairs"])
        check(0 < n <= frozen and s["views"] == 2 * n
              and s["visibility_counts"] == dict.fromkeys(SIDES, n), "Invalid panel roster")
        check(label in LABELS and s["split"] == ("sealed-review" if label == "review" else "design")
              and (label != "design" or n == frozen) and (label != "pilot" or n < frozen),
              "Batch label disagrees with the exhibit roster")
        if self.has_match:
            match = sources["matchcheck"]
            fields = ("cohort_sha256", "views", "pairs", "frozen_pairs", "split", "selectors",
                      "threshold", "band", "bootstrap_draws", "bootstrap_seed", "intervention_seeds",
                      "divisors", "visibility_counts")
            check(all(match[key] == s[key] for key in fields), "Matchcheck metadata mismatch")
        selected = {"coverage", "dose", "tight", "tight-common", "common-coverage"}
        self.files = {}
        for name, entry in m["files"].items():
            table = name.rpartition("-")[0]
            if table in selected:
                check(re.fullmatch(r"[a-z-]+-\d{2,}\.csv", name) and pin(entry["sha256"]),
                      f"Invalid shard entry {name}")
                self.files[name] = entry

    def table(self, table, *, required=False):
        names = [name for name in self.files if name.rpartition("-")[0] == table]
        names.sort(key=lambda name: int(name.rpartition("-")[2][:-4]))
        check([int(n.rpartition("-")[2][:-4]) for n in names] == list(range(1, len(names) + 1)),
              f"Missing or duplicate {table} shard")
        count = 0
        columns = None
        for name in names:
            path = self.root / name
            spec = self.files[name]
            with path.open("rb") as f:
                check(os.fstat(f.fileno()).st_size == integer(spec["bytes"])
                      and sha256_file(f) == spec["sha256"], f"Changed exhibit shard {name}")
                f.seek(0)
                reader = csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline=""), strict=True)
                header = reader.fieldnames or []
                check(header and len(set(header)) == len(header) and (columns is None or columns == header),
                      f"Invalid {table} header")
                columns = header
                for row in reader:
                    check(None not in row and None not in row.values(), f"Invalid CSV row in {name}")
                    count += 1
                    yield row
        check(count == integer(self.manifest["rows"].get(table, 0)) and (not required or count),
              f"Wrong {table} row count")


@dataclass(frozen=True, order=True)
class Group:
    selector: str
    k: int
    zone: str
    visibility: str

    @classmethod
    def read(cls, row, source):
        d = integer(row["divisor"])
        check(row["selector"] in source["selectors"] and d in source["divisors"]
              and row["comparison"] in ZONES and row["visibility"] in SIDES and row["area"] == "all",
              "Invalid intervention stratum")
        return cls(row["selector"], 576 // d, row["comparison"], row["visibility"])

    def record(self):
        return dict(selector=self.selector, k=self.k, comparison=self.zone, visibility=self.visibility)


@dataclass(frozen=True, order=True)
class Scope:
    m: int
    offset: int
    doses: tuple[int, ...]

    @classmethod
    def read(cls, group, m, offset, doses, orig, treated, swaps):
        m, offset = integer(m), integer(offset)
        check(0 < m <= group.k and 0 <= offset <= group.k - m
              and (integer(orig), integer(treated), integer(swaps)) == (group.k, group.k, m),
              "Invalid fixed-K dose capacity")
        nominal = sorted({0, 1, (m + 1) // 2, m})
        want = [[f"dose-{i}", offset + i] for i in nominal]
        check(type(doses) is list and all(type(pair) is list and len(pair) == 2
              and type(pair[1]) is int for pair in doses) and doses == want, "Invalid realized dose vector")
        return cls(m, offset, tuple(offset + i for i in nominal))

    @property
    def labels(self):
        return tuple(f"dose-{d - self.offset}" for d in self.doses)

    def record(self, k):
        return dict(m=self.m, offset=self.offset, small_pool=int(self.m <= 2),
                    true_zero=int(self.offset == 0), doses=self.doses,
                    fractions=tuple(float(compact(d / k)) for d in self.doses))


def coverage(exhibit):
    fields = ("planned", "eligible", "excluded", "varying_seed_scope", "observed_all_questions",
              "eligible_all_selectors", "eligible_pairs")
    rows = {}
    for r in exhibit.table("coverage", required=True):
        if r["comparison"] not in ZONES or r["area"] != "all":
            continue
        g = Group.read(r, exhibit.source)
        counts = {field: integer(r[field]) for field in fields}
        n, eligible = integer(r["n"]), counts["eligible"]
        why = json.loads(r["excluded_reasons"])
        check(g not in rows and n == exhibit.source["visibility_counts"][g.visibility]
              and integer(r["design_total"]) == exhibit.source["frozen_pairs"]
              and eligible <= counts["planned"] <= n and counts["excluded"] == n - eligible
              and all(counts[f] <= eligible for f in fields[3:])
              and isinstance(why, dict) and all(0 < integer(v) <= n - eligible for v in why.values())
              and (not n - eligible or sum(why.values()) >= n - eligible), f"Invalid coverage for {g}")
        rows[g] = g.record() | dict(roster=n, frozen=integer(r["design_total"]), **counts, excluded_reasons=why)
    s = exhibit.source
    want = {Group(a, 576 // d, z, v) for a in s["selectors"] for d in s["divisors"] for z in ZONES for v in SIDES}
    check(set(rows) == want, "Incomplete intervention coverage grid")
    return rows


def amount(value, n=1):
    # Upstream CSV rounds to ten significant digits.
    return number(value, bounds=(-TOL, n + TOL))


def estimate(row, source, metric, n, draws, bounded=False):
    bounds = (-1 - TOL, 1 + TOL) if bounded else (-math.inf, math.inf)
    effects = [number(row[metric + suffix], optional=True, bounds=bounds) for suffix in ("", "_lo", "_hi")]
    raw = json.loads(row[source]) if row[source] else []
    if not n:
        check(effects == [None] * 3 and raw == [], f"Unexpected empty-pool estimate {metric}")
        return dict(before=None, after=None, delta=None, lo=None, hi=None)
    check(isinstance(raw, list) and len(raw) == 2, f"Missing paired arms {metric}")
    before, after = [amount(v) if bounded else number(v) for v in raw]
    delta, lo, hi = effects
    check(delta is not None and math.isclose(delta, after - before, rel_tol=TOL, abs_tol=TOL)
          and ((lo is None and hi is None and draws == 0) or (draws > 0 and lo is not None and
               hi is not None and lo <= hi)), f"Inconsistent estimate or interval {metric}")
    return dict(before=before, after=after, delta=delta, lo=lo, hi=hi)


def interval_status(n, lo, hi):
    if not n:
        return "no-data"
    if lo is None:
        return "unavailable"
    if hi - lo <= 1e-10:
        return "degenerate"
    if lo > 1e-10:
        return "positive"
    if hi < -1e-10:
        return "negative"
    return "covers-zero"


def read_contrast(row, table, exhibit, coverage_rows):
    g = Group.read(row, exhibit.source)
    k, role, subset, phase = integer(row["k"]), row["contrast_role"], row["subset"], row["phase"]
    kind = row["kind"]
    allowed_subsets = SLICES[:3] if table == "dose" else (table,)
    check(k == g.k and role in DOSE_ROLES and subset in allowed_subsets and phase in ("first", "stable")
          and kind in KINDS and all(not row[f] for f in ("by_seed", "factor_d", "factor_c")),
          "Unexpected dose effect cell")
    scope = Scope.read(g, row["dose_m"], row["offset"], json.loads(row["doses"]), row["original_rows"],
                       row["treated_rows"], row["swaps"])
    terms = json.loads(row["terms"])
    check(type(terms) is list and len(terms) == 2 and all(type(t) is list and len(t) == 2 for t in terms)
          and [t[1] for t in terms] == [-1, 1], "Wrong paired terms")
    before, after = [term[0] for term in terms]
    labels = scope.labels
    allowed = {
        "dose-endpoint": {(labels[0], labels[-1])},
        "dose-vs-control": {(labels[0], endpoint) for endpoint in labels[1:-1]},
        "dose-step": set(zip(labels[1:-1], labels[2:])),
        "original-reference": {("original", endpoint) for endpoint in labels},
    }
    check((before, after) in allowed[role] and row["contrast"] == f"{after}-vs-{before}"
          and (subset != "matched-visible-normal" or role == "dose-endpoint")
          and (subset == "available" or role in ("dose-endpoint", "dose-vs-control")),
          "Unexpected contrast role or terms")
    fields = ("eligible", "missing_initial", "first_n", "stable_n", "sensitivity_n", "missing_replay", "unstable",
              "n", "pieces", "draws")
    counts = {key: integer(row[key]) for key in fields}
    truth_gap = integer(row["missing_truth"]) if subset in ("tight", "tight-common") else None
    n, draws = counts["n"], counts["draws"]
    check(counts["first_n"] + counts["missing_initial"] + (truth_gap or 0) == counts["eligible"]
          and counts["eligible"] <= coverage_rows[g]["eligible"]
          and 0 <= counts["sensitivity_n"] <= counts["stable_n"] <= counts["first_n"]
          and max(counts["missing_replay"], counts["unstable"]) <= counts["first_n"] - counts["stable_n"]
          <= counts["missing_replay"] + counts["unstable"]
          and counts["pieces"] <= n and (counts["pieces"] > 0) == (n > 0)
          and draws in (0, exhibit.source["bootstrap_draws"]) and (draws == 0 or counts["pieces"] >= 2)
          and n == counts["first_n" if phase == "first" else "sensitivity_n"]
          and (phase != "stable" or n < counts["first_n"]), "Invalid contrast denominators")
    binary = kind == "binary"
    metric = "alarm_tau" if binary else "correct_strict"
    arms = "arms_tau_alarm" if binary else "arms_strict_correct"
    main = estimate(row, arms, metric, n, draws, bounded=True)
    margin = estimate(row, "arms_margin", "margin", n, draws)
    s = estimate(row, "arms_s", "s", n, draws) if binary else dict.fromkeys(main)
    tr = ("new_yes_tau", "removed_yes_tau", "both_yes_tau", "neither_yes_tau") if binary else (
        "wrong_to_right_strict", "right_to_wrong_strict", "both_right_strict", "both_wrong_strict")
    up, down, both, neither = [amount(row[key], n) if n else None for key in tr]
    if n:
        check(abs(up + down + both + neither - n) <= TOL * n and
              abs((up - down) / n - main["delta"]) <= TOL and
              abs((down + both) / n - main["before"]) <= TOL and
              abs((up + both) / n - main["after"]) <= TOL, "Inconsistent paired transfer counts")
    scope_eligible = counts.pop("eligible")
    truth_eligible = scope_eligible - (truth_gap or 0)
    if n:
        status = "ok"
    elif phase == "stable":
        status = "no-stable-pairs"
    elif truth_eligible:
        status = "no-initial-pairs"
    else:
        status = "no-truth" if scope_eligible else "no-edit-eligibility"
    data = g.record() | scope.record(k) | dict(kind=kind, subset=subset, phase=phase, role=role,
               from_arm=before, to_arm=after, from_dose=scope.doses[labels.index(before)] if before in labels else None,
               to_dose=scope.doses[labels.index(after)], status=status,
               scope_eligible=scope_eligible, truth_eligible=truth_eligible, **counts,
               missing_truth=truth_gap, metric=metric, **main,
               interval=interval_status(n, main["lo"], main["hi"]),
               **{f"margin_{key}": value for key, value in margin.items()},
               **{f"s_{key}": value for key, value in s.items()}, up=up, down=down, both=both, neither=neither)
    return (g, scope, subset, kind, phase), before, after, data


def dose_cells(exhibit, coverage_rows):
    cells = defaultdict(dict)
    for table in ("dose", "tight", "tight-common"):
        for row in exhibit.table(table):
            if row["comparison"] not in ZONES or row["area"] != "all":
                continue
            key, before, after, data = read_contrast(row, table, exhibit, coverage_rows)
            check((before, after) not in cells[key], f"Duplicate dose contrast {key}")
            cells[key][before, after] = data
    for key, edges in list(cells.items()):
        g, scope, subset, kind, phase = key
        endpoint = scope.labels[0], scope.labels[-1]
        if phase == "stable":
            for edge, row in edges.items():
                first = cells.get((*key[:-1], "first"), {}).get(edge)
                check(first is not None and all(row[f] == first[f] for f in
                      ("truth_eligible", "first_n", "sensitivity_n", "missing_initial",
                       "missing_replay", "unstable", "stable_n")), f"Unmatched stable phase {key}")
        else:
            check(endpoint in edges, f"Missing dose endpoint {key}")
        if subset in ("tight", "tight-common"):
            continue
        reference = cells.get((g, scope, subset, "binary", "first"), {}).get(endpoint)
        check(reference is not None, f"Missing exact-scope binary eligibility {key}")
        for row in edges.values():
            gap = reference["truth_eligible"] - row["truth_eligible"]
            check(gap >= 0 and (kind != "binary" or gap == 0), f"Unexpected question eligibility {key}")
            row.update(scope_eligible=reference["truth_eligible"], missing_truth=gap)

    # An eligible exact binary range can still have no questions of another kind.
    for (g, scope, subset, kind, phase), edges in list(cells.items()):
        if kind != "binary" or phase != "first" or subset not in SLICES[:3]:
            continue
        endpoint = scope.labels[0], scope.labels[-1]
        ref = edges[endpoint]
        for question in KINDS[1:]:
            key = (g, scope, subset, question, "first")
            if key in cells:
                continue
            data = dict.fromkeys(ref) | (g.record() | scope.record(g.k))
            data.update(kind=question, subset=subset, phase="first", role="dose-endpoint",
                        from_arm=endpoint[0], to_arm=endpoint[1], from_dose=scope.doses[0],
                        to_dose=scope.doses[-1], status="no-truth", scope_eligible=ref["truth_eligible"],
                        truth_eligible=0, first_n=0, missing_initial=0,
                        missing_truth=ref["truth_eligible"], n=0, pieces=0, draws=0,
                        metric="correct_strict", interval="no-data")
            cells[key][endpoint] = data
    return cells


def scoped_capacity(exhibit, coverage_rows):
    records = defaultdict(Counter)
    seen = set()
    for row in exhibit.table("common-coverage", required=exhibit.has_match):
        if row["comparison"] not in ZONES or row["area"] != "all":
            continue
        eligible = json.loads(row["eligible_by_selector"])
        tight = json.loads(row["tight_by_selector"])
        check(set(eligible) == set(tight) == set(exhibit.source["selectors"]), "Wrong exact matching roster")
        raw = json.loads(row["scope"]) if row["scope"] else None
        for selector, count in eligible.items():
            g = Group.read(row | {"selector": selector}, exhibit.source)
            n = integer(count)
            check(integer(row["roster_views"]) == coverage_rows[g]["roster"]
                  and integer(tight[selector]) <= n <= coverage_rows[g]["eligible"], "Invalid exact coverage")
            if raw is None:
                check(n == 0, "Missing capacity for eligible views")
                continue
            by_seed = raw.get("by_seed")
            if by_seed is None:
                spans = [raw] * len(SEEDS)
            else:
                check(set(by_seed) == set(map(str, SEEDS)), "Wrong exact matching seeds")
                spans = [by_seed[str(seed)] for seed in SEEDS]
            scopes = tuple(Scope.read(g, s["dose_m"], s["dose_offset"], s["doses"], s["original_rows"],
                                     s["treated_rows"], s["swaps"]) for s in spans)
            for s, scope in zip(spans, scopes, strict=True):
                check(s["true_zero_dose"] is (scope.offset == 0) and
                      set(s["dose_fractions"]) == set(scope.labels) and all(
                          abs(number(s["dose_fractions"][label], bounds=(0, 1)) - d / g.k) <= TOL
                          for label, d in zip(scope.labels, scope.doses, strict=True)),
                      "Inconsistent exact coverage doses")
            check((g, scopes) not in seen and (by_seed is None) == (len(set(scopes)) == 1),
                  "Duplicate or incorrectly stratified exact coverage")
            seen.add((g, scopes))
            if n:
                records[g][scopes] = n
    return records


def zero_audit(exhibit, coverage_rows, cells):
    fixed = defaultdict(Counter)
    for (g, scope, subset, kind, phase), edges in cells.items():
        if (subset, kind, phase) == ("available", "binary", "first"):
            fixed[g][(scope,) * len(SEEDS)] = edges[scope.labels[0], scope.labels[-1]]["scope_eligible"]
    exact = scoped_capacity(exhibit, coverage_rows)
    output = []
    for g, row in sorted(coverage_rows.items()):
        total, varying = row["eligible"], row["varying_seed_scope"]
        observed = fixed[g]
        check(sum(observed.values()) == total - varying, f"Fixed-scope roster mismatch {g}")
        zero_fixed = sum(n for spans, n in observed.items() if not spans[0].offset)
        all_known = not varying or exhibit.has_match
        if exhibit.has_match:
            counts = exact[g]
            check(sum(counts.values()) == total and Counter({s: n for s, n in counts.items() if len(set(s)) == 1})
                  == observed, f"Coverage, dose and matchcheck disagree {g}")
        else:
            counts = observed
        zeros = {i: sum(n for spans, n in counts.items() if sum(s.offset == 0 for s in spans) == i)
                 for i in range(len(SEEDS) + 1)}
        all_zero = zeros[3] if all_known else None
        output.append(row | dict(fixed_scope=total - varying, fixed_true_zero=zero_fixed,
                      zero_all_three=all_zero, zero_exactly_two=zeros[2] if all_known else None,
                      zero_exactly_one=zeros[1] if all_known else None, zero_none=zeros[0] if all_known else None,
                      unresolved_zero=varying if not all_known else 0,
                      zero_rate_roster=all_zero / row["roster"] if all_known else None,
                      zero_rate_eligible=all_zero / total if all_known and total else None,
                      zero_evidence="binary+exact-matchcheck" if exhibit.has_match else
                      "binary-fixed-complete" if all_known else "binary-fixed-only"))
    return output


def span_status(key, edges):
    _, scope, subset, _, phase = key
    labels = scope.labels
    endpoint = edges.get((labels[0], labels[-1]))
    if endpoint is None or not endpoint["n"]:
        return "no-endpoint", ()
    if len(labels) == 2:
        return "two-doses", ()
    if phase != "first":
        return "stable-overlap-unproven", ()
    if subset == "matched-visible-normal":
        return "endpoint-only-export", ()

    references = [edges.get((labels[0], name)) for name in labels[1:]]
    if any(r is None for r in references):
        return "missing-dose-contrast", ()
    # effects/matchcheck build every dose comparison for the same known-truth
    # eligibility set in this scope. Full coverage then implies identical IDs.
    if any(r["missing_initial"] or r["n"] != endpoint["n"] or r["truth_eligible"] != endpoint["truth_eligible"]
           or r["missing_truth"] != endpoint["missing_truth"] for r in references):
        return "all-dose-overlap-unproven", ()
    fields = ("before", "margin_before", "s_before")
    for r in references:
        check(all(r[f] is None and endpoint[f] is None or
                  math.isclose(r[f], endpoint[f], abs_tol=TOL, rel_tol=TOL) for f in fields),
              f"Inconsistent shared low-dose arms {key}")
    if subset == "available":
        for lo, hi, left, right in zip(labels[1:-1], labels[2:], references[:-1], references[1:], strict=True):
            r = edges.get((lo, hi))
            check(r is not None and r["n"] == endpoint["n"] and not r["missing_initial"],
                  f"Inconsistent adjacent dose roster {key}")
            for field in ("", "margin_", "s_"):
                if left[field + "after"] is not None:
                    check(math.isclose(left[field + "after"], r[field + "before"], abs_tol=TOL, rel_tol=TOL)
                          and math.isclose(right[field + "after"], r[field + "after"], abs_tol=TOL, rel_tol=TOL),
                          f"Inconsistent adjacent dose arms {key}")
    return "complete", references


def summarize(cells):
    endpoints, trajectories, contrasts = {}, {}, []
    for key, edges in sorted(cells.items()):
        _, scope, subset, _, phase = key
        labels = scope.labels
        endpoint = edges.get((labels[0], labels[-1]))
        if endpoint is None:
            contrasts.extend(edges.values())
            continue
        quality, points = span_status(key, edges)
        endpoints[key] = endpoint | {"trajectory": quality}
        if subset == "matched-visible-normal":
            g, *tail = key
            mate = Group(g.selector, g.k, g.zone, "normal" if g.visibility == "visible" else "visible")
            paired = cells.get((mate, *tail), {}).get((labels[0], labels[-1]))
            check(paired is not None and all(paired[f] == endpoint[f] for f in
                  ("scope_eligible", "truth_eligible", "n", "missing_truth", "missing_initial", "sensitivity_n")),
                  f"Visible–normal paired coverage differs {key}")
        if quality == "complete":
            trajectories[key] = points
        contrasts.extend(row for row in edges.values() if row["role"] != "dose-endpoint")
    return endpoints, trajectories, contrasts


def trajectory_points(key, points):
    g, scope, subset, kind, phase = key
    for i, (dose, source) in enumerate(zip(scope.doses, [points[0], *points], strict=True)):
        # The minimum is the reference. Its change is identically zero, with
        # no separately estimated delta interval.
        side = "after" if i else "before"
        yield g.record() | scope.record(g.k) | dict(kind=kind, subset=subset, phase=phase,
              n=source["n"], pieces=source["pieces"], dose=dose, fraction=dose / g.k, arm=scope.labels[i],
              value=source[side], delta=source["delta"] if i else 0,
              lo=source["lo"] if i else None, hi=source["hi"] if i else None,
              margin=source["margin_" + side], margin_delta=source["margin_delta"] if i else 0,
              margin_lo=source["margin_lo"] if i else None, margin_hi=source["margin_hi"] if i else None,
              s=source["s_" + side], s_delta=source["s_delta"] if i else (0 if kind == "binary" else None),
              s_lo=source["s_lo"] if i else None, s_hi=source["s_hi"] if i else None)


class Tables:
    def __init__(self, dest):
        self.dest = dest
        dest.mkdir()
        self.files, self.counts = {}, {}

    def write(self, table, rows):
        columns, part, seen = None, 0, 0
        fp, path = None, None
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        try:
            for row in rows:
                if columns is None:
                    columns = tuple(row)
                    writer.writerow(columns)
                    header = buffer.getvalue().encode("utf-8")
                    buffer.seek(0)
                    buffer.truncate()
                check(set(row) == set(columns), f"Changed output columns for {table}")
                writer.writerow(compact(row[k]) for k in columns)
                line = buffer.getvalue().encode("utf-8")
                buffer.seek(0)
                buffer.truncate()
                check(len(header) + len(line) < LIMIT, f"Oversized output row for {table}")
                if fp is None or fp.tell() + len(line) >= LIMIT:
                    if fp is not None:
                        fp.close()
                        self.track(path)
                    part += 1
                    path = self.dest / f"{table}-{part:02d}.csv"
                    fp = path.open("xb")
                    fp.write(header)
                fp.write(line)
                seen += 1
        finally:
            if fp is not None:
                fp.close()
        if path is not None:
            self.track(path)
        self.counts[table] = seen

    def track(self, path):
        size = path.stat().st_size
        check(size < LIMIT, f"Oversized deliverable {path.name}")
        self.files[path.name] = dict(bytes=size, sha256=sha(path))


def paired_rows(left, right, base):
    columns = sorted((left or right).keys() - base.keys())
    result = dict(base)
    for prefix, record in (("design", left), ("review", right)):
        result[prefix + "_range_present"] = int(record is not None)
        result.update({f"{prefix}_{key}": record.get(key) if record is not None else None for key in columns})
    return result


def compare_tables(dest, batches):
    tables = Tables(dest)
    left, right = batches
    slots = set(left.endpoints) | set(right.endpoints)
    endpoints = []
    for key in sorted(slots):
        g, scope, subset, kind, phase = key
        base = g.record() | scope.record(g.k) | dict(subset=subset, kind=kind, phase=phase)
        endpoints.append(paired_rows(left.endpoints.get(key), right.endpoints.get(key), base))
    tables.write("endpoints", endpoints)
    for_coverage = [index(b.coverage, lambda row: (row["selector"], row["k"], row["comparison"], row["visibility"]))
                    for b in batches]
    tables.write("coverage", (paired_rows(for_coverage[0].get(k), for_coverage[1].get(k),
                 dict(zip(("selector", "k", "comparison", "visibility"), k, strict=True)))
                 for k in sorted(set(for_coverage[0]) | set(for_coverage[1]))))

    def aligned_trajectories():
        for key in sorted(set(left.trajectories) | set(right.trajectories)):
            group, scope, subset, kind, phase = key
            rows = [{r["dose"]: r for r in trajectory_points(key, b.trajectories[key])}
                    if key in b.trajectories else {} for b in batches]
            for actual in scope.doses:
                base = group.record() | scope.record(group.k) | dict(subset=subset, kind=kind, phase=phase,
                       dose=actual, fraction=actual / group.k)
                yield paired_rows(rows[0].get(actual), rows[1].get(actual), base)

    tables.write("trajectories", aligned_trajectories())
    return tables


@dataclass
class Batch:
    exhibit: Exhibit
    coverage: list
    endpoints: dict
    trajectories: dict
    contrasts: list

    @classmethod
    def read(cls, root, digest, label):
        exhibit = Exhibit(root, digest, label)
        roster = coverage(exhibit)
        cells = dose_cells(exhibit, roster)
        audit = zero_audit(exhibit, roster, cells)
        return cls(exhibit, audit, *summarize(cells))

    def write(self, dest):
        tables = Tables(dest)
        tables.write("coverage", self.coverage)
        tables.write("endpoints", self.endpoints.values())
        tables.write("other-pairs", self.contrasts)
        tables.write("trajectories", (point for k, points in self.trajectories.items()
                                     for point in trajectory_points(k, points)))
        return tables


def example_key(batches, visibility, kind):
    common = set.intersection(*(set(batch.endpoints) for batch in batches))
    ranked = []
    for key in common:
        g, scope, subset, question, phase = key
        if g.zone not in ZONES[:2] or (g.visibility, subset, question, phase) != (visibility, "available", kind, "first"):
            continue
        endpoints = [batch.endpoints[key] for batch in batches]
        if any(r["pieces"] < 2 for r in endpoints):
            continue
        counts = [r["n"] for r in endpoints]
        whole = all(key in batch.trajectories for batch in batches)
        rank = (not whole, -min(counts), -sum(counts), ZONES.index(g.zone), SELECTORS.index(g.selector),
                -g.k, scope.m, scope.offset, scope.doses)
        ranked.append((rank, key))
    return min(ranked)[1] if ranked else None


def examples(batches):
    return {(side, kind): example_key(batches, side, kind) for side in SIDES for kind in KINDS}


def write_examples(tables, batches, chosen):
    rows = []
    for (side, kind), key in chosen.items():
        for batch in batches:
            row = dict(batch=batch.exhibit.label, visibility=side, kind=kind)
            if key is None:
                row.update(dict.fromkeys(("selector", "k", "comparison", "m", "offset", "small_pool",
                                          "true_zero", "doses", "fractions", "n", "pieces")))
                row["figure"] = "no-exact-range-with-two-pieces"
            else:
                g, scope, *_ = key
                endpoint = batch.endpoints[key]
                row.update(g.record() | scope.record(g.k))
                row.update(n=endpoint["n"], pieces=endpoint["pieces"],
                           figure="trajectory" if all(key in b.trajectories for b in batches) else "endpoint")
            rows.append(row)
    tables.write("examples", rows)


def plot(dest, batches, chosen, fonts):
    if not any(chosen.values()):
        return
    check(fonts is not None, "Specify the existing Chinese fonts using --fonts or IVT_FONTS")
    from curve_figures import configure
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    configure(fonts)
    selectors = {"uniform": "均匀选格", "visionselector": "VisionSelector", "s0": "逐格 S0"}
    for side in SIDES:
        keys = {kind: key for (vis, kind), key in chosen.items() if vis == side and key is not None}
        if not keys:
            continue
        task = {"binary": "共同阈值检出率" if side == "visible" else "共同阈值误报率",
                "type": "严格类型正确率", "location": "严格定位正确率"}
        color = "#007B68" if side == "visible" else "#A44C1D"
        fig, axes = plt.subplots(len(keys), len(batches), squeeze=False, sharey="row",
                                 figsize=(7 if len(batches) == 1 else 11.6, 2 + 2.9 * len(keys)), dpi=145)
        fig.subplots_adjust(left=.09, right=.97, bottom=.98 / fig.get_figheight(),
                            top=1 - 1.39 / fig.get_figheight(), hspace=.76, wspace=.23)
        label = "可见缺陷图" if side == "visible" else "正常图假干预"
        fig.text(.075, 1 - .23 / fig.get_figheight(), f"{label}的邻域 C 剂量", va="top", weight="bold", size=17)
        fig.text(.075, 1 - .65 / fig.get_figheight(),
                 "纵轴为同图相对最低剂量的差（百分点）。竖线为配对 95% 区间，缺区间时只画点。",
                 va="top", size=10)
        fig.text(.075, .24 / fig.get_figheight(),
                 "剂量档等距列出，标注 C 行数及占 K 比例。按覆盖选范围。有线段时各档来自同一组实物。",
                 color="#47627A", size=9.5)
        for (kind, key), panels in zip(keys.items(), axes, strict=True):
            g, scope, *_ = key
            ring = {"context-dose-near1": "第一圈", "context-dose-near2": "第二圈",
                    "context-dose-far": "远处部件"}[g.zone]
            connected = all(key in b.trajectories for b in batches)
            for batch, ax in zip(batches, panels, strict=True):
                endpoint = batch.endpoints[key]
                points = list(trajectory_points(key, batch.trajectories[key])) if connected else [
                    {"dose": scope.doses[0], "delta": 0, "lo": None, "hi": None},
                    {"dose": scope.doses[-1], "delta": endpoint["delta"], "lo": endpoint["lo"], "hi": endpoint["hi"]}]
                doses = [p["dose"] for p in points]
                x = list(range(len(points)))
                y = [100 * p["delta"] for p in points]
                ax.axhline(0, color="#8194A4", lw=.9, ls="--")
                ax.plot(x, y, color=color, marker="o", linestyle="-" if connected else "none", lw=1.55, ms=5)
                for i, p in enumerate(points):
                    if p["lo"] is not None:
                        ax.vlines(i, 100 * p["lo"], 100 * p["hi"], lw=1.2, color=color, alpha=.65)
                ax.set_title(f"{LABELS[batch.exhibit.label]}  ·  {task[kind]}\n"
                             f"{ring} / {selectors[g.selector]} / K={g.k} / M={scope.m} / {endpoint['pieces']} 件",
                             loc="left", size=10.5, linespacing=1.45)
                ax.set_xticks(x, [f"{d}\n{d / g.k:.1%}" for d in doses])
                ax.set_xlim(-.38, len(x) - .62)
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.yaxis.grid(color="#DFE8EE", lw=.75)
                ax.tick_params(labelsize=9, pad=4)
                ax.set_axisbelow(True)
            bottom, top = panels[0].get_ylim()
            if top - bottom < 2:
                panels[0].set_ylim(min(-1, bottom), max(1, top))
        path = dest.dest / f"{side}.png"
        fig.savefig(path, metadata={"Software": "E002 dose summary"})
        plt.close(fig)
        dest.track(path)


def publish(batches, dest, fonts, tables_only):
    check(not dest.exists(), "Use a new dose-summary directory")
    chosen = examples(batches)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dose-summary-", dir=dest.parent) as tmp:
        root = Path(tmp) / "summary"
        root.mkdir()
        outputs = {b.exhibit.label: b.write(root / b.exhibit.label) for b in batches}
        if len(batches) == 2:
            outputs["comparison"] = compare_tables(root / "comparison", batches)
        figures = Tables(root / "figures")
        write_examples(figures, batches, chosen)
        if not tables_only:
            plot(figures, batches, chosen, fonts)
        outputs["figures"] = figures
        sources = {b.exhibit.label: dict(manifest=str(b.exhibit.root / "manifest.json"),
                   manifest_sha256=b.exhibit.digest, cohort_sha256=b.exhibit.source["cohort_sha256"],
                   calibration_sha256=b.exhibit.manifest["calibration_sha256"],
                   evidence_sha256=b.exhibit.source.get("evidence_sha256"),
                   source_summary_sha256=b.exhibit.source.get("summary_sha256"),
                   threshold=b.exhibit.source["threshold"], band=b.exhibit.source["band"],
                   consumed_shards=b.exhibit.files)
                   for b in batches}
        receipt = dict(schema="e002-dose-summary-v1", sources=sources, script_sha256=sha(Path(__file__)),
                       example_rule=EXAMPLE_RULE, tables_only=tables_only,
                       files={f"{directory}/{name}": value for directory, out in outputs.items()
                              for name, value in out.files.items()},
                       rows={directory: out.counts for directory, out in outputs.items()})
        (root / "manifest.json").write_text(json.dumps(receipt, sort_keys=True, indent=2, allow_nan=False) + "\n",
                                            encoding="utf-8")
        check(not dest.exists(), "Dose-summary directory already exists")
        root.rename(dest)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exhibit", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Pinned exhibit manifest SHA-256")
    parser.add_argument("--batch", choices=LABELS, required=True)
    parser.add_argument("--review-exhibit", type=Path)
    parser.add_argument("--review-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fonts", type=Path, default=os.environ.get("IVT_FONTS"))
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    if bool(args.review_exhibit) != bool(args.review_sha256) or args.review_exhibit and args.batch != "design":
        parser.error("provide both review arguments with --batch design")
    try:
        first = Batch.read(args.exhibit, args.sha256, args.batch)
        batches = [first]
        if args.review_exhibit:
            second = Batch.read(args.review_exhibit, args.review_sha256, "review")
            a, b = first.exhibit, second.exhibit
            fields = ("divisors", "selectors", "threshold", "band", "intervention_seeds", "bootstrap_draws",
                      "bootstrap_seed", "analysis_code_sha256", "plan_code_sha256")
            check(a.manifest["calibration_sha256"] == b.manifest["calibration_sha256"]
                  and a.source["cohort_sha256"] != b.source["cohort_sha256"]
                  and all(a.source[key] == b.source[key] for key in fields),
                  "Design and review must be distinct cohorts with the same locked dose protocol")
            batches.append(second)
        receipt = publish(batches, args.output, args.fonts, args.tables_only)
    except (ValueError, TypeError, OSError, KeyError, csv.Error) as error:
        parser.exit(2, f"{error}\n")
    print(sha(args.output / "manifest.json"), json.dumps(receipt["rows"], sort_keys=True))


if __name__ == "__main__":
    main()
