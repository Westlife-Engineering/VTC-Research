"""Trace each deletion denominator and the background direction families to verified E002 aggregates."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from ivt.spec import sha, put, stable
from . import exhibit
from .effects import DIRECTION_FAMILIES
from .effects_reads import require


def interval_status(ci, sign):
    if not ci:
        return "no-interval"
    lo, hi = ci
    require(lo <= hi and sign in (-1, 1), "Invalid interval")
    if hi-lo <= 1e-10:
        return "degenerate"
    if min(lo*sign, hi*sign) > 1e-10:
        return "supports"
    if max(lo*sign, hi*sign) < -1e-10:
        return "opposes"
    return "inconclusive"


def joint_status(states):
    if states and all(x == "supports" for x in states):
        return "supports"
    if states and all(x == "opposes" for x in states):
        return "opposes"
    return "not-established"


def contrast(row):
    return (row["selector"], row["divisor"])


def focus(row):
    return (row["comparison"] == "defect-remove" and row["visibility"] == "visible"
            and row["area"] == "all" and row.get("kind", "location") == "location"
            and row.get("contrast", "target-vs-ordinary") == "target-vs-ordinary"
            and row.get("subset", "available") == "available")


def indexed(rows):
    out = {}
    for r in rows:
        if focus(r) and r.get("scope") is None:
            key = contrast(r)
            require(key not in out, "Duplicate primary row")
            out[key] = r
    return out


def read_metric(stat):
    if not stat or not stat["n"]:
        return None, None, None
    y = stat["effects"]["correct_strict"]
    return y["mean"], y.get("ci95"), y.get("class_macro")


def check_denominators(record, effect, match):
    roster, edit = record["n"], record["eligible"]
    first = effect["first"] if effect else dict(pieces=0, n=0)
    require(roster == record["planned"] and record["observed_all_questions"] == edit
            and first["pieces"] == first["n"] <= edit <= roster, "Incomplete edit coverage")
    if effect:
        require(effect["eligible"] == first["n"] and effect["missing_initial"] == 0
                and effect["missing_replay_n"] == 0, "Missing initial or required replay")
    if match:
        ref = match["eligible"]
        require(ref["eligible"] == edit and ref["missing_truth"] == edit-first["n"]
                and ref["with_truth"] == first["n"] and ref["missing_initial"] == 0
                and ref["first"]["n"] == first["n"] and
                read_metric(ref["first"])[:2] == read_metric(first)[:2], "Matching denominator or effect changed")
    else:
        # Neither analyzer must materialize a question row when all edited views
        # lack a location truth. The coverage records stay independently auditable.
        require(effect is None, "Missing audit of observed location outcomes")
    return dict(visible=roster, edit_eligible=edit, no_target_question=edit-first["n"],
                comparable=first["n"], pieces=first["pieces"], stable=effect["stable_n"] if effect else 0,
                truth_source="coverage-and-match" if match else "coverage-no-question-rows")


def primary(tables, baseline, cover, all_effects, checked, matches):
    rows = []
    for key, record in sorted(cover.items()):
        h, d = key
        info = dict(selector=h, k=576//d)
        effect = all_effects.get(key)
        match = checked.get(key)
        numbers = check_denominators(record, effect, match)
        first = effect["first"] if effect else {}
        strict = first.get("transitions", {}).get("strict", {})
        value, ci, macro = read_metric(first)
        sensitivity, _, _ = read_metric((effect["stable"] or first) if effect else None)
        tight = match["tight"]["first"] if match else None
        tight_mean, tight_ci, _ = read_metric(tight)
        if effect:
            exhibit.validate_effect(effect, first)
        categories = first.get("pieces_by_category", {})
        require(sum(categories.values()) == numbers["pieces"] and set(categories) <= set(baseline),
                "Physical denominators disagree")
        for name, count in sorted(baseline.items()):
            n = categories.get(name, 0)
            measure = first.get("effects", {}).get("correct_strict", {}).get("by_category", {}).get(name)
            require(0 <= n <= count and (measure["n"] if measure else 0) == n, "Inconsistent class support")
            tables.add("primary-classes", dict(**info, category=name, visible=count, comparable=n,
                                              delta=measure["mean"] if measure else None))
        scope_table = {stable(i["scope"]): i["n"] for i in record["exact_scopes"]}
        observed = {}
        for group in matches[key]:
            token = stable(group["scope"])
            require(token not in observed, "Duplicate matching stratum")
            observed[token] = group["n"]
            for metric, data in sorted(group["metrics"].items()):
                tables.add("primary-matching", dict(**info, scope=group["scope"], eligible=group["n"],
                                                   metric=metric, **data))
        require(scope_table == observed and sum(observed.values()) == numbers["edit_eligible"],
                "Unaccounted editing scope")
        result = dict(**info, **numbers, classes_zero=len(baseline)-len(categories),
                      classes_one=sum(x == 1 for x in categories.values()),
                      classes_multiple=sum(x > 1 for x in categories.values()), delta=value, macro=macro,
                      gained=strict.get("wrong_to_right"), lost=strict.get("right_to_wrong"),
                      ordinary=strict.get("reference_correct"),
                      target=(strict["reference_correct"] + strict["net"]) if strict else None,
                      lo=ci[0] if ci else None, hi=ci[1] if ci else None, direction=interval_status(ci, -1),
                      stable_delta=sensitivity, tight_n=tight["n"] if tight else 0,
                      tight_delta=tight_mean, tight_lo=tight_ci[0] if tight_ci else None,
                      tight_hi=tight_ci[1] if tight_ci else None)
        rows.append(result)
        tables.add("primary", result)
    return rows


def backgrounds(tables, rows):
    catalogue = defaultdict(dict)
    for r in rows:
        name = r["direction_family"]
        if (not name.startswith("background-") or r["area"] != "all"
                or r["kind"] not in ("location", "type") or r["visibility"] != "visible"):
            continue
        key = (r["selector"], r["divisor"], r["kind"], name)
        token = stable(r["scope"])
        require(token not in catalogue[key], "Duplicate background member scope")
        catalogue[key][token] = (r["eligible"], r["first"]["n"], r["stable_n"])
        for phase in ("first", "stable"):
            entry = r[phase]
            if entry is None:
                continue
            counts = entry["expected_direction"].get("strict", {})
            require(not entry["n"] or counts, "Missing strict background direction counts")
            values = []
            for operation, sign in DIRECTION_FAMILIES[name]:
                member = entry["effects"][operation]
                require(member["expected_sign"] == sign, "Changed background contrast sign")
                m = member["effect"]["correct_strict"] if entry["n"] else {"mean": None}
                ci = m.get("ci95")
                values.append(dict(operation=operation, sign=sign, delta=m["mean"],
                                   lo=ci[0] if ci else None, hi=ci[1] if ci else None,
                                   direction=interval_status(ci, sign)))
            verdict = joint_status([x["direction"] for x in values])
            for value in values:
                tables.add("background-groups", dict(selector=r["selector"], k=576//r["divisor"],
                           kind=r["kind"], family=name, scope=r["scope"], phase=phase, n=entry["n"],
                           eligible=r["eligible"], stable_n=r["stable_n"],
                           all_support=counts.get("all_support"), any_oppose=counts.get("any_oppose"),
                           family_result=verdict, **value))
    return catalogue


def background_coverage(tables, selectors, catalogue):
    """Include families with no common task. Avoid recounting the pooled fixed-size row."""
    for h in selectors:
        for d in (3, 8):
            for kind in ("location", "type"):
                for family in ("background-fixed-remove-and-reverse", "background-fixed-full-and-short"):
                    group = catalogue.get((h, d, kind, family), {})
                    raw = [n for scope, n in group.items() if scope != "null"]
                    counts = tuple(sum(v[i] for v in raw) for i in range(3))
                    require(group.get("null", counts) == counts, "Exact scopes do not recover the fixed family")
                    require(0 <= counts[2] <= counts[1] <= counts[0], "Background denominators do not nest")
                    state = ("no-common-comparison" if not raw else "no-complete-readouts" if not counts[1]
                             else "no-stable-readouts" if not counts[2] else "observed")
                    tables.add("background-coverage", dict(selector=h, k=576//d, kind=kind, family=family,
                               exact_groups=len(raw), eligible=counts[0], n=counts[1], stable_n=counts[2],
                               status=state))


def run(args):
    first, main_records = exhibit.verify(args.effects, args.sha256, "effects")
    other, checked_records = exhibit.verify(args.match, args.match_sha256, "matchcheck")
    require(main_records == checked_records and all(first[k] == other[k] for k in
            ("cohort_sha256", "selectors", "pairs", "questions", "threshold", "band", "split")),
            "Unmatched primary and sensitivity receipts")
    baseline = [r["first"]["pieces_by_category"] for r in exhibit.records(args.effects, "baseline")
                if r["visibility"] == "visible" and r["area"] == "all" and r["kind"] == "binary"
                and r["scope"] is None and r["subset"] == "available"]
    require(baseline and all(x == baseline[0] for x in baseline) and sum(baseline[0].values()) == first["pairs"],
            "Wrong baseline roster")
    cover = indexed(exhibit.records(args.effects, "coverage"))
    cross = indexed(exhibit.records(args.match, "coverage"))
    effects = indexed(exhibit.records(args.effects, "effects"))
    audited = indexed(exhibit.records(args.match, "effects"))
    matches = defaultdict(list)
    for row in exhibit.records(args.effects, "matching"):
        if focus(row):
            matches[contrast(row)].append(row)
    require(set(cover) == {(x, d) for x in first["selectors"] for d in (3, 8)}
            and (set(effects) | set(audited) | set(matches)) <= set(cover), "Missing primary panel")
    require(cross.keys() == cover.keys() and all(cross[k]["eligible"] == r["eligible"]
            and cross[k]["roster_views"] == r["n"] for k, r in cover.items()),
            "Edit coverage differs between analysis paths")
    require(not args.output.exists(), "New output required")
    with TemporaryDirectory(dir=args.output.parent) as folder:
        root = Path(folder) / "out"
        tables = exhibit.Tables(root)
        try:
            core = primary(tables, baseline[0], cover, effects, audited, matches)
            catalogue = backgrounds(tables, exhibit.records(args.effects, "directions"))
            background_coverage(tables, first["selectors"], catalogue)
        finally:
            tables.finish()
        by_arm = {(r["selector"], r["k"]): r["direction"] for r in core}
        columns = [dict(selector=h, k=k, direction=by_arm[h, k]) for h in ("visionselector", "s0")
                   for k in (192, 72)]
        learnt = [r["direction"] for r in columns]
        report = dict(schema="e002-primary-audit-v1", provenance="local-measurement", split=first["split"],
                      scope=main_records["scope"], frozen_pairs=first["frozen_pairs"], columns=columns,
                      pairs=first["pairs"], cohort_sha256=first["cohort_sha256"], sources=[args.sha256, args.match_sha256],
                      script_sha256=sha(Path(__file__)), exhibit_sha256=sha(Path(exhibit.__file__)),
                      four_directions=learnt, within_panel=joint_status(learnt), tables=tables.files, rows=tables.rows)
        put(root/"summary.json", report)
        root.rename(args.output)
    print(sha(args.output/"summary.json"), report["within_panel"], report["rows"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("--effects", "--match", "--output"):
        parser.add_argument(name, type=Path, required=True)
    for name in ("--sha256", "--match-sha256"):
        parser.add_argument(name, required=True)
    run(parser.parse_args())
