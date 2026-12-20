"""Descriptive geometry and original-answer cross-tabs, before the matched edits."""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ivt import estimates
from ivt.spec import digest, put, sha
from . import auto_joint, receipts, editplan, effects_reads
from .effects_reads import read_result, replay_changes, require

METHODS = ("uniform", "visionselector", "s0")
BUDGETS = (192, 72)
OUTCOMES = ("type", "location", "both", "tau")


def geometry(regions, selected):
    keep = set(selected)
    target = set(regions.target)
    zones = [target, set(regions.near1), set(regions.near2)]
    coverage = np.array(regions.coverage)
    require(coverage.shape == (576,) and np.isfinite(coverage).all() and
            np.all((0 <= coverage) & (coverage <= 1)) and set(np.flatnonzero(coverage)) == target and target,
            "D and mask differ")
    require(len(keep) == len(selected) and len(keep) in BUDGETS and
            set(range(576)).issuperset(keep.union(*zones)) and
            len(set().union(*zones)) == sum(map(len, zones)), "bad original or overlapping regions")
    d, c1, c2 = (len(keep & zone) for zone in zones)
    return dict(hit=int(d > 0), intact=int(d == len(target)), recall=d/len(target),
                area=math.fsum(coverage[i] for i in sorted(keep))/math.fsum(coverage),
                target=len(target), d=d, c1=c1, c2=c2, other=len(keep)-d-c1-c2)


def outcomes(questions, paths, path, threshold, band):
    results, stable = {}, {}
    for q in questions:
        kind, label, truth = q["kind"], tuple(q["labels"]), q["truth"]
        require(kind in {"type", "location", "binary"} and kind not in results, "invalid question set")
        if kind == "binary":
            require(truth == "Yes", "only visible defect views are analyzed")
        def read(row):
            return read_result(row, label, truth, paths[path], (24, 24), threshold, band)
        first = read(q["answers"][path])
        copies = [read(row) for row in q["replays"].get(path, [])]
        stable[kind] = not replay_changes(first, copies, kind == "binary")
        results[kind] = first.answers[2 if kind == "binary" else 0] == truth
    require({"type", "binary"}.issubset(results), "missing type or binary")
    for table in (results, stable):
        table["tau"] = table.pop("binary")
        if "location" in table:
            table["both"] = table["location"] and table["type"]
    return results, stable


def collect(panel, items, threshold, band):
    rows, quick = [], {}
    for item in items:
        plan = item["plan"]
        name = plan["view_id"]
        image = panel.images[name]
        if image["visibility"] != "visible":
            continue
        regions = editplan._visible_regions(panel.root, image)
        recorded = plan["regions"]
        require(all(sorted(getattr(regions, k)) == recorded[k] for k in ("target", "near1", "near2")) and
                np.array_equal(regions.coverage, recorded["coverage"]), "frozen geometry changed")
        paths = plan["unique"]
        reference, full_stable = outcomes(item["questions"], paths, "full", threshold, band)
        selections = {}
        for start in plan["starts"]:
            path = start["path_id"]
            method, size = start["selector"], 576//start["divisor"]
            require(len(paths[path]) == size and (method, size) not in selections, "starting sets changed")
            selections[method, size] = paths[path]
            correct, stable = outcomes(item["questions"], paths, path, threshold, band)
            rows.append(dict(view=name, category=item["category"], tiny=item["micro"], selector=method, k=size,
                             reference=reference, correct=correct,
                             stable={key: stable[key] and full_stable[key] for key in stable},
                             **geometry(regions, selections[method, size])))
        require(set(selections) == {(m, k) for m in METHODS for k in BUDGETS}, "incomplete selectors")
        if not panel.sealed and name in panel.quick:
            quick[name] = (item["category"], item["micro"], sorted(regions.target), selections)
    return rows, [quick[name] for name in panel.roster if name in quick]


def aggregate(rows, expected):
    features, answers = [], []
    for selector in METHODS:
        for k in BUDGETS:
            pool = sorted((r for r in rows if (r["selector"], r["k"]) == (selector, k)), key=lambda r: r["view"])
            require({r["view"] for r in pool} == expected and len(pool) == len(expected), "unpaired views")
            for scope in ("all", "tiny", "larger"):
                subset = [r for r in pool if scope == "all" or r["tiny"] == (scope == "tiny")]
                info = dict(selector=selector, k=k, scope=scope, views=len(subset))
                if not subset:
                    features.append(info)
                    continue
                names = ("hit", "intact", "recall", "area", "target", "d", "c1", "c2", "other")
                x = np.array([[r[f] for f in names] for r in subset])
                cats = [r["category"] for r in subset]
                mean = x.mean(0)
                require(math.isclose(sum(mean[-4:]), k), "allocation changed")
                macro = np.mean([x[np.array(cats) == c].mean(0) for c in sorted(set(cats))], 0)
                row = info | dict(categories=len(set(cats)))
                for name, xs in (("", mean), ("_macro", macro)):
                    row.update({key + name: val for key, val in zip(names, xs, strict=True)})
                # A single view per stratum makes a stratified bootstrap degenerate.
                if len(set(cats)) < len(subset):
                    w = estimates.cluster_counts(cats, repeats=2000, seed=42)
                    lo, hi = np.quantile(w @ x / len(subset), (.025, .975), axis=0)
                    for key, a, b in zip(names, lo, hi, strict=True):
                        row.update({key+"_lo": a, key+"_hi": b})
                features.append(row)
                for exposure in ("all", "none", "partial", "complete"):
                    def eligible(r):
                        state = "complete" if r["intact"] else ("partial" if r["hit"] else "none")
                        return exposure in ("all", state)
                    eligible_rows = [r for r in subset if eligible(r)]
                    for metric in OUTCOMES:
                        use = [r for r in eligible_rows if metric in r["correct"]]
                        moves = Counter((r["reference"][metric], r["correct"][metric]) for r in use)
                        pp, pm, mp, mm = (moves[a, b] for a, b in [(1,1), (1,0), (0,1), (0,0)])
                        require(pp + pm + mp + mm == len(use), "non-binary event")
                        answers.append(info | dict(retained=exposure, eligible=len(eligible_rows), metric=metric,
                            n=len(use), stable_n=sum(r["stable"][metric] for r in use), full=pp+pm, original=pp+mp,
                            both_right=pp, lost=pm, gained=mp, both_wrong=mm, failed=mm+pm))
    return dict(coverage=features, outcomes=answers)


def extract(args):
    require(__debug__ and tuple(args.selectors) == METHODS and args.final_sha256 and args.receipts_evidence
            and not args.output.exists(), "require the locked three-selector study and a new output")
    listing = args.runs.read_bytes()
    proof = auto_joint._source_proof(args, sha(args.runs))
    jobs = [line.strip() for line in listing.decode().splitlines() if line.strip()]
    require(jobs and len(set(jobs)) == len(jobs) and args.runs.read_bytes() == listing, "run list changed")
    panel, threshold, band = receipts.reviewed_panel(args.panel, args.panel_sha256, METHODS, args.final_sha256,
                                                     args.calibration_sha256, args.prelock_sha256)
    require((args.e001_runs is None) == panel.sealed == bool(args.prelock_sha256)
            and (not panel.sealed or args.scope == "all"), "wrong study split")
    ref, original = (None, []) if panel.sealed else receipts.originals(args.e001_runs)
    names = panel.selected(args.scope, 0, 1)
    ledger, evidence = {}, []
    items = receipts.collect(jobs, panel, METHODS, threshold, band, args.calibration_sha256,
                             args.final_sha256, ref, ledger, evidence, names)
    rows, quick = collect(panel, items, threshold, band)
    counts = dict(jobs=evidence, e001=original, comparisons=ledger, images=len(names))
    require(all(digest(v) == digest(proof.get(k)) for k, v in counts.items()), "source evidence changed")
    expected = {name for name in names if panel.images[name]["visibility"] == "visible"}
    require(2*len(expected) == len(names) and len(quick) == (0 if panel.sealed else 4), "pair coverage")
    return aggregate(rows, expected), quick, panel, threshold


def main(argv=None):
    parser = auto_joint._parser()
    parser.add_argument("--fonts", type=Path, help="also draw all four visible development quick views")
    args = parser.parse_args(argv)
    tables, quick, panel, threshold = extract(args)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        out = Path(tmp)/"geometry"
        for name, rows in tables.items():
            estimates.csv_write(out/(name+".csv"), rows)
        code = [Path(f.__file__) for f in (receipts, auto_joint, editplan, effects_reads, estimates)] + [Path(__file__)]
        if args.fonts:
            require(not panel.sealed and args.scope == "quick", "draw only the original quick cohort")
            from . import selection_figures
            selection_figures.draw_grid(out, quick, args.fonts)
            code.append(Path(selection_figures.__file__))
        put(out/"evidence.json", dict(schema="e002-baseline-geometry-v1", provenance="local-measurement",
             scope=args.scope, sealed=panel.sealed, cohort_sha256=panel.sha, effects=args.receipts_evidence_sha256,
             bootstrap_draws=2000, bootstrap_seed=42, threshold=threshold, final=args.final_sha256,
             calibration=args.calibration_sha256, prelock=args.prelock_sha256,
             code={f.name: sha(f) for f in code}, tables={f.name: sha(f) for f in sorted(out.iterdir())}))
        out.rename(args.output)
    print("evidence", sha(args.output/"evidence.json"))


if __name__ == "__main__":
    main()
