"""Read registered E001/E002 evidence for the exploratory MCQ decomposition."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
import csv
from dataclasses import dataclass
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import binary_shift
from diagnostics import choice_scores, effects_reads, questions, receipts
from diagnostics.operators import SEEDS
from ivt import estimates
from ivt.spec import E1, digest, put, sha
import panel_release as panels
from real_eval import scoring
from real_eval.stimuli import LABELS

check = panels.check
CORE = tuple(scoring.CORE_ARMS)
E001_PIN = "314b6185ef81dad0ddcf7d59a2440f935d855ac6186fb721a583f52703b3ccd3"
BASE = "full-vs-original"
EDITS = ("defect-remove", "defect-add")
COMMON = {"uniform": "uniform", "visionselector": "vs", "s0": "s0"}
KINDS = ("type", "location")
SIDES = ("visible", "normal")
HERE = Path(__file__).resolve().parent


@dataclass(frozen=True, order=True)
class Cell:
    arm: str
    comparison: str
    side: str
    kind: str


def load_originals(listing, proof, panel):
    if listing is None:
        check(not proof["e001"] and panel.sealed, "missing reference list")
        return None, None
    pin = sha(listing)
    ids = [r["run_id"] for r in proof["e001"]]
    folders = [f for f in scoring.resolve_runs([], [listing]) if f.name in ids]
    check([d.name for d in folders] == ids and len(ids) == len(set(ids)) and not panel.sealed
          and pin == sha(listing), "E001 roster changed")
    originals, evidence = {}, []
    frozen = receipts.Cohort()
    check(panel.sha == frozen.sha, "design lock changed")
    for folder in folders:
        run = scoring.load_run(folder, frozen, {"original"})
        evidence.append(run.receipt)
        for (qid, variant, edge, arm, proj), row in run.answers.items():
            if proj == "last" and arm in CORE:
                check((qid, arm) not in originals and variant == "original" and edge == 672,
                      "repeated answer or unexpected input")
                originals[qid, arm] = row
    check(digest(evidence) == digest(proof["e001"]) and len(CORE) == 21
          and set(originals) == {(q, a) for q in panel.questions for a in CORE},
          "missing E001 arm, question or receipt")
    return originals, pin


def edited_paths(plan, side):
    """Yield original paths and all three matched seed paths, even when some are ineligible."""
    starts = {(r["selector"], r["divisor"]): r["path_id"] for r in plan["starts"]}
    check(len(starts) == len(plan["starts"]) == 6
          and set(starts) == {(s, d) for s in COMMON for d in (3, 8)}, "invalid selector roster")
    trace = {}
    for row in plan["trace"]:
        if row["name"] not in EDITS:
            continue
        key = row["selector"], row["divisor"], row["name"], row["seed"]
        check(key not in trace and row["original_path_id"] == starts[key[:2]]
              and row["full_path_id"] == "full", "inconsistent intervention trace")
        trace[key] = row
    for (selector, d), path in starts.items():
        tag = f"{COMMON[selector]}-{d}"
        yield tag, BASE, [("full", path)]
        if side == "normal":
            continue
        for comparison in EDITS:
            pairs = []
            for seed in SEEDS:
                row = trace[selector, d, comparison, seed]
                if row["reason"] is None:
                    lookup = {a["name"]: a["path_id"] for a in row["arms"]}
                    check(len(row["arms"]) == 2 and set(lookup) == {"ordinary", "target"},
                          "expected matched and target edits")
                    pairs.append((lookup["ordinary"], lookup["target"]))
                else:
                    check(not row["arms"], "ineligible edit has nonempty arms")
            yield tag, comparison, pairs if len(pairs) == len(SEEDS) else []


def row_count(arm):
    if arm == "full":
        return 576
    if arm.startswith("resize-"):
        return {"resize-0.5": 144, "resize-0.67": 256, "resize-0.8": 361, "resize-0.9": 484}[arm]
    return 576 // int(arm.rsplit("-", 1)[1])


def read_all(items, panel, original):
    truth = receipts.unique(panel.rows("questions"), lambda r: r["question_id"])
    counts, asked, eligible, data = Counter(), Counter(), Counter(), defaultdict(dict)
    seen, qids = set(), set()
    for item in items:
        plan, category = item["plan"], item["category"]
        piece, side = plan["case"]["piece"], plan["case"]["visibility"]
        check(piece not in seen and side in SIDES and plan["pair"][side+"_group_id"] == piece,
              "input grouping mismatch")
        seen.add(piece)
        counts[side] += 1
        options = {}
        for q in item["questions"]:
            name, kind = q["question_id"], q["kind"]
            check(name not in qids and truth[name]["view_id"] == plan["view_id"]
                  and truth[name]["answer"] == q["truth"] and kind not in options, "duplicate or misaligned truth")
            qids.add(name)
            if kind in KINDS:
                options[kind] = q
                asked[side, kind] += 1
        arms = list(edited_paths(plan, side))
        if original is not None:
            common = {tag for tag, comp, _ in arms if comp == BASE}
            arms.extend((arm, BASE, [("full", arm)]) for arm in CORE if arm not in common and arm != "full")
        for arm, comp, paths in arms:
            if not paths:
                continue
            eligible[arm, comp, side] += 1
            for kind, q in options.items():
                cell = Cell(arm, comp, side, kind)
                name = q["question_id"]
                def read(path, k):
                    result = original[name, path] if path in CORE and path != "full" else q["answers"][path]
                    check(result["k"] == k and result["projection"] == "last"
                          and result["reference_n"] == 0 and tuple(q["labels"]) == LABELS[kind],
                          "wrong budget, readout, reference or menu")
                    return choice_scores.score(result, q["labels"], truth[name], side)
                check(piece not in data[cell], "piece repeated in comparison")
                data[cell][piece] = (category, [(read(a, 576 if comp == BASE else row_count(arm)),
                                                 read(b, row_count(arm))) for a, b in paths])
    check(qids == truth.keys() and set(counts) == set(SIDES) and all(n == panel.n for n in counts.values())
          and all(asked[s, "type"] == panel.n for s in SIDES), "incomplete frozen question set")
    return counts, asked, eligible, data


def breakdown(source, design):
    counts, asked, eligible, data = source
    shared = [f"{s}-{d}" for s in COMMON.values() for d in (3, 8)]
    arms = list(dict.fromkeys(shared + ([x for x in CORE if x != "full"] if design else [])))
    output, transitions = [], []
    for arm in arms:
        for comp in ((BASE, *EDITS) if arm in shared else (BASE,)):
            for side in (SIDES if comp == BASE else ("visible",)):
                for kind in KINDS:
                    cell = Cell(arm, comp, side, kind)
                    seeds = len(SEEDS) if comp in EDITS else 1
                    cases = data.pop(cell, {})
                    values, matrix = choice_scores.summarize(cases, side == "visible", seeds)
                    e = eligible[arm, comp, side]
                    meta = dict(arm=arm, k=row_count(arm), comparison=comp, side=side, kind=kind,
                                seeds=seeds, views=counts[side], no_truth=counts[side]-asked[side, kind],
                                eligible=e, eligible_no_truth=e-len(cases),
                                ineligible_with_truth=asked[side, kind]-len(cases))
                    check(0 <= meta["eligible_no_truth"] <= meta["no_truth"]
                          and meta["ineligible_with_truth"] >= 0 and e <= counts[side], "broken denominator")
                    output.append({**meta, **values})
                    transitions.append({**meta, "n": len(cases), **matrix})
    check(not data, "unreported arms")
    return output, transitions


def verify_effects(rows, root, table):
    shared = {(s, 576//d): f"{t}-{d}" for s, t in COMMON.items() for d in (3, 8)}
    wanted = {(r["arm"], r["comparison"], r["side"], r["kind"]): r for r in rows if r["arm"] in shared.values()}
    panels.check_files(root, {f: v for f, v in table["files"].items() if f.startswith(("baseline-qa-", "effects-qa-"))})
    for family in ("baseline-qa", "effects-qa"):
        for r in panels.rows(root, table, family):
            comp = r["comparison"]
            if (comp not in (BASE, *EDITS) or r["phase"] != "first" or r["area"] != "all"
                    or r["contrast_role"] != ("baseline" if comp == BASE else "matched")
                    or r["subset"] != "available" or comp in EDITS and r["visibility"] != "visible"
                    or r["kind"] not in KINDS):
                continue
            key = shared[r["selector"], int(r["k"])], comp, r["visibility"], r["kind"]
            got = wanted.pop(key)
            check(got["n"] == int(r["n"]) == int(r["eligible"]), "wrong paired QA denominator")
            if got["n"]:
                correct = json.loads(r["arms_strict_correct"])
                valid = json.loads(r["arms_strict_valid"])
                expected = [*correct, 1-valid[0], 1-valid[1],
                            float(r["wrong_to_right_strict"]), float(r["right_to_wrong_strict"])]
                keys = ("ref_correct", "correct", "ref_invalid", "invalid", "gained", "lost")
                check(all(math.isclose(got[k], v, rel_tol=0., abs_tol=1e-7) for k, v in zip(keys, expected, strict=True)),
                      f"strict generation or transition counts changed for {key}")
    check(not any(row["n"] for row in wanted.values()), "unverified E002 outcomes")


def verify_e001(rows):
    root = E1 / "results/real-quality"
    meta = panels.pinned(root / "provenance.json", E001_PIN)
    part, = meta["tables"]["quality"]
    check(part["file"] == "quality.csv" and sha(root / part["file"]) == part["sha256"], "E001 quality changed")
    strict = {}
    with (root / part["file"]).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if (row["cohort"], row["projection"], row["edge"], row["rule"]) != ("design", "last", "672", "generated"):
                continue
            if row["kind"] in KINDS and row["slice"] in SIDES:
                key = (row["arm"], row["slice"], row["kind"])
                check(key not in strict, "duplicate original result")
                strict[key] = row
    check(len(strict) == len(CORE) * 4, "incomplete E001 evidence")
    checked = set()
    for row in rows:
        if row["comparison"] != BASE:
            continue
        for arm, prefix in (("full", "ref_"), (row["arm"], "")):
            if arm not in CORE:
                continue
            key = (arm, row["side"], row["kind"])
            expected = strict[key]
            check(row["n"] == int(expected["n"]) and all(
                math.isclose(row[prefix + name] * row["n"], int(expected[column]), rel_tol=0., abs_tol=1e-8)
                for name, column in (("invalid", "invalid"), ("correct", "correct"), ("specific", "defect_concept"))),
                f"changed E001 generation totals {key}")
            checked.add(key)
    check(checked == strict.keys(), "unverified E001 rows")


def execute(args):
    check(__debug__ and not args.output.exists() and not args.output.is_symlink(), "need a new CPU output directory")
    proof, table, jobs, endpoint, _ = binary_shift.locked_inputs(args)
    methods = tuple(table["selectors"])
    panel, threshold, band = receipts.reviewed_panel(args.panel, args.panel_sha256, methods, endpoint,
                                                   proof["calibration"], args.prelock_sha256)
    check((threshold, band) == (table["threshold"], table["band"]) and panel.n == table["pairs"]
          and panel.sealed == bool(args.prelock_sha256), "panel mismatch")
    originals, pin = load_originals(args.e001_runs, proof, panel)
    ledger, evidence = {}, []
    items = receipts.collect(jobs, panel, methods, threshold, band, proof["calibration"], endpoint,
                             originals, ledger, evidence, panel.selected("all", 0, 1))
    with redirect_stdout(StringIO()):
        source = read_all(items, panel, originals)
    check(digest(evidence) == digest(proof["jobs"]) and digest(ledger) == digest(proof["comparisons"]),
          "job verification changed")
    if originals:
        check(len(ledger) == 5 and all(c["n"] == len(panel.questions) and
              all(v == 0 for k, v in c.items() if k != "n") for c in ledger.values()),
              "shared arms must be identical to use a single Full reference")
    results, transitions = breakdown(source, originals is not None)
    verify_effects(results, Path(args.tables[0]), table)
    if originals:
        verify_e001(results)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        folder = Path(tmp) / "tables"
        folder.mkdir()
        estimates.csv_write(folder / "choices.csv", results)
        estimates.csv_write(folder / "transitions.csv", transitions)
        code = [__file__, choice_scores.__file__, receipts.__file__, effects_reads.__file__, questions.__file__,
                binary_shift.__file__, panels.__file__, scoring.__file__, estimates.__file__]
        manifest = dict(schema="e002-choice-v1", provenance="local-measurement", split=table["split"],
                        processor="Qwen2.5-VL-7B-Instruct", ids="A..I:32..40", projection="last",
                        effects=args.effects[1], tables_sha256=args.tables[1], runs_sha256=proof["runs_sha256"],
                        prelock_sha256=args.prelock_sha256, panel_sha256=args.panel_sha256, views=table["views"],
                        pieces=table["pieces"], questions=len(panel.questions), s0_final=endpoint,
                        e001_sha256=pin, e001_quality=E001_PIN if originals else None,
                        comparisons=ledger, seeds=list(SEEDS), bootstrap_draws=2000, bootstrap_seed=42,
                        numpy=np.__version__, source={Path(p).name: sha(Path(p)) for p in code},
                        rows=len(results), files={f.name: {"sha256": sha(f), "bytes": f.stat().st_size,
                                                          "rows": len(results)} for f in sorted(folder.iterdir())})
        put(folder / "evidence.json", manifest)
        check(not args.output.exists() and not args.output.is_symlink(), "output appeared during calculation")
        folder.rename(args.output)
    return sha(args.output / "evidence.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--e001-runs", type=Path)
    p.add_argument("--effects", nargs=2, required=True)
    p.add_argument("--tables", nargs=2, required=True)
    p.add_argument("--panel", type=Path, default=receipts.DESIGN)
    p.add_argument("--panel-sha256", default=receipts.DESIGN_SHA)
    p.add_argument("--prelock-sha256")
    p.add_argument("--output", type=Path, required=True)
    print("evidence", execute(p.parse_args()), flush=True)


if __name__ == "__main__":
    main()
