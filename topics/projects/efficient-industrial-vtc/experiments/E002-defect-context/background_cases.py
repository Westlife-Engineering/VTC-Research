"""Describe visible-defect baseline flips and fixed-K background edits from verified E002 design receipts."""

from contextlib import redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from itertools import product
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from ivt.estimates import csv_write
from ivt.spec import digest, put, sha

from diagnostics import auto_joint, receipts
from diagnostics.editplan import DIVISORS, GRID, SELECTORS
from diagnostics.effects_reads import parsed, require
from diagnostics.operators import MAX_SWAP, SEEDS, budget


COMPARISON = "background-remove"
KINDS = ("type", "location")
TRANSITIONS = {(False, False): "wrong_to_wrong", (False, True): "wrong_to_right",
               (True, False): "right_to_wrong", (True, True): "right_to_right"}
FLIPS = ("wrong_to_right", "right_to_wrong")
CASE_RULE = "minimum SHA-256 of [e002-background-cases-v1, kind, selector, k, view_id] within each flip"


@dataclass(frozen=True)
class ViewResult:
    rank: str
    has_question: bool
    transition: str | None
    d: tuple[int, int]
    b_selected: int
    swaps: tuple[int | None, ...]
    paired: tuple[tuple[bool, bool] | None, ...]


def _edits(plan, start, rows, protected):
    paths = plan["unique"]
    original = set(paths[start["path_id"]])
    proxy = set(plan["pools"]["background_candidates"])
    controls = set(plan["pools"]["background_controls"])
    require(len(rows) == len(SEEDS) and {row["seed"] for row in rows} == set(SEEDS)
            and proxy.isdisjoint(controls), "Invalid frozen background pools or seed coverage")
    swaps, pairs = [], []
    for row in sorted(rows, key=lambda row: row["seed"]):
        require(row["original_path_id"] == row["anchor_path_id"] == start["path_id"],
                "Background removal must use the original short set as its anchor")
        if row["reason"] is not None:
            require(not row["arms"] and row["m"] == 0, "An ineligible seed has an active background edit")
            swaps.append(None)
            pairs.append(None)
            continue
        arms = {arm["name"]: arm["path_id"] for arm in row["arms"]}
        require(len(row["arms"]) == 2 and set(arms) == {"high-similarity", "ordinary"},
                "Expected the frozen background proxy and matched removal arms")
        high, ordinary = arms["high-similarity"], arms["ordinary"]
        target_rows, control_rows = set(paths[high]), set(paths[ordinary])
        removed_b, removed_control = original - target_rows, original - control_rows
        fillers = target_rows - original
        m = row["m"]
        require(len(original) == row["k"] == len(target_rows) == len(control_rows)
                and 0 < m <= MAX_SWAP and len(fillers) == len(removed_b) == len(removed_control) == m
                and fillers == control_rows - original and fillers <= controls
                and removed_b <= proxy and removed_control <= controls
                and removed_b == {match["target"] for match in row["matches"]}
                and removed_control == {match["ordinary"] for match in row["matches"]}
                and protected.isdisjoint(removed_b | removed_control),
                "Background arms must preserve K and selected D/C/R with matched swaps and shared fillers")
        swaps.append(m)
        pairs.append((high, ordinary))
    return tuple(swaps), tuple(pairs)


def _correct(question):
    if question is None:
        return {}
    labels = tuple(question["labels"])
    return {path: parsed(result, labels) == question["truth"] for path, result in question["answers"].items()}


def _view_rows(item):
    plan = item["plan"]
    require(plan["case"]["split"] == "design" and plan["case"]["annotation"] == "automatic-proxy",
            "Expected the frozen automatic design panel")
    if plan["case"]["visibility"] != "visible":
        return
    questions = {q["kind"]: q for q in item["questions"]}
    require(len(questions) == len(item["questions"]) and questions.keys() <= {"binary", *KINDS},
            "Expected one question per frozen automatic kind")
    results = {kind: _correct(questions.get(kind)) for kind in KINDS}
    starts = {(start["selector"], start["divisor"]): start for start in plan["starts"]}
    require(set(starts) == set(product(SELECTORS, DIVISORS)) and len(starts) == len(plan["starts"]),
            "Expected both frozen budgets for all three selectors")
    defect = set(plan["regions"]["target"])
    protected = defect.union(*(plan["regions"][key] for key in ("near1", "near2", "far", "protected")))
    proxy = set(plan["pools"]["background_candidates"])
    require(defect and protected.isdisjoint(proxy), "Expected D and background candidates outside protected rows")
    for (selector, divisor), start in starts.items():
        original_path = start["path_id"]
        original = set(plan["unique"][original_path])
        k = budget(GRID.n, divisor)
        require(len(original) == k, "The initial short set changed length")
        traces = [row for row in plan["trace"] if row["name"] == COMPARISON
                  and (row["selector"], row["divisor"]) == (selector, divisor)]
        swaps, pairs = _edits(plan, start, traces, protected)
        for kind, correct in results.items():
            transition = TRANSITIONS[correct["full"], correct[original_path]] \
                if {"full", original_path} <= correct.keys() else None
            paired = tuple(None if pair is None or not set(pair) <= correct.keys()
                           else (correct[pair[0]], correct[pair[1]]) for pair in pairs)
            rank = digest(("e002-background-cases-v1", kind, selector, k, plan["view_id"]))
            yield (selector, k, kind), ViewResult(rank, kind in questions, transition,
                                                  (len(original & defect), len(defect)),
                                                  len(original & proxy), swaps, paired)


def _aggregate(rows):
    eligible = [row for row in rows if None not in row.swaps]
    observed = [row for row in eligible if None not in row.paired]
    total = len(observed) * len(SEEDS)
    ineligible = sum(all(m is None for m in row.swaps) for row in rows)
    eligible_questions = sum(row.has_question for row in eligible)
    b_correct = sum(b for row in observed for b, _ in row.paired)
    control_correct = sum(control for row in observed for _, control in row.paired)
    gains = sum(b and not control for row in observed for b, control in row.paired)
    losses = sum(control and not b for row in observed for b, control in row.paired)
    return dict(
        n_views=len(rows), n_questions=sum(row.has_question for row in rows),
        n_baseline=sum(row.transition is not None for row in rows),
        n_no_eligible_seed=ineligible, n_some_eligible_seeds=len(rows) - len(eligible) - ineligible,
        n_eligible=len(eligible), n_eligible_with_question=eligible_questions,
        n_paired=len(observed), n_eligible_missing_initial=eligible_questions - len(observed),
        b_correct_views=b_correct / len(SEEDS) if total else None,
        matched_correct_views=control_correct / len(SEEDS) if total else None,
        b_correct_rate=b_correct / total if total else None,
        matched_correct_rate=control_correct / total if total else None,
        matched_to_b_gained_views=gains / len(SEEDS) if total else None,
        matched_to_b_lost_views=losses / len(SEEDS) if total else None,
        b_minus_matched_pp=100 * (gains - losses) / total if total else None,
    )


def _case_cell(rows):
    if not rows:
        return "缺格（0 件）"
    row = min(rows, key=lambda row: row.rank)
    info = f"{len(rows)} 件中取 1。D {row.d[0]}/{row.d[1]}，短集内 B {row.b_selected} 格"
    if None in row.swaps:
        return f"{info}。合格种子 {sum(m is not None for m in row.swaps)}/3"
    swaps = "/".join(map(str, row.swaps))
    info = f"{info}。两臂保留同样的 D，换格量 {swaps}"
    if None in row.paired:
        return f"{info}。缺初答"
    b, ordinary = map(sum, zip(*row.paired, strict=True))
    return f"{info}。删 B {b}/3，删匹配普通格 {ordinary}/3"


def summarize(items, expected):
    by_group = {}
    for selector, divisor, kind in product(SELECTORS, DIVISORS, KINDS):
        by_group[selector, budget(GRID.n, divisor), kind] = []
    seen = set()
    for item in items:
        plan = item["plan"]
        if plan["case"]["visibility"] == "visible":
            require(plan["view_id"] not in seen, "Repeated visible view")
            seen.add(plan["view_id"])
        for key, row in _view_rows(item):
            by_group[key].append(row)
    require(seen == expected and seen, "Visible result coverage differs from the verified roster")
    table, cases = [], []
    for (selector, k, kind), rows in by_group.items():
        counts = {"all": rows}
        counts.update((label, [row for row in rows if row.transition == label]) for label in TRANSITIONS.values())
        counts["baseline_unavailable"] = [row for row in rows if row.transition is None]
        table.extend(dict(selector=selector, k=k, kind=kind, transition=label, **_aggregate(group))
                     for label, group in counts.items())
        cases.append((selector, k, kind, *(_case_cell(counts[flip]) for flip in FLIPS)))
    return table, cases


def _write_cases(path, cases, scope):
    labels = {"type": "严格类型", "location": "严格定位"}
    text = [
        "# 可见缺陷图的匿名翻转案例",
        "",
        f"Real-IAD 自动题，{'设计组先导' if scope == 'quick' else '全设计组'}。Full 和原短集按初答判定。",
        "每个格按冻结题型、起点、K 与翻转方向确定候选，再按预定 SHA-256 排序取首个。",
        "D 为原短集保留格数／全部缺陷格数。B 为高相似自动代理。",
        "换格量按种子 42、43、44 排列。每臂的分数为三种子初答中的正确次数。",
        "全组和各转移层的分母与点值见 [denominators.csv](denominators.csv)。",
        "",
        "| 起点 | K | 题型 | Full 错 → 短集对 | Full 对 → 短集错 |",
        "| --- | ---: | --- | --- | --- |",
    ]
    text.extend(f"| {selector} | {k} | {labels[kind]} | {gain} | {loss} |"
                for selector, k, kind, gain, loss in cases)
    path.write_text("\n".join(text) + "\n", encoding="utf-8")


def _launch(args):
    require(__debug__ and tuple(args.selectors) == SELECTORS and args.e001_runs and args.final_sha256
            and args.receipts_evidence and args.panel_sha256 == receipts.DESIGN_SHA and not args.prelock_sha256,
            "Require verified design receipts and the frozen three-selector study")
    for fingerprint in (args.final_sha256, args.calibration_sha256, args.receipts_evidence_sha256):
        require(re.fullmatch(r"[0-9a-f]{64}", fingerprint or ""), "Expected lowercase SHA-256 input locks")
    output = args.output
    require(not output.exists() and not output.is_symlink(), "Use a new background-case output directory")
    run_list = args.runs.read_bytes()
    runs_sha = sha256(run_list).hexdigest()
    proof = auto_joint._source_proof(args, runs_sha)
    jobs = [line.strip() for line in run_list.decode().splitlines() if line.strip()]
    require(jobs and len(set(jobs)) == len(jobs) and jobs == [row["run_id"] for row in proof["jobs"]]
            and all(row["s0"]["final_sha256"] == args.final_sha256 for row in proof["jobs"]),
            "The E002 job list or S0 endpoint differs from the verified evidence")
    panel, threshold, band = receipts.reviewed_panel(args.panel, args.panel_sha256, SELECTORS,
                                                     args.final_sha256, args.calibration_sha256)
    require(not panel.sealed, "Expected design inputs")
    names = panel.selected(args.scope, 0, 1)
    require(len(names) == proof["images"], "The verified design roster size changed")
    expected = {name for name in names if panel.images[name]["visibility"] == "visible"}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".e002-background-cases-", dir=output.parent) as tmp:
        root = Path(tmp)
        e001_sha = sha(args.e001_runs)
        original_ids = {row["run_id"] for row in proof["e001"]}
        original_runs = [path for path in receipts.resolve_runs([], [args.e001_runs]) if path.name in original_ids]
        require(sha(args.e001_runs) == e001_sha and len(original_runs) == len(original_ids)
                and {path.name for path in original_runs} == original_ids, "The E001 original run listing changed")
        originals = root / "originals.txt"
        originals.write_text("".join(f"{path}\n" for path in original_runs), encoding="utf-8")
        reference, original_receipts = receipts.originals(originals)
        require(digest(original_receipts) == digest(proof["e001"]), "E001 original receipts differ from the evidence")
        ledger, evidence = {}, []
        items = receipts.collect(jobs, panel, SELECTORS, threshold, band, args.calibration_sha256, args.final_sha256,
                                 reference, ledger, evidence, names)
        # The receipt verifier normally prints raw run IDs. Keep them out of the anonymous release.
        with redirect_stdout(StringIO()):
            table, cases = summarize(items, expected)
        require(digest(evidence) == digest(proof["jobs"]) and digest(ledger) == digest(proof["comparisons"]),
                "E002 receipts or E001 comparisons differ from the evidence")
        release = root / "background-cases"
        csv_write(release / "denominators.csv", table)
        _write_cases(release / "cases.md", cases, args.scope)
        put(release / "evidence.json", dict(
            schema="e002-background-cases-v1", provenance="local-measurement", scope=args.scope,
            verified_visible_views=len(expected), frozen_visible_views=panel.n, cohort_sha256=panel.sha,
            effects_evidence_sha256=args.receipts_evidence_sha256, runs_sha256=runs_sha, e001_runs_sha256=e001_sha,
            calibration_sha256=args.calibration_sha256, final_sha256=args.final_sha256,
            seeds=SEEDS, case_rule=CASE_RULE, comparison=COMPARISON,
            analysis_code_sha256={Path(module).name: sha(module) for module in
                                  (__file__, auto_joint.__file__, receipts.__file__)},
            files={path.name: sha(path) for path in sorted(release.iterdir())},
        ))
        require(not output.exists() and not output.is_symlink(), "The background-case output directory appeared")
        release.rename(output)
    return sha(output / "evidence.json")


def main(argv=None):
    parser = auto_joint._parser()
    parser.description = __doc__
    print("evidence", _launch(parser.parse_args(argv)), flush=True)


if __name__ == "__main__":
    main()
