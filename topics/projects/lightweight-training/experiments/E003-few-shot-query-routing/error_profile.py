"""Profile visible-workpiece near misses in sealed E003 dev1 predictions.

Use --core for the fixed K16/K64 Wide/R2 T1, T3 P0, T3 P2 and T4 panel.
Add --arm NAME and --pair KIND BASE OTHER for explicit dev1 comparisons.
KIND is routing, head, budget, or training.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
import os
from pathlib import Path
import sys

import engine as e
import formal_stats as stats
from gpu_guard import gate
from lt.score import classify
from lt.score_io import NONE
import quality
import utilization
from utilization import Pair, _check_layouts, _route, _sha256, collect_receipts


_FIELDS = ("vis", "type", "loc")
_PATTERNS = tuple("".join(bits) for bits in product("01", repeat=3))
_KINDS = ("routing", "head", "budget", "training")
_CUT = 0.125


@dataclass(frozen=True)
class Comparison:
    kind: str
    base: str
    other: str


@dataclass(frozen=True)
class Answer:
    truth: str
    first: str | int
    state: str
    best_wrong_gap: float
    forced: str | None
    none_gap: float | None
    wrong_specific_gap: float | None
    specifics: tuple

    @property
    def correct(self):
        return self.first == self.truth


@dataclass(frozen=True)
class Case:
    product: str
    answers: tuple

    @property
    def pattern(self):
        return "".join("1" if answer.correct else "0" for answer in self.answers)


def read_answer(question, row, field):
    letters = question["letters"]
    options = [question["option_ids"][letter] for letter in letters]
    target = question["target"]
    logits = row["logits"]
    truth_logit = float(logits[target])
    first = question["option_ids"].get(row["pred"], row["first_id"])
    state = classify(question, row["pred"])
    best_wrong_gap = max(float(value) for i, value in enumerate(logits) if i != target) - truth_logit
    if field == "vis":
        return Answer(options[target], first, state, best_wrong_gap, None, None, None, ())

    specific = [j for j, candidate in enumerate(options) if candidate != NONE]
    forced = options[max(specific, key=logits.__getitem__)]
    wrong_specific = [float(logits[i]) for i in specific if i != target]
    return Answer(options[target], first, state, best_wrong_gap, forced,
                  float(logits[options.index(NONE)]) - truth_logit,
                  max(wrong_specific) - truth_logit if wrong_specific else None,
                  tuple(options[i] for i in specific))


def read_case(row, predictions):
    answers = []
    for field in _FIELDS:
        question = row["questions"][field]
        answers.append(read_answer(question, predictions[question["question_id"]], field))
    return Case(row["category"], tuple(answers))


def arm_counts(cases, *, arm, k):
    patterns = Counter(case.pattern for case in cases)
    return dict(arm=arm, k=k, n_visible=len(cases), raw_joint=patterns["111"],
                sole_error=sum(patterns[pattern] for pattern in ("011", "101", "110")),
                **{f"correct_{pattern}": patterns[pattern] for pattern in _PATTERNS})


def _sole_error(field_idx):
    return "".join("0" if j == field_idx else "1" for j in range(len(_FIELDS)))


def near_misses(cases, *, arm, k):
    """Summarize each exact one-error cohort and the associated candidate gaps."""
    for j, field in enumerate(_FIELDS):
        failed = [c.answers[j] for c in cases if c.pattern == _sole_error(j)]
        kinds = Counter(answer.state for answer in failed)
        without_none = field != "vis"
        yield dict(
            arm=arm, k=k, field=field, n_visible=len(cases), n_sole_error=len(failed),
            raw_negative=kinds["negative"], raw_wrong_specific=kinds["specific_wrong"],
            raw_invalid=kinds["invalid"],
            wrong_candidate_gap_gt_0_125=sum(a.best_wrong_gap > _CUT for a in failed),
            wrong_candidate_gap_tie=sum(a.best_wrong_gap == 0 for a in failed),
            wrong_candidate_gap_lt_zero=sum(a.best_wrong_gap < 0 for a in failed),
            still_wrong_without_none=sum(a.forced != a.truth for a in failed) if without_none else None,
            none_gap_gt_0_125=sum(a.none_gap > _CUT for a in failed) if without_none else None,
            wrong_specific_gap_gt_0_125=sum(a.wrong_specific_gap is not None and a.wrong_specific_gap > _CUT
                                            for a in failed) if without_none else None,
            wrong_specific_gap_tie=sum(a.wrong_specific_gap == 0 for a in failed) if without_none else None,
            no_wrong_specific_candidate=sum(a.wrong_specific_gap is None for a in failed) if without_none else None,
        )


def _answers(case):
    raw = tuple(a.first for a in case.answers)
    truth = tuple(a.truth for a in case.answers)
    return ((raw, truth), *zip(raw, truth, strict=True),
            *((a.forced, a.truth) for a in case.answers[1:]))


def compare_cases(left, right):
    """Overlap of exact answers on identical cases and overlap of one-error cohorts."""
    metrics = ("joint", *_FIELDS, "type_without_none", "loc_without_none")
    outcomes = [Counter() for _ in metrics]
    near = [Counter() for _ in _FIELDS]
    for a, b in zip(left, right, strict=True):
        for counts, (x, truth), (y, other_truth) in zip(outcomes, _answers(a), _answers(b), strict=True):
            e.check(truth == other_truth, "paired answer targets differ")
            ac, bc = x == truth, y == truth
            counts["base_correct"] += ac
            counts["other_correct"] += bc
            counts["both_correct"] += ac and bc
            counts["both_wrong"] += not ac and not bc
            counts["same_wrong"] += not ac and not bc and x == y
            counts["rescued"] += not ac and bc
            counts["lost"] += ac and not bc
        for j, counts in enumerate(near):
            x, y = a.answers[j], b.answers[j]
            an, bn = a.pattern == _sole_error(j), b.pattern == _sole_error(j)
            counts["base_sole_error"] += an
            counts["other_sole_error"] += bn
            counts["both_sole_error"] += an and bn
            counts["both_sole_error_same_answer"] += an and bn and x.first == y.first
            counts["base_error_corrected"] += an and y.correct
            counts["other_error_correct_in_base"] += bn and x.correct
            counts["base_sole_error_to_joint_correct"] += an and b.pattern == "111"
            counts["base_sole_error_to_same_wrong_answer"] += an and not y.correct and x.first == y.first
    overlap = []
    for metric, counts in zip(metrics, outcomes, strict=True):
        intersection = counts["both_correct"]
        union = counts["base_correct"] + counts["other_correct"] - intersection
        overlap.append(dict(metric=metric, n_visible=len(left), **counts, correct_union=union,
                            correct_jaccard=intersection / union if union else None,
                            same_wrong_share=counts["same_wrong"] / counts["both_wrong"]
                            if counts["both_wrong"] else None))
    return overlap, [dict(field=field, n_visible=len(left), **counts)
                     for field, counts in zip(_FIELDS, near, strict=True)]


def type_profile(cases, *, arm, k, by_product=False):
    """Type-option support, predicted-label bias and sparse confusion after removal of NONE."""
    scopes = {"all_products": cases}
    if by_product:
        scopes.update({f"product:{key}": [c for c in cases if c.product == key]
                       for key in sorted({c.product for c in cases})})
    distribution, confusion = [], []
    for scope, rows in scopes.items():
        for cohort, members in (("all_visible", rows),
                                ("sole_type_error", [c for c in rows if c.pattern == "101"]),
                                ("other_visible", [c for c in rows if c.pattern != "101"])):
            selected = [c.answers[1] for c in members]
            options = Counter(option for a in selected for option in a.specifics)
            true = Counter(a.truth for a in selected)
            predicted = Counter(a.forced for a in selected)
            matches = Counter((a.truth, a.forced) for a in selected)
            common = dict(arm=arm, k=k, scope=scope, cohort=cohort, n_cohort=len(members))
            for label in sorted(options):
                correct = matches[label, label]
                distribution.append(dict(
                    **common, label=label, candidate_n=options[label], true_n=true[label],
                    predicted_n=predicted[label], correct_n=correct,
                    missed_n=true[label] - correct, wrong_prediction_n=predicted[label] - correct,
                ))
            for (truth, pred), n in sorted(matches.items()):
                confusion.append(dict(**common, true_type=truth, predicted_type=pred, n=n))
    return distribution, confusion


def _setting(spec, key, default=None):
    return spec["model"].get(key, default) if key == "head" else spec.get(key, default)


def _check_pair(panel, comp, budgets):
    left, right = (panel.specs[n] for n in (comp.base, comp.other))
    kl, kr = (budgets[n] for n in (comp.base, comp.other))
    same_pos = all(_setting(left, key, default) == _setting(right, key, default)
                   for key, default in (("head", None), ("position", "p0")))
    e.check(left["which"] == right["which"], f"router supports differ in {comp}")
    coord = None
    if comp.kind in ("training", "head"):
        e.check(comp.kind == "head" or same_pos, f"position intervention in training pair {comp}")
        allow_coord = (_setting(left, "head") == "p4" or _setting(right, "head") == "p4"
                       or left.get("position", "p0") != right.get("position", "p0"))
        coord = _check_layouts(panel, Pair(comp.base, comp.other, allow_coord), budgets)
    if comp.kind == "routing":
        e.check(kl == kr and left["mode"] != right["mode"] and same_pos, f"unmatched routing pair {comp}")
    if comp.kind == "budget":
        e.check(kl != kr and _route(left)[1:] == _route(right)[1:] and same_pos, f"unmatched budget pair {comp}")

    same_cells, subset, intersections, visible_n = 0, 0, 0, 0
    for row in panel.rows:
        gid = row["group_id"]
        a, b = (panel.layout[n][gid] for n in (comp.base, comp.other))
        e.check(_sha256(a.get("a_sha256")) and a["a_sha256"] == b.get("a_sha256")
                and a["llm_support_ids"] == b["llm_support_ids"] == row["support_view_ids"]
                and a["router_support_ids"] == b["router_support_ids"],
                f"reference evidence drift in {comp}")
        if comp.kind == "budget":
            e.check(a["score_sha"] == b["score_sha"], f"router score drift across budgets in {comp}")
        if row["visibility"] == "visible":
            sa, sb = set(a["idx"]), set(b["idx"])
            same_cells += sa == sb
            subset += (sa <= sb if kl <= kr else sb <= sa)
            intersections += len(sa & sb)
            visible_n += 1
    data = dict(**asdict(comp), base_k=kl, other_k=kr, model_identical=left["model"] == right["model"],
                selection_identical=same_cells, smaller_selection_subset=subset,
                mean_selected_cell_intersection=intersections / visible_n if visible_n else None)
    return data, coord


def analyze(panel, names, pairs, *, by_product=False):
    """Compare only exact dev1 questions and recorded model inputs."""
    names, pairs = tuple(names), tuple(pairs)
    e.check(panel.split == "dev1" and names and len(set(names)) == len(names)
            and set(names) <= panel.specs.keys(), "expected unique verified dev1 arms")
    e.check(len(set(pairs)) == len(pairs) and all(
        p.kind in _KINDS and p.base in names and p.other in names and p.base != p.other for p in pairs
    ), "invalid paired contrast")
    questions = stats._questions(panel.rows)
    budgets = stats._validate_predictions({arm: panel.pred[arm] for arm in names}, questions)
    e.check(all(budgets[n] == panel.specs[n]["k"] for n in names), "prediction budget drift")
    visible = [r for r in panel.rows if r["visibility"] == "visible"]
    cases = {}
    tables = dict(arms=[], near_misses=[], overlap=[], near_overlap=[], type_distribution=[], type_confusion=[])
    for arm in names:
        _check_ops()
        cases[arm] = [read_case(row, panel.pred[arm]) for row in visible]
        keys = dict(arm=arm, k=budgets[arm])
        tables["arms"].append(arm_counts(cases[arm], **keys))
        tables["near_misses"].extend(near_misses(cases[arm], **keys))
        distribution, confusion = type_profile(cases[arm], **keys, by_product=by_product)
        tables["type_distribution"].extend(distribution)
        tables["type_confusion"].extend(confusion)
    validations = []
    for pair in pairs:
        _check_ops()
        metadata, coords = _check_pair(panel, pair, budgets)
        overlap, near = compare_cases(cases[pair.base], cases[pair.other])
        tables["overlap"].extend(dict(**metadata, **r) for r in overlap)
        tables["near_overlap"].extend(dict(**metadata, **r) for r in near)
        validations.append(dict(**metadata, packed_coordinate_changes=coords))
    return tables, validations


def core_design():
    names, pairs, grid = [], [], {}
    for k, mode in product((16, 64), ("wide", "r2")):
        prefix = f"k{k}."
        t1, p0, p2, t4 = (prefix + n for n in (
            f"{mode}_ab", f"t3_{mode}_p0", f"t3_{mode}_p2", f"t4_{mode}_ab"))
        grid[k, mode] = (t1, p0, p2, t4)
        names.extend(grid[k, mode])
        pairs.extend([Comparison("head", p0, p2), Comparison("training", t1, p0),
                      Comparison("training", t1, t4)])
    for k in (16, 64):
        pairs.extend(Comparison("routing", a, b) for a, b in zip(grid[k, "wide"], grid[k, "r2"], strict=True))
    for mode in ("wide", "r2"):
        pairs.extend(Comparison("budget", a, b) for a, b in zip(grid[16, mode], grid[64, mode], strict=True))
    return names, pairs


def _check_ops():
    if os.environ.get("E003_OPS"):
        gate()


def report(panel, names, pairs, out, parents, argv, *, by_product):
    tables, checks = analyze(panel, names, pairs, by_product=by_product)
    _check_ops()
    out.mkdir(exist_ok=False)
    for name, rows in tables.items():
        quality.csv_table(out / f"{name}.csv", rows)
    output = {p.name: e.digest(p) for p in sorted(out.glob("*.csv"))}
    e.write(out / "receipt.json", dict(
        split=panel.split, seed=panel.seed, reorder=panel.reorder, batch=panel.batch,
        n_workpieces=len(panel.rows), bit_order=list(_FIELDS), by_product=by_product,
        argv=["bash", "with-e001.sh", "-m", "error_profile", *argv], cuda_visible_devices="",
        arms={n: panel.specs[n] for n in names}, pairs=[asdict(p) for p in pairs], layout_checks=checks,
        parents=parents, sources=panel.sources,
        prediction_input_hash_counts={n: sum("input_sha256" in p for p in panel.pred[n].values()) for n in names},
        code={Path(name).name: e.digest(name)
              for name in (__file__, stats.__file__, quality.__file__, utilization.__file__)},
        outputs=output, row_counts={name: len(rows) for name, rows in tables.items()},
        definitions=dict(
            candidate_gap="candidate raw logit minus the correct candidate logit; positive favors the competitor",
            wrong_candidate="highest wrong candidate, including the no-defect option where present",
            threshold=_CUT, forced="first highest non-empty type/location candidate in locked option order",
            raw_answer="decoded candidate semantic or the first token ID for an illegal answer",
            same_wrong="same semantic answer or same illegal token on workpieces both arms get wrong",
            joint_answer="full three-answer tuple", type_cohorts="sole type error uses the raw 101 bit pattern",
            type_candidate_n="visible workpieces in this cohort offering this specific type choice",
            pairing="routing/head/budget are settings labels; model_identical marks identical model specs",
        ),
    ))
    proof = e.read(out / "receipt.json")
    e.check(all(e.digest(out / name) == digest for name, digest in proof["outputs"].items()),
            "error profile output verification failed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    parser.add_argument("--core", action="store_true")
    parser.add_argument("--arm", action="append", default=[])
    parser.add_argument("--pair", action="append", nargs=3, default=[], metavar=("KIND", "BASE", "OTHER"))
    parser.add_argument("--by-product", action="store_true")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    names, pairs = core_design() if args.core else ([], [])
    pairs.extend(Comparison(*pair) for pair in args.pair)
    names = list(dict.fromkeys([*names, *args.arm, *(n for p in pairs for n in (p.base, p.other))]))
    if not names:
        parser.error("supply --core, --arm or --pair")
    _check_ops()
    panel, parents = collect_receipts(args.receipt, set(names), "dev1")
    _check_ops()
    report(panel, names, pairs, args.out, parents, argv, by_product=args.by_product)
    print(panel.split, len(names), "arms,", len(pairs), "comparisons verified", args.out)


if __name__ == "__main__":
    main()
