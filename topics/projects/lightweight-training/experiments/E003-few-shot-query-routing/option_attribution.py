"""Attribute dev1 option rotation effects by recombining recorded single-turn outcomes."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import permutations, product
import os
from pathlib import Path

import engine as e
import formal_stats as stats
from gpu_guard import gate
from lt.score_io import NONE
import quality
from study import rotate_options


FIELDS = ("vis", "type", "loc")
COMBINATIONS = tuple(product((0, 1), repeat=len(FIELDS)))
ORDERS = tuple(permutations(range(len(FIELDS))))
SIXTHS = len(ORDERS)
NEAR = 0.125
VISIBLE = "all_visible"
ORIGINAL_SCREEN = "original_alarm_and_type_correct"
COMMON_SCREEN = "both_arms_original_alarm_and_type_correct"


def combination_name(combo):
    return "joint_" + "".join(map(str, combo))


def decompose(original, rotated):
    """Exact joint indicators and integer numerators for the six-order Shapley mean."""
    e.check(len(original) == len(rotated) == len(FIELDS) and
            set((*original, *rotated)) <= {0, 1}, "expected three binary outcomes per condition")
    joint = {combo: int(all((original, rotated)[c][j] for j, c in enumerate(combo)))
             for combo in COMBINATIONS}
    contribution = [0] * len(FIELDS)
    for order in ORDERS:
        state = [0] * len(FIELDS)
        before = joint[tuple(state)]
        for j in order:
            state[j] = 1
            after = joint[tuple(state)]
            contribution[j] += after - before
            before = after
    e.check(sum(contribution) == SIXTHS * (joint[(1, 1, 1)] - joint[(0, 0, 0)]),
            "item attribution does not close")
    return tuple(joint.values()), tuple(contribution)


def _source_groups(receipt_path, names):
    receipt = e.read(receipt_path)
    e.check(receipt["split"] == "dev1" and receipt["by"] == "options" and receipt["n"] == 192,
            "expected an options replication receipt for the dev1 panel")
    e.check(names <= set(receipt["arms"]) and len(receipt["sources"]) == len(receipt["roots"]) == 2,
            "receipt missing requested arms or conditions")
    groups = []
    for rotate, (roots, sources) in enumerate(zip(receipt["roots"], receipt["sources"], strict=True)):
        gate()
        selected = {}
        for source in sources:
            matched = names.intersection(source["arms"])
            if matched:
                e.check(source["path"] not in selected, "duplicate sealed worker")
                selected[source["path"]] = dict(source, arms=sorted(matched))
        attempts = [Path(root) for root in roots if any(Path(p).parent == Path(root) for p in selected)]
        e.check({Path(p).parent for p in selected} == set(attempts), "worker outside receipt roots")
        for attempt in attempts:
            cfg = e.read(attempt / "config.json")
            for rank, job in enumerate(cfg["spec"]["jobs"]):
                # Validate before quality.collect can open a referenced manifest or source worker.
                e.check(job["split"] == "dev1" and job["reorder"] is bool(rotate)
                        and job["support_seed"] in (42, 2027)
                        and job["module"] == "study" and job["action"] == "evaluate",
                        "unexpected condition in receipt root")
                e.check(set(cfg["manifests"]) <= set(e.file_names("dev1", job["support_seed"], True))
                        | set(e.file_names("dev1", job["support_seed"])),
                        "manifest outside the dev1 condition")
                path = attempt / f"worker-{rank}"
                if names.intersection(a["name"] for a in job["arms"]):
                    e.check(str(path) in selected and e.digest(attempt / "config.json") ==
                            selected[str(path)]["config"], "unsealed or changed worker config")
                    for filename in ("arms.json", "done.json", "layouts.jsonl.gz", "pred.jsonl",
                                     "resolved.json", "scores.json"):
                        e.check(e.digest(path / filename) == selected[str(path)]["files"][filename],
                                f"changed source file: {path} / {filename}")
        panel = quality.collect(attempts, names)
        e.check({s["path"]: s for s in panel.sources} == selected, "worker inventory drift")
        groups.append(panel)
    return groups


def _without(record, *omit):
    return {k: v for k, v in record.items() if k not in omit}


def verify_inputs(original, rotated):
    e.check(original.split == rotated.split == "dev1" and not original.reorder and rotated.reorder
            and original.seed == rotated.seed and original.batch == rotated.batch,
            "expected matching dev1 conditions with only option order changed")
    e.check(original.specs == rotated.specs and original.specs, "arm specification drift")
    questions = [stats._questions(p.rows) for p in (original, rotated)]
    budgets = [stats._validate_predictions(p.pred, q) for p, q in zip((original, rotated), questions, strict=True)]
    e.check(budgets[0] == budgets[1] == {name: spec["k"] for name, spec in original.specs.items()},
            "arm budget drift")
    for before, after in zip(original.rows, rotated.rows, strict=True):
        expected = deepcopy(before)
        rotate_options(expected)
        e.check(expected == after, f"workpiece or fixed option permutation drift: {before['group_id']}")
    for name in original.specs:
        e.check(original.layout[name].keys() == rotated.layout[name].keys() ==
                {row["group_id"] for row in original.rows}, "incomplete layouts")
        for gid, left in original.layout[name].items():
            right = rotated.layout[name][gid]
            fixed = ("idx", "a_sha256", "raw", "adapted", "final", "grid_coords", "score_sha",
                     "router_support_ids", "llm_support_ids")
            e.check(all(k in left for k in fixed)
                    and _without(left, "input_sha256", "logits_sha256") ==
                    _without(right, "input_sha256", "logits_sha256"),
                    f"visual layout or support drift: {name} / {gid}")
        for qid, before in original.pred[name].items():
            after = rotated.pred[name][qid]
            varying = ("first_id", "input_sha256", "logits", "option_order", "pred", "prompt_sha256", "target")
            e.check(_without(before, *varying) == _without(after, *varying)
                    and before["prompt_sha256"] != after["prompt_sha256"]
                    and before["option_order"] != after["option_order"],
                    f"packed coordinates or option mapping drift: {name} / {qid}")


@dataclass(frozen=True)
class Answer:
    semantic: str | None
    illegal_token: int | None
    correct: bool
    state: str
    top_two_gap: float
    without_none_correct: bool | None


def read_answer(question, prediction, field):
    letters = question["letters"]
    ids = question["option_ids"]
    logits = prediction["logits"]
    meaning = ids.get(prediction["pred"])
    correct = meaning == question["semantic_answer"]
    state = ("illegal" if meaning is None else
             ("alarm" if meaning == "Yes" else "no_alarm") if field == "vis" else
             "no_defect" if meaning == NONE else "correct_specific" if correct else "wrong_specific")
    top, second = sorted(logits, reverse=True)[:2]
    return Answer(meaning, prediction["first_id"] if meaning is None else None, correct, state,
                  float(top - second), None if field == "vis" else
                  stats.specific(question, logits)["specific_top1"])


@dataclass(frozen=True)
class Item:
    group_id: str
    view_id: str
    product: str
    visibility: str
    question_ids: tuple
    original: tuple
    rotated: tuple
    joint: tuple
    sixths: tuple

    @property
    def original_screen(self):
        return self.original[0].state == "alarm" and self.original[1].correct


def _items(original, rotated, name):
    for before, after in zip(original.rows, rotated.rows, strict=True):
        qids = tuple(before["questions"][f]["question_id"] for f in FIELDS)
        answers = [
            tuple(read_answer(row["questions"][f], panel.pred[name][qid], f)
                  for f, qid in zip(FIELDS, qids, strict=True))
            for row, panel in ((before, original), (after, rotated))
        ]
        joint, sixths = decompose(*(tuple(a.correct for a in vector) for vector in answers))
        yield Item(before["group_id"], before["view_id"], before["category"], before["visibility"],
                   qids, *answers, joint, sixths)


def _attribution_counts(values, sixths):
    e.check(sum(sixths) == SIXTHS * (values[-1] - values[0]), "aggregate attribution does not close")
    return dict(zip(map(combination_name, COMBINATIONS), values, strict=True),
                joint_change=values[-1] - values[0],
                **{f"{field}_shapley_sixths": v for field, v in zip(FIELDS, sixths, strict=True)})


def _sum_attribution(items):
    return tuple(sum(item.joint[i] for item in items) for i in range(len(COMBINATIONS))), tuple(
        sum(item.sixths[i] for item in items) for i in range(len(FIELDS)))


def _answer_counts(items, j):
    initial = [item.original[j] for item in items]
    rotated = [item.rotated[j] for item in items]
    paired = list(zip(initial, rotated, strict=True))
    result = dict(
        n=len(items), original_correct=sum(a.correct for a in initial), rotated_correct=sum(a.correct for a in rotated),
        rescued=sum(not a.correct and b.correct for a, b in paired),
        lost=sum(a.correct and not b.correct for a, b in paired),
        valid_semantic_switch=sum(a.semantic is not None and b.semantic is not None and a.semantic != b.semantic
                                  for a, b in paired),
        became_illegal=sum(a.semantic is not None and b.semantic is None for a, b in paired),
        ceased_illegal=sum(a.semantic is None and b.semantic is not None for a, b in paired),
        both_illegal=sum(a.semantic is None and b.semantic is None for a, b in paired),
        different_illegal_id=sum(a.semantic is None and b.semantic is None and a.illegal_token != b.illegal_token
                                 for a, b in paired),
        original_illegal=sum(a.state == "illegal" for a in initial),
        rotated_illegal=sum(a.state == "illegal" for a in rotated),
        near_either=sum(min(a.top_two_gap, b.top_two_gap) <= NEAR for a, b in paired),
        near_rescued=sum(min(a.top_two_gap, b.top_two_gap) <= NEAR and not a.correct and b.correct for a, b in paired),
        near_lost=sum(min(a.top_two_gap, b.top_two_gap) <= NEAR and a.correct and not b.correct for a, b in paired),
    )
    for state in ("alarm", "no_alarm", "no_defect", "wrong_specific"):
        applicable = (j == 0) == (state in ("alarm", "no_alarm"))
        result[f"original_{state}"] = sum(a.state == state for a in initial) if applicable else None
        result[f"rotated_{state}"] = sum(a.state == state for a in rotated) if applicable else None
        result[f"entered_{state}"] = sum(a.state != state and b.state == state for a, b in paired) if applicable else None
        result[f"left_{state}"] = sum(a.state == state and b.state != state for a, b in paired) if applicable else None
    result["original_without_none_correct"] = sum(a.without_none_correct for a in initial) if j else None
    result["rotated_without_none_correct"] = sum(a.without_none_correct for a in rotated) if j else None
    return result


def _loc_transition(item):
    a, b = item.original[2], item.rotated[2]
    rename = {"correct_specific": "correct", "wrong_specific": "wrong_quadrant"}
    return (rename.get(a.state, a.state), rename.get(b.state, b.state),
            int(a.without_none_correct), int(b.without_none_correct),
            int(min(a.top_two_gap, b.top_two_gap) <= NEAR))


def _pair_counts(left, right):
    e.check(all(a.group_id == b.group_id for a, b in zip(left, right, strict=True)), "pair ID mismatch")
    for a, b in zip(left, right, strict=True):
        joint_change = (b.joint[-1] - a.joint[-1]) - (b.joint[0] - a.joint[0])
        e.check(sum(y - x for x, y in zip(a.sixths, b.sixths, strict=True)) == SIXTHS * joint_change,
                "item interaction does not close")
    l_counts, l_sixths = _sum_attribution(left)
    r_counts, r_sixths = _sum_attribution(right)
    return _attribution_counts(
        tuple(y - x for x, y in zip(l_counts, r_counts, strict=True)),
        tuple(y - x for x, y in zip(l_sixths, r_sixths, strict=True)),
    )


def analyze(original, rotated, pairs):
    verify_inputs(original, rotated)
    items = {name: list(_items(original, rotated, name)) for name in sorted(original.specs)}
    arms, effects, answers, locations = [], [], [], []
    for name, members in items.items():
        visible = [item for item in members if item.visibility == "visible"]
        screened = [item for item in visible if item.original_screen]
        for scope, subset in ((VISIBLE, visible), (ORIGINAL_SCREEN, screened)):
            arms.append(dict(arm=name, scope=scope, n=len(subset),
                             joint_rescued=sum(not i.joint[0] and i.joint[-1] for i in subset),
                             joint_lost=sum(i.joint[0] and not i.joint[-1] for i in subset),
                             **_attribution_counts(*_sum_attribution(subset))))
            answers.extend(dict(arm=name, scope=scope, field=field, **_answer_counts(subset, j))
                           for j, field in enumerate(FIELDS))
            for transition, count in sorted(Counter(map(_loc_transition, subset)).items()):
                initial, new, forced_initial, forced_new, near = transition
                locations.append(dict(arm=name, scope=scope, n=len(subset), count=count,
                                      original_loc=initial, rotated_loc=new,
                                      original_without_none_correct=forced_initial,
                                      rotated_without_none_correct=forced_new, near_either=near))
        for state in ("normal", "invisible"):
            subset = [item for item in members if item.visibility == state]
            answers.append(dict(arm=name, scope=state, field="vis", **_answer_counts(subset, 0)))
    for base, other in pairs:
        paired = [(a, b) for a, b in zip(items[base], items[other], strict=True) if a.visibility == "visible"]
        for scope, selected in ((VISIBLE, paired),
                                (COMMON_SCREEN, [(a, b) for a, b in paired if a.original_screen and b.original_screen])):
            left, right = zip(*selected, strict=True) if selected else ((), ())
            effects.append(dict(base=base, other=other, scope=scope, n=len(selected), **_pair_counts(left, right)))
    return dict(items=items, tables={"arm-attribution.csv": arms, "pair-attribution.csv": effects,
                                     "answer-changes.csv": answers, "location-transitions.csv": locations})


def run(receipt_path, out, pairs):
    gate()
    pairs = [tuple(pair) for pair in pairs]
    e.check(pairs and len(set(pairs)) == len(pairs) and all(len(p) == 2 and p[0] != p[1] for p in pairs),
            "expected distinct comparisons with different base and other arms")
    names = {name for pair in pairs for name in pair}
    receipt_sha = e.digest(receipt_path)
    original, rotated = _source_groups(receipt_path, names)
    gate()
    result = analyze(original, rotated, pairs)
    e.check(e.digest(receipt_path) == receipt_sha, "source receipt changed during analysis")
    gate()
    out.mkdir(parents=True, exist_ok=False)
    for filename, rows in result["tables"].items():
        quality.csv_table(out / filename, rows)
    quality.gzwrite(out / "items.json.gz", {
        name: [asdict(item) for item in records] for name, records in result["items"].items()
    })
    e.write(out / "receipt.json", dict(
        split="dev1", source_receipt=dict(path=str(receipt_path), sha256=receipt_sha),
        sources=[p.sources for p in (original, rotated)], support_seed=original.seed, batch=original.batch,
        n=len(original.rows), strata=dict(Counter(r["visibility"] for r in original.rows)),
        arms=sorted(names), pairs=pairs, fields=FIELDS, combinations=COMBINATIONS,
        replacement_orders=[[FIELDS[j] for j in order] for order in ORDERS],
        shapley_denominator=SIXTHS, near_tie_cutoff=NEAR,
        definitions=dict(
            hybrids="per-item AND of recorded single-turn correctness; no hybrid inference",
            combination_bits="vis, type, loc; 0 uses original and 1 rotated option order",
            pair_columns="other minus base for each hybrid; joint_change and Shapley are rotated minus original",
            no_alarm="explicit visibility No; illegal answer accounted for separately",
            without_none="highest non-none candidate logit, ties follow the recorded letter order",
            near_either="first minus second candidate logit <= cutoff in original or rotated order, including none",
            wrong_specific_location="wrong quadrant with an explicit location option",
            original_screen="fixed visible items with original-order semantic Yes and correct type",
            common_screen="intersection of the two arms' original_screen sets",
        ),
        analysis={p.name: e.digest(p) for p in map(Path, (__file__, quality.__file__, stats.__file__))},
        outputs={p.name: e.digest(p) for p in sorted(out.iterdir())},
    ))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--pair", nargs=2, action="append", required=True, metavar=("BASE", "OTHER"))
    args = parser.parse_args()
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run CPU-only via with-e001.sh")
    result = run(args.receipt, args.out, args.pair)
    print("dev1", len(result["items"]), "arms", len(args.pair), "pairs", args.out)


if __name__ == "__main__":
    main()
