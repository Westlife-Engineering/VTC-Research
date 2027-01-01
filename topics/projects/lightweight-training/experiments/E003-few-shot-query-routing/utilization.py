"""CPU-only decomposition of same-selection contrasts on sealed quality predictions.

Example from the experiment directory (choose a new output directory):
    CUDA_VISIBLE_DEVICES='' bash with-e001.sh -m utilization /path/to/new-output \
      --receipt /path/to/scores/route-v1/receipt.json \
      --pair k16.wide_ab k16.t4_wide_ab --pair k64.wide_ab k64.t4_wide_ab

Use --position-pair BASE OTHER when packed coordinates may change. The
selected indices, pre-adaptation content and routing must still match.
"""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import re

import numpy as np

import diagnostics
import engine as e
import formal_stats as stats
import quality


_FIELDS = ("vis", "type", "loc")
_ACTUAL = ("visible_recall", "visible_type", "visible_loc")
_PATTERNS = tuple("".join(bits) for bits in product("01", repeat=3))
_ANSWER_STATES = ("negative", "specific_wrong", "invalid", "specific_correct")


@dataclass(frozen=True)
class Pair:
    base: str
    other: str
    allow_position_change: bool = False


def _sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _route(spec):
    return spec["k"], spec["mode"], spec["which"], spec.get("weight", .25), spec.get("router_head")


def _check_layouts(panel, pair, budgets):
    base, other = pair.base, pair.other
    left_spec, right_spec = (panel.specs[n] for n in (base, other))
    e.check(_route(left_spec) == _route(right_spec) and left_spec["mode"] != "pool",
            f"incompatible raster routing for {base} / {other}")
    e.check(budgets[base] == budgets[other] == left_spec["k"], "layout/prediction budget mismatch")
    workpieces = {row["group_id"] for row in panel.rows}
    e.check(panel.layout[base].keys() == panel.layout[other].keys() == workpieces, "incomplete layouts")
    coord_changes = dict.fromkeys(_FIELDS, 0)
    for index, row in enumerate(panel.rows):
        gid = row["group_id"]
        left, right = (panel.layout[n][gid] for n in (base, other))
        tag = f"{base} / {other}, workpiece {index + 1}"
        for name, item, spec in ((base, left, left_spec), (other, right, right_spec)):
            router_ids = [row["refs"][ord(c) - 65][1] for c in spec["which"]]
            e.check(item["arm"] == name and item["group_id"] == gid and item["view_id"] == row["view_id"]
                    and item["llm_support_ids"] == row["support_view_ids"]
                    and item["router_support_ids"] == router_ids
                    and item["shot"] == len(set(item["llm_support_ids"] + router_ids)),
                    f"layout identity or supports differ: {tag}")
            e.check(len(diagnostics._cells(item["idx"])) == budgets[name]
                    and all(_sha256(item.get(key)) for key in ("a_sha256", "raw", "input_sha256"))
                    and (item.get("score_sha") is None if spec["mode"] in ("full", "div")
                         else _sha256(item.get("score_sha"))),
                    f"missing or invalid layout evidence: {tag}")
            quality.verify_grid(item, spec)
        for key in ("a_sha256", "idx", "raw", "score_sha"):
            e.check(left[key] == right[key], f"{key} drift: {tag}")
        if not pair.allow_position_change:
            e.check(left["grid_coords"] == right["grid_coords"], f"grid coordinate drift: {tag}")
        for field in _FIELDS:
            qid = row["questions"][field]["question_id"]
            p, q = (panel.pred[n][qid] for n in (base, other))
            for pred, item in ((p, left), (q, right)):
                e.check(pred["layout_id"] == item["layout_id"] and _sha256(pred.get("positions"))
                        and [stop - start for start, stop in pred["spans"]] == [16, budgets[base]],
                        f"prediction/layout mismatch: {tag}, {field}")
                if "input_sha256" in pred:
                    e.check(_sha256(pred["input_sha256"])
                            and (field != "vis" or pred["input_sha256"] == item["input_sha256"]),
                            f"packed input hash drift: {tag}, {field}")
            e.check(p["spans"] == q["spans"] and p["length"] == q["length"], f"prompt packing drift: {tag}, {field}")
            changed = p["positions"] != q["positions"]
            e.check(pair.allow_position_change or not changed, f"packed coordinate drift: {tag}, {field}")
            coord_changes[field] += changed
    return coord_changes


def _actual(arm):
    return np.column_stack([arm.metrics[key] for key in _ACTUAL])


def _count(values):
    return int(np.count_nonzero(values))


def _arm_counts(arm, ix):
    actual = _actual(arm)[ix]
    vis = actual[:, 0]
    specific = (arm.metrics["visible_type_without_none"][ix]
                & arm.metrics["visible_loc_without_none"][ix])
    cells = Counter("".join("1" if correct else "0" for correct in bits) for bits in actual)
    return dict(
        n_visible=len(actual), visible_joint=cells["111"],
        **{f"correct_{pattern}": cells[pattern] for pattern in _PATTERNS},
        both_without_none_correct=_count(specific),
        alarm_without_none_any_wrong=_count(vis & ~specific),
        no_alarm_without_none_both_correct=_count(~vis & specific),
    )


def _pair_counts(base, other, ix):
    left, right = _actual(base)[ix], _actual(other)[ix]
    before, after = left.all(axis=1), right.all(axis=1)
    rescued, lost = ~before & after, before & ~after
    out = dict(n_visible=len(ix), base_joint=_count(before), other_joint=_count(after),
               retained=_count(before & after), rescue_denominator=_count(~before),
               loss_denominator=_count(before), rescued=_count(rescued), lost=_count(lost))
    changed = left != right
    for pattern in _PATTERNS[1:]:
        bits = np.array([bit == "1" for bit in pattern])
        exact = (changed == bits).all(axis=1)
        out[f"rescued_{pattern}"] = _count(rescued & exact)
        out[f"lost_{pattern}"] = _count(lost & exact)
    for column, field in enumerate(_FIELDS[1:], 1):
        old, new = base.states[ix, column], other.states[ix, column]
        correct_old, correct_new = old == "specific_correct", new == "specific_correct"
        out[f"{field}_base_correct"] = _count(correct_old)
        for state in _ANSWER_STATES[:-1]:
            out[f"{field}_base_{state}"] = _count(old == state)
            out[f"{field}_{state}_to_correct"] = _count((old == state) & correct_new)
            out[f"{field}_correct_to_{state}"] = _count(correct_old & (new == state))
    return out


def _alarm_counts(arm, states):
    m = arm.metrics
    visible = states == "visible"
    out = dict(n_visible=_count(visible),
               visible_recall=_count(visible & m["visible_recall"]),
               threshold_visible_recall=_count(visible & m["threshold_visible_recall"]),
               threshold_visible_joint=_count(visible & m["threshold_visible_recall"]
                                              & m["visible_type"] & m["visible_loc"]))
    for stratum in ("normal", "invisible"):
        members = states == stratum
        out[f"n_{stratum}"] = _count(members)
        for metric in (f"{stratum}_fpr", f"threshold_{stratum}_fpr"):
            out[metric] = _count(members & m[metric])
    return out


def summarize(panel, pairs, mask_path):
    """Compute aggregate counts from a Panel previously verified by quality.collect."""
    pairs = tuple(pairs)
    e.check(panel.split in ("dev1", "dev2") and pairs
            and len({(p.base, p.other) for p in pairs}) == len(pairs), "invalid split or pairs")
    names = sorted({arm for p in pairs for arm in (p.base, p.other)})
    e.check(all(p.base != p.other for p in pairs) and all(n in panel.specs for n in names),
            "pairs must use distinct available arms")
    questions = stats._questions(panel.rows)
    budgets = stats._validate_predictions({name: panel.pred[name] for name in names}, questions)
    coord_changes = [_check_layouts(panel, p, budgets) for p in pairs]
    groups = np.asarray([row["group_id"] for row in panel.rows])
    states = np.asarray([row["visibility"] for row in panel.rows])
    visible = np.flatnonzero(states == "visible")
    fitted, thresholds = {}, {}
    for name in names:
        locked = None if panel.split == "dev1" else panel.thresholds.get(name)
        e.check(panel.split == "dev1" or isinstance(locked, dict), f"missing locked dev1 threshold for {name}")
        fitted[name], thresholds[name] = stats._observations(
            panel.rows, panel.pred[name], budgets[name], states == "normal", groups, locked,
        )
    # Only open masks after all prediction and same-layout checks succeed.
    masks, mask_sha = diagnostics._locked_masks(panel.rows, mask_path)
    arms, changes = [], []
    for p in pairs:
        left, right = fitted[p.base], fitted[p.other]
        hit = np.array([
            bool(set(panel.layout[p.base][groups[i]]["idx"]).intersection(masks[groups[i]]["cells"]))
            for i in visible
        ], dtype=bool)
        for stratum, ix in (("all_visible", visible), ("both_hit", visible[hit]), ("neither_hit", visible[~hit])):
            keys = dict(base=p.base, other=p.other, k=left.k, stratum=stratum)
            arms.extend(dict(**keys, arm=name, **_arm_counts(fitted[name], ix)) for name in (p.base, p.other))
            changes.append(dict(**keys, **_pair_counts(left, right, ix)))
    return dict(
        arms=arms, pairs=changes,
        alarms=[dict(arm=name, k=fitted[name].k, **_alarm_counts(fitted[name], states)) for name in names],
        thresholds=thresholds, threshold_source="fitted_dev1" if panel.split == "dev1" else "locked_dev1",
        coordinate_changes=[dict(**asdict(p), packed_changes_by_question=counts)
                            for p, counts in zip(pairs, coord_changes, strict=True)],
        mask_manifest=dict(path=str(mask_path), sha256=mask_sha, visible_rows=len(masks)),
        prediction_input_hash_counts={name: sum("input_sha256" in p for p in panel.pred[name].values())
                                      for name in names},
    )


def report(panel, pairs, out, *, receipts=()):
    data = summarize(panel, pairs, e.MAN / f"{panel.split}-masks.jsonl")
    out = Path(out)
    out.mkdir(exist_ok=False)
    for name in ("arms", "pairs", "alarms"):
        quality.csv_table(out / f"{name}.csv", data.pop(name))
    e.write(out / "receipt.json", dict(
        **data, split=panel.split, seed=panel.seed, reorder=panel.reorder, batch=panel.batch,
        n_workpieces=len(panel.rows), sources=panel.sources, parent_receipts=list(receipts),
        code={Path(module.__file__).name: e.digest(module.__file__)
              for module in (quality, stats, diagnostics)},
        utilization_sha256=e.digest(__file__),
        outputs={path.name: e.digest(path) for path in sorted(out.glob("*.csv"))},
        bit_order=list(_FIELDS), coverage="any selected original raster cell intersects the locked mask",
        threshold_joint="thresholded visibility and original greedy type and location",
    ))


def collect_receipts(receipts, names, split):
    """Reverify sealed workers against their parent receipts before analysis."""
    paths, sealed, specs, conditions, provenance = {}, {}, {}, set(), []
    for receipt in receipts:
        raw = receipt.read_bytes()
        inventory = json.loads(raw)
        e.check(inventory["split"] == split, f"receipt differs from requested split: {receipt}")
        relevant = names.intersection(inventory["arms"])
        if not relevant:
            continue
        e.check(relevant.isdisjoint(specs), f"arm appears in multiple receipts: {receipt}")
        conditions.add((inventory["seed"], inventory["reorder"], inventory["batch"]))
        specs.update({n: inventory["arms"][n] for n in relevant})
        provenance.append(dict(path=str(receipt), sha256=sha256(raw).hexdigest()))
        for source in inventory["sources"]:
            selected = relevant.intersection(source["arms"])
            if selected:
                path = Path(source["path"])
                prior = sealed.get(str(path))
                if prior:
                    e.check(prior["config"] == source["config"] and prior["files"] == source["files"],
                            f"worker receipts disagree: {path}")
                    selected.update(prior["arms"])
                e.check(e.digest(path.parent / "config.json") == source["config"], f"worker config drift: {path}")
                paths[path.parent] = None
                sealed[str(path)] = dict(source, arms=sorted(selected))
    e.check(specs.keys() == names and len(conditions) == 1, "missing arms or mixed receipt conditions")
    panel = quality.collect(paths, names)
    e.check(panel.specs == specs and panel.split == split
            and conditions == {(panel.seed, panel.reorder, panel.batch)}
            and {s["path"]: s for s in panel.sources} == sealed, "unsealed or changed prediction evidence")
    return panel, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--receipt", type=Path, action="append", required=True)
    parser.add_argument("--split", choices=("dev1", "dev2"), default="dev1")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("BASE", "OTHER"))
    parser.add_argument("--position-pair", nargs=2, action="append", default=[], metavar=("BASE", "OTHER"))
    args = parser.parse_args()
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    pairs = [Pair(*p) for p in args.pair] + [Pair(*p, allow_position_change=True) for p in args.position_pair]
    if not pairs:
        parser.error("supply at least one --pair or --position-pair")
    names = {name for pair in pairs for name in (pair.base, pair.other)}
    panel, provenance = collect_receipts(args.receipt, names, args.split)
    report(panel, pairs, args.out, receipts=provenance)
    print(panel.split, len(pairs), "same-selection pairs verified", args.out)


if __name__ == "__main__":
    main()
