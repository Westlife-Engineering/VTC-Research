"""Compare fixed and label-selected K16 P5 directions using saved dev1 location answers."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import numpy as np

import analysis_record
import direction_signal
import engine as e
import formal_stats as stats
import joint_factors
from lt.score_io import NONE
import peak_components
import quality
import transfer_cue
import utilization
from diagnostics import _QUADRANTS


_PREFIX = dict(t1="k16.t2_wide_p5_peak_", t3="k16.transfer_t3_wide_", t4="k16.transfer_t4_wide_")
_FLIPS = ("centered", "centered_lr", "centered_ud", "centered_opposite")
_RULES = ("zero", *_FLIPS)
_TRUTH = "truth_selected"
_COMPARISONS = (
    ("zero_to_peak", "zero", "centered"),
    ("zero_to_truth_selected", "zero", _TRUTH),
    ("peak_to_truth_selected", "centered", _TRUTH),
    ("zero_to_flip_lr", "zero", "centered_lr"),
    ("zero_to_flip_ud", "zero", "centered_ud"),
    ("zero_to_flip_opposite", "zero", "centered_opposite"),
)
_STRATA = dict(visible=96, normal=48, invisible=48)
_DRAWS = 2000
_NORM_ATOL = 1e-6


def _check_low():
    sentinel = Path(e.ROOT) / ".ops-20270101" / "LOW"
    e.check(not sentinel.exists(), f"direction probe paused by {sentinel}")


def _arm(stage, rule):
    return _PREFIX[stage] + rule


def _stages(values):
    e.check(values and len(values) == len(set(values)) and set(values) <= _PREFIX.keys(),
            "expected distinct stages from t1, t3 and t4")
    return tuple(stage for stage in _PREFIX if stage in values)


def _names(stages):
    return {_arm(stage, rule) for stage in stages for rule in _RULES}


def _validate_specs(panel, stages):
    expected = _names(stages)
    e.check(panel.split == "dev1" and panel.batch == 3 and type(panel.reorder) is bool
            and Counter(row["visibility"] for row in panel.rows) == _STRATA
            and panel.specs.keys() == panel.pred.keys() == panel.layout.keys() == expected,
            "expected the locked five-arm groups on a complete dev1 B3 panel")
    allowed = {(42, False), (2027, False), (42, True)} if stages == ("t4",) else {(42, False)}
    e.check((panel.seed, panel.reorder) in allowed, "alternate support or option order requires only --stage t4")
    models = {}
    for stage in stages:
        zero = panel.specs[_arm(stage, "zero")]
        model = zero["model"]
        e.check(zero["k"] == 16 and zero["mode"] == "wide" and zero["which"] == "AB"
                and zero.get("position", "p0") == "p0" and zero.get("router_head") is None
                and not model.get("native") and not model.get("details")
                and model["seed"] == 42 and model["head"] == "p5" and model["input_mode"] == "peak",
                f"unexpected K16 Wide P5 settings: {stage}")
        for rule in _RULES:
            name = _arm(stage, rule)
            e.check(panel.specs[name] == dict(zero, name=name, controls=dict(output_mode=rule)),
                    f"unmatched position control: {name}")
        if stage == "t1":
            e.check(not {"adapter_from", "composite", "recipient"} & model.keys(),
                    "T1 should use the adapter already preserved in the donor")
        else:
            e.check(model["recipient"] == f"{stage}_wide" and utilization._sha256(model["composite"]),
                    f"wrong adapter recipient: {stage}")
        models[stage] = model
    donor = next(iter(models.values()))["weights"]
    e.check(all(model["weights"] == donor for model in models.values()), "different P5 donors across stages")
    return models


def _checkpoint(record, step):
    path = Path(record["path"])
    e.check(path.is_absolute() and path == path.resolve() and path.is_relative_to(Path(e.ROOT).resolve() / "runs")
            and path.name == f"step-{step:04d}.pt" and record["step"] == step
            and all(utilization._sha256(record[key]) for key in ("sha256", "weights")),
            "expected the locked final E003 checkpoint")


def _verify_models(models):
    """Verify the donor and each recorded adapter composition on CPU."""
    _check_low()
    donor = next(iter(models.values()))["weights"]
    _checkpoint(donor, 96)
    trained, fit = transfer_cue.endpoint(donor)
    e.check(tuple(trained[k] for k in ("type", "mode", "head", "input_mode", "seed"))
            == ("t2", "wide", "p5", "peak", 42) and fit["adapter_in"] == fit["adapter_out"],
            "wrong frozen K16 Wide T2 donor")
    net = e.Branch(42, head="p5", input_mode="peak")
    e.load(net, donor)
    geometry = peak_components.geometry(net.head.vectors.detach())
    e.check(all(norm > 0 for norm in geometry["centered"]), "degenerate centered P5 vector")
    for stage, model in models.items():
        if stage == "t1":
            continue
        _check_low()
        _checkpoint(model["adapter_from"], 96 if stage == "t3" else 384)
        e.check(transfer_cue.attach(deepcopy(net), model) == model["composite"],
                f"composed P5 model differs from recorded {stage} recipient")
    return geometry


def _verify_layouts(panel, stages, maps, norms):
    budgets = stats._validate_predictions(panel.pred, stats._questions(panel.rows))
    e.check(set(budgets.values()) == {16}, "wrong prediction budget")
    directions, report = {}, {}
    shared = {}
    stable_fields = ("idx", "raw", "score_sha", "a_sha256", "grid_coords", "router_support_ids", "llm_support_ids")
    for stage in stages:
        _check_low()
        zero = _arm(stage, "zero")
        for rule in _FLIPS:
            utilization._check_layouts(panel, utilization.Pair(zero, _arm(stage, rule)), budgets)
        tally = {rule: dict(nonzero_writes=0, max_abs_norm_error=0.0) for rule in _RULES}
        for row in panel.rows:
            gid = row["group_id"]
            anchor = panel.layout[zero][gid]
            route = [anchor[key] for key in stable_fields]
            e.check(shared.setdefault(gid, route) == route, f"routing changed across adapter stages: {gid}")
            values = maps[zero, gid]
            peak, _ = direction_signal.votes(values, 16, anchor["idx"])["maximum"]
            e.check(directions.setdefault(gid, peak) == peak, f"different original peak by adapter: {gid}")
            packed_by_final = {field: {} for field in e.SINGLES}
            final_by_packed = {field: {} for field in e.SINGLES}
            for rule in _RULES:
                name = _arm(stage, rule)
                item = panel.layout[name][gid]
                tag = f"{name}/{gid}"
                e.check(item["adapted"] == anchor["adapted"] and np.array_equal(maps[name, gid], values)
                        and item["score_sha"] == anchor["score_sha"] and item["hint_direction"] == peak
                        and all(utilization._sha256(item.get(key)) for key in ("adapted", "final", "logits_sha256")),
                        f"unexpected frozen features, routed score or original cue: {tag}")
                rms = item["hint_rel"]
                expected = 0.0 if rule == "zero" else norms[peak]
                e.check(type(rms) in (float, int) and np.isfinite(rms) and abs(rms - expected) <= _NORM_ATOL,
                        f"unexpected P5 hint RMS: {tag}")
                if rule == "zero":
                    e.check(rms == 0 and item["final"] == item["adapted"], f"zero hint changed features: {tag}")
                tally[rule]["nonzero_writes"] += int(item["final"] != item["adapted"])
                tally[rule]["max_abs_norm_error"] = max(tally[rule]["max_abs_norm_error"], abs(rms - expected))
                for field in e.SINGLES:
                    qid = row["questions"][field]["question_id"]
                    pred = panel.pred[name][qid]
                    ds = pred.get("input_sha256")
                    final = item["final"]
                    e.check(utilization._sha256(ds)
                            and packed_by_final[field].setdefault(final, ds) == ds
                            and final_by_packed[field].setdefault(ds, final) == final,
                            f"packed input inconsistent with adapted slot: {tag}/{field}")
        report[stage] = dict(workpieces=len(panel.rows), arms=tally)
    return directions, report


@dataclass(frozen=True)
class Observation:
    joint: bool
    loc: bool
    loc_without_none: bool
    versus_other_quadrants: float
    versus_none: float


def _visible_item(row, predictions, peak):
    """Hold the zero replay's raw visibility and type answers fixed."""
    e.check(row["visibility"] == "visible", "direction selection requires a visible workpiece")
    truth = row["loc"]
    correct = _QUADRANTS.index(truth)
    questions = row["questions"]
    zero = predictions["zero"]
    vis, type_q, loc = (questions[field] for field in e.SINGLES)
    gate = (vis["option_ids"].get(zero[vis["question_id"]]["pred"]) == "Yes"
            and type_q["option_ids"].get(zero[type_q["question_id"]]["pred"]) == type_q["semantic_answer"])
    observations = {}
    for rule in _RULES:
        pred = predictions[rule][loc["question_id"]]
        values = dict(zip(pred["option_order"], pred["logits"], strict=True))
        e.check(values.keys() == {*_QUADRANTS, NONE}, "location options must be four quadrants and no defect")
        raw_correct = loc["option_ids"].get(pred["pred"]) == truth
        specific = stats.specific(loc, pred["logits"])["specific_top1"]
        observations[rule] = Observation(
            gate and raw_correct, raw_correct, specific,
            values[truth] - max(values[q] for q in _QUADRANTS if q != truth),
            values[truth] - values[NONE],
        )
    selected = _FLIPS[peak ^ correct]
    observations[_TRUTH] = observations[selected]
    return observations, gate, peak == correct, selected


def _ci(values, products):
    interval = stats.interval(stats._resampled_delta(values, products, _DRAWS) if len(values) else None)
    return interval["lo"], interval["hi"]


def _counting_rows(left, right, products):
    for metric in ("joint", "loc", "loc_without_none"):
        before = np.array([getattr(item, metric) for item in left], dtype=bool)
        after = np.array([getattr(item, metric) for item in right], dtype=bool)
        n = len(before)
        rescued, lost = ~before & after, before & ~after
        delta = rescued.astype(int) - lost
        lo, hi = _ci(delta, products)
        rescue_lo, rescue_hi = _ci(rescued, products)
        loss_lo, loss_hi = _ci(lost, products)
        yield dict(metric=metric, n=n, n_products=len(set(products)), before=int(before.sum()),
                   after=int(after.sum()), rescued=int(rescued.sum()), lost=int(lost.sum()),
                   retained=int((before & after).sum()), rescue_denominator=int((~before).sum()),
                   loss_denominator=int(before.sum()), net=int(delta.sum()), delta=float(delta.mean()) if n else None,
                   ci_lo=lo, ci_hi=hi, rescued_ci_lo=rescue_lo, rescued_ci_hi=rescue_hi,
                   lost_ci_lo=loss_lo, lost_ci_hi=loss_hi)


def _margin_rows(left, right, products):
    for metric in ("versus_other_quadrants", "versus_none"):
        before, after = (np.array([getattr(item, metric) for item in values]) for values in (left, right))
        n = len(before)
        delta = after - before
        lo, hi = _ci(delta, products)
        yield dict(metric=metric, n=n, n_products=len(set(products)),
                   before=float(before.mean()) if n else None, after=float(after.mean()) if n else None,
                   delta=float(delta.mean()) if n else None, ci_lo=lo, ci_hi=hi,
                   increased=int((delta > 0).sum()), decreased=int((delta < 0).sum()))


def analyze(panel, stages, directions):
    counts, margins, selected = [], [], {}
    visible = [row for row in panel.rows if row["visibility"] == "visible"]
    categories = np.array([row["category"] for row in visible])
    for stage in stages:
        _check_low()
        predictions = {rule: panel.pred[_arm(stage, rule)] for rule in _RULES}
        outcomes, gates, correct, choices = zip(*(_visible_item(row, predictions, directions[row["group_id"]])
                                                  for row in visible), strict=True)
        selected[stage] = dict(Counter(choices))
        correct = np.asarray(correct, dtype=bool)
        for scope, mask in (("all_visible", np.ones(len(visible), dtype=bool)),
                            ("peak_correct", correct), ("peak_incorrect", ~correct)):
            products = categories[mask]
            gate_open = sum(gate for keep, gate in zip(mask, gates, strict=True) if keep)
            for comparison, base, other in _COMPARISONS:
                info = dict(stage=stage, scope=scope, comparison=comparison,
                            base=_arm(stage, base), other=_arm(stage, other), gate_open=gate_open,
                            selection="label_selected_offline" if other == _TRUTH else "fixed")
                left, right = ([row[rule] for keep, row in zip(mask, outcomes, strict=True) if keep]
                               for rule in (base, other))
                counts.extend(dict(**info, **row) for row in _counting_rows(left, right, products))
                margins.extend(dict(**info, **row) for row in _margin_rows(left, right, products))
    return counts, margins, selected


def _runner_sources(attempts):
    result = {}
    for attempt in attempts:
        root = Path(attempt).resolve()
        hashes = e.read(root / "source.json")
        source = root / "src"
        chosen = {name: hashes[name] for name in ("position_extra.py", "study.py", "inference.py")}
        for name, sha in chosen.items():
            analysis_record.verified(source / name, sha)
        result[str(root)] = chosen
    return result


def report(out, attempts, stages, argv):
    _check_low()
    stages = _stages(stages)
    names = _names(stages)
    panel, provenance = joint_factors._collect(attempts, names)
    e.check({Path(source["path"]).parent for source in panel.sources} ==
            {Path(path).resolve() for path in attempts}, "each attempt must supply a selected direction arm")
    models = _validate_specs(panel, stages)
    gpu_sources = _runner_sources(attempts)
    geometry = _verify_models(models)
    _check_low()
    maps = direction_signal.gpu_maps(panel, names)
    directions, layouts = _verify_layouts(panel, stages, maps, geometry["centered"])
    counts, margins, selected = analyze(panel, stages, directions)
    _check_low()
    out.mkdir(parents=True, exist_ok=False)
    tables = {"direction-probe.csv": counts, "direction-margins.csv": margins}
    for filename, rows in tables.items():
        quality.csv_table(out / filename, rows)
    e.write(out / "receipt.json", dict(
        command=["CUDA_VISIBLE_DEVICES=", "bash", "with-e001.sh", "-m", "direction_probe", *argv],
        split=panel.split, seed=panel.seed, support_seed=panel.seed, reorder=panel.reorder, batch=panel.batch,
        stages=stages, sources=panel.sources, arms=panel.specs, gpu_sources=gpu_sources,
        pairs=[(_arm(stage, a), _arm(stage, b)) for stage in stages for _, a, b in _COMPARISONS],
        n_workpieces=len(panel.rows), n_visible=_STRATA["visible"], draws=_DRAWS,
        layouts=layouts, donor_geometry=geometry, truth_selected_counts=selected, **provenance,
        definitions=dict(
            direction="grid quadrant of the top FP32 routed score, with raster order breaking ties",
            fixed_controls={rule: offset for offset, rule in enumerate(_FLIPS)},
            fixed_control_semantics="write the named XOR transform of the original quadrant at the original centered RMS",
            truth_selected="use visible location truth on CPU to select the matching saved location prediction; "
                           "this label-selected contrast has no deployable interpretation",
            joint="zero replay's raw Yes and correct raw type, combined with the selected arm's correct raw location",
            loc="recorded full-vocabulary first answer from the selected arm",
            loc_without_none="highest of four quadrant candidate logits, in displayed option order on ties",
            margins="true-location candidate logit minus the largest other quadrant logit or the no-defect logit",
            bootstrap="paired whole-product bootstrap within each scope, 2,000 draws with seed 42, "
                      "2.5th and 97.5th percentiles; rescue and loss intervals divide by the scope size",
            norm_tolerance=_NORM_ATOL,
        ),
        analysis={Path(file).name: e.digest(file) for file in
                  (__file__, direction_signal.__file__, quality.__file__, stats.__file__, joint_factors.__file__,
                   analysis_record.__file__, peak_components.__file__, transfer_cue.__file__, utilization.__file__)},
        outputs={filename: e.digest(out / filename) for filename in tables},
    ))
    return counts, margins


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--attempt", action="append", required=True, type=Path)
    parser.add_argument("--stage", action="append", choices=tuple(_PREFIX))
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    counts, margins = report(args.out, args.attempt, args.stage or tuple(_PREFIX), argv)
    print(f"{len(counts)} probe rows and {len(margins)} margin rows written to {args.out}")


if __name__ == "__main__":
    main()
