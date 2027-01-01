"""Read out K16 T2 P5 peak confidence on registered dev1 predictions."""
import argparse
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

import analysis_record
from diagnostics import _QUADRANT, _QUADRANTS
import direction_signal
import engine as e
import formal_stats as stats
import joint_factors
from lt.score_io import NONE
import quality


_PAIRS = {route: (f"k16.t2_{route}_p5_constant", f"k16.t2_{route}_p5_peak")
          for route in ("wide", "r2")}
_NAMES = {name for pair in _PAIRS.values() for name in pair}
_STRATA = dict(visible=96, normal=48, invisible=48)
_CUTOFF = 0.5
_DRAWS = 2000
_SEED = 42
_CELL_QUADRANT = np.asarray(_QUADRANT)


def _check_low():
    sentinel = Path(e.ROOT) / ".ops-20270101" / "LOW"
    e.check(not sentinel.exists(), f"peak confidence analysis paused by {sentinel}")


def confidence(scores, selected):
    """Use the raw FP32 rank, resolving ties by original raster order."""
    scores = np.asarray(scores)
    e.check(scores.dtype == np.float32 and scores.shape == (256,) and np.isfinite(scores).all(),
            "expected 256 finite FP32 router scores")
    order = np.argsort(-scores, kind="stable")
    e.check(np.array_equal(np.sort(order[:16]), selected), "raw ranking differs from selected indices")
    first = order[0]
    quadrant = int(_CELL_QUADRANT[first])
    peak = float(scores[first])
    runner_up = float(scores[_CELL_QUADRANT != quadrant].max())
    span = peak - float(scores[order[16]])
    return quadrant, min(1.0, max(0.0, (peak - runner_up) / span)) if span else 0.0


def _validated_model_seed(panel):
    e.check(panel.split == "dev1" and panel.seed in (42, 2027) and type(panel.reorder) is bool
            and panel.batch in (1, 3) and Counter(row["visibility"] for row in panel.rows) == _STRATA
            and panel.specs.keys() == panel.pred.keys() == panel.layout.keys() == _NAMES,
            "expected the four locked arms on one complete dev1 panel")
    model_seeds = set()
    for route, pair in _PAIRS.items():
        for name, mode in zip(pair, ("constant", "peak"), strict=True):
            spec = panel.specs[name]
            model = spec["model"]
            e.check((spec["name"], spec["k"], spec["mode"], spec["which"]) == (name, 16, route, "AB")
                    and spec.get("position", "p0") == "p0" and spec.get("router_head") is None
                    and not spec.get("controls") and not model.get("native")
                    and model.get("head") == "p5" and model.get("input_mode") == mode
                    and model["weights"]["step"] == 96,
                    f"wrong K16 T2 P5 condition: {name}")
            model_seeds.add(model["seed"])
    e.check(len(model_seeds) == 1 and model_seeds <= {42, 43, 44}, "mixed or unsupported model seeds")
    for wide, r2 in zip(_PAIRS["wide"], _PAIRS["r2"], strict=True):
        e.check(panel.specs[wide]["model"] == panel.specs[r2]["model"],
                "Wide and R2 must use the same fitted T2 model for each P5 input mode")
    return next(iter(model_seeds))


def _paired_confidence(panel, maps, base, other):
    directions, margins = [], []
    for row in panel.rows:
        gid = row["group_id"]
        constant, peak = (panel.layout[arm][gid] for arm in (base, other))
        context = f"{other}/{gid}"
        e.check(all(constant[key] == peak[key] for key in
                    ("idx", "score_sha", "router_support_ids", "llm_support_ids", "raw", "adapted")),
                f"constant and peak routing or frozen adapter differs: {context}")
        peak_scores = maps[other, gid]
        constant_scores = maps[base, gid]
        e.check(constant_scores.dtype == np.float32 and np.array_equal(constant_scores, peak_scores),
                f"constant and peak raw scores differ: {context}")
        direction, margin = confidence(peak_scores, peak["idx"])
        e.check(peak["hint_direction"] == direction and constant["hint_direction"] == 0,
                f"recorded P5 cue disagrees with its locked rule: {context}")
        directions.append(direction)
        margins.append(margin)
    return np.array(directions), np.array(margins)


def _interval(numerators, denominators):
    valid = denominators > 0
    ci = stats.interval(numerators[valid] / denominators[valid] if valid.any() else None)
    return dict(ci_lo=ci["lo"], ci_hi=ci["hi"], valid_draws=int(valid.sum()),
                invalid_draws=int((~valid).sum()))


def auc_rows(margins, positive, negative, product, products, weights):
    """Pool pair wins overall and within product, and record product denominators."""
    e.check(not (positive & negative).any(), "AUC positive and negative roles overlap")
    n_products = len(products)
    p, n = product[positive], product[negative]
    n_pos = np.bincount(p, minlength=n_products)
    n_neg = np.bincount(n, minlength=n_products)
    pair_wins = np.zeros((n_products, n_products))
    np.add.at(pair_wins, (p[:, None], n[None, :]),
              stats._auc_wins(margins[positive], margins[negative]))
    within_pairs = n_pos * n_neg
    within_wins = pair_wins.diagonal()

    def row(scope, n_positive, n_negative, n_pairs, wins, category=None, **ci):
        return dict(scope=scope, category=category, n_positive=int(n_positive), n_negative=int(n_negative),
                    n_pairs=int(n_pairs), auc=float(wins / n_pairs) if n_pairs else None,
                    ci_lo=ci.get("ci_lo"), ci_hi=ci.get("ci_hi"), valid_draws=ci.get("valid_draws"),
                    invalid_draws=ci.get("invalid_draws"))

    pooled_reps = np.einsum("bi,bi->b", weights @ pair_wins, weights)
    pooled_pairs = (weights @ n_pos) * (weights @ n_neg)
    yield row("all_products", len(p), len(n), len(p) * len(n), pair_wins.sum(),
              **_interval(pooled_reps, pooled_pairs))
    yield row("within_product", len(p), len(n), within_pairs.sum(), within_wins.sum(),
              **_interval(weights @ within_wins, weights @ within_pairs))
    for index, category in enumerate(products):
        yield row("product", n_pos[index], n_neg[index], within_pairs[index], within_wins[index], category)


def _outcomes(rows, predictions):
    values = {key: [] for key in ("alarm", "visible_joint", "visible_recall", "visible_type",
                                 "visible_loc", "visible_loc_without_none")}
    for row in rows:
        questions = {field: row["questions"][field] for field in stats._FIELDS}
        saved = {field: predictions[q["question_id"]] for field, q in questions.items()}
        given = {field: q["option_ids"].get(saved[field]["pred"]) for field, q in questions.items()}
        alarm = given["vis"] == "Yes"
        type_ok = given["type"] == questions["type"]["semantic_answer"]
        loc_ok = given["loc"] == questions["loc"]["semantic_answer"]
        loc_specific = False
        if row["visibility"] == "visible":
            loc = questions["loc"]
            e.check(set(loc["option_ids"].values()) == {*_QUADRANTS, NONE}, "unexpected location choices")
            loc_specific = stats.specific(loc, saved["loc"]["logits"])["specific_top1"]
        for key, result in zip(values, (alarm, alarm and type_ok and loc_ok, alarm, type_ok,
                                        loc_ok, loc_specific), strict=True):
            values[key].append(result)
    return {key: np.array(value, dtype=bool) for key, value in values.items()}


def _transition(before, after, selected, product, weights):
    before, after, labels = before[selected], after[selected], product[selected]
    n = len(labels)
    increase = int((~before & after).sum())
    decrease = int((before & ~after).sum())
    denominator = weights @ np.bincount(labels, minlength=weights.shape[1])
    numerators = weights @ np.bincount(labels, weights=after.astype(int) - before,
                                      minlength=weights.shape[1])
    return dict(n=n, before=int(before.sum()), after=int(after.sum()), increased=increase,
                decreased=decrease, net=increase - decrease, delta=(increase - decrease) / n if n else None,
                **_interval(numerators, denominator))


def _strata_rows(states, high, correct, before, after, product, weights):
    for state in _STRATA:
        members = states == state
        visible = state == "visible"
        endpoints = [key for key in before if key != "alarm"] if visible else ["alarm"]
        for stratum, selected in (("all", members), ("high", members & high), ("low", members & ~high)):
            n = int(selected.sum())
            n_high = int((selected & high).sum())
            n_correct = int((selected & correct).sum()) if visible else None
            summary = dict(visibility=state, stratum=stratum, n_high=n_high,
                           high_rate=n_high / n if n else None, stratum_share=n / int(members.sum()),
                           direction_correct=n_correct, direction_accuracy=n_correct / n if visible and n else None)
            for metric in endpoints:
                change = _transition(before[metric], after[metric], selected, product, weights)
                yield dict(**summary, metric=metric, **change,
                           rescued=change["increased"] if visible else None,
                           lost=change["decreased"] if visible else None)


def analyze(panel, maps):
    model_seed = _validated_model_seed(panel)
    budgets = stats._validate_predictions(panel.pred, stats._questions(panel.rows))
    e.check(set(budgets.values()) == {16}, "predictions do not use K16")
    products, product = np.unique([r["category"] for r in panel.rows], return_inverse=True)
    weights = stats._counts(len(products), _DRAWS, _SEED)
    states = np.array([r["visibility"] for r in panel.rows])
    visible = states == "visible"
    truth = np.full(len(states), -1)
    truth[visible] = [_QUADRANTS.index(r["loc"]) for r in panel.rows if r["visibility"] == "visible"]
    margin_rows, strata_rows = [], []
    for route, (base, other) in _PAIRS.items():
        _check_low()
        prefix = dict(route=route, base=base, other=other, support_seed=panel.seed,
                      reorder=panel.reorder, batch=panel.batch, model_seed=model_seed)
        directions, margins = _paired_confidence(panel, maps, base, other)
        correct = directions == truth
        for comparison, positive, negative in (
            ("correct_vs_incorrect_visible_direction", visible & correct, visible & ~correct),
            ("visible_vs_normal", visible, states == "normal"),
            ("visible_vs_invisible", visible, states == "invisible"),
        ):
            margin_rows.extend(dict(**prefix, comparison=comparison, **row)
                               for row in auc_rows(margins, positive, negative, product, products, weights))
        before, after = (_outcomes(panel.rows, panel.pred[arm]) for arm in (base, other))
        strata_rows.extend(dict(**prefix, **row) for row in
                           _strata_rows(states, margins >= _CUTOFF, correct, before, after, product, weights))
    return margin_rows, strata_rows


def report(out, attempts, argv):
    _check_low()
    panel, provenance = joint_factors._collect(attempts, _NAMES)
    e.check({Path(source["path"]).parent for source in panel.sources} ==
            {Path(attempt).resolve() for attempt in attempts}, "each attempt must supply a selected arm")
    _validated_model_seed(panel)
    _check_low()
    maps = direction_signal.gpu_maps(panel, _NAMES)
    margins, strata = analyze(panel, maps)
    _check_low()
    out.mkdir(parents=True, exist_ok=False)
    tables = {"peak-margin.csv": margins, "peak-strata.csv": strata}
    for filename, rows in tables.items():
        quality.csv_table(out / filename, rows)
    e.write(out / "receipt.json", dict(
        command=["CUDA_VISIBLE_DEVICES=", "bash", "with-e001.sh", "-m", "peak_margin", *argv],
        split=panel.split, seed=panel.seed, support_seed=panel.seed, reorder=panel.reorder, batch=panel.batch,
        n_workpieces=len(panel.rows), sources=panel.sources, arms=panel.specs, pairs=list(_PAIRS.values()),
        draws=_DRAWS, bootstrap_seed=_SEED, **provenance,
        definitions=dict(
            confidence="clip((maximum grid score minus best other-quadrant score) / "
                       "(maximum grid score minus 17th-ranked grid score), 0, 1); zero when span is zero",
            scores="original 256 FP32 scores, descending with raster-order ties; both arms match per workpiece",
            direction="raster quadrant of the top cell, compared with the manifest location on visible workpieces",
            strata="high is confidence >= 0.5; stratum_share divides by all workpieces in the same visibility role",
            auc="higher confidence favors the named positive role; each tied positive-negative pair receives 0.5",
            within_product="sum of pair wins divided by sum of pair counts within products",
            bootstrap="product clusters sampled with replacement from the complete panel, seed 42, "
                      "2,000 draws; 2.5th and 97.5th percentiles over nonzero denominators. "
                      "Each drawn cluster contributes its within-product pairs once per occurrence.",
            delta="peak minus constant; transition counts and rates use the named stratum as denominator",
            visible_joint="all three recorded full-vocabulary first answers correct on a visible workpiece",
            visible_loc_without_none="highest quadrant candidate logit in displayed option order, "
                                     "excluding only the no-defect choice",
            alarm="recorded full-vocabulary first answer is Yes; normal and invisible workpieces stay separate",
        ),
        layout_checks={route: len(panel.rows) for route in _PAIRS},
        analysis={Path(file).name: e.digest(file) for file in
                  (__file__, direction_signal.__file__, quality.__file__, stats.__file__,
                   joint_factors.__file__, analysis_record.__file__)},
        outputs={filename: e.digest(out / filename) for filename in tables},
    ))
    return margins, strata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--attempt", action="append", required=True, type=Path)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    margins, strata = report(args.out, args.attempt, argv)
    print(f"{len(margins)} AUC rows and {len(strata)} stratum rows written to {args.out}")


if __name__ == "__main__":
    main()
