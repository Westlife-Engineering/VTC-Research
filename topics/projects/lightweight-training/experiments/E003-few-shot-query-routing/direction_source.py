"""Compare A, B, AB and ABCD peak directions on fixed Wide AB forward evidence."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

import analysis_record
from diagnostics import _QUADRANTS
import direction_probe as probe
import direction_signal
import engine as e
import formal_stats as stats
import joint_factors
import quality
import utilization


_STAGES = ("t1", "t3", "t4")
_ROUTE_ARMS = {source: f"k16.wide_{source.lower()}" for source in ("A", "B", "AB", "ABCD")}
_PAIRS = (("A", "AB"), ("B", "AB"), ("A", "B"), ("AB", "ABCD"))
_CONDITION = ("dev1", 42, False, 3)
_SAME_AB = ("idx", "raw", "score_sha", "a_sha256", "grid_coords", "router_support_ids", "llm_support_ids")


def _probe_receipt(path):
    path = Path(path).resolve()
    e.check(path.is_relative_to(Path(e.ROOT).resolve() / "scores") and path.name == "receipt.json",
            "expected a direction probe receipt under the E003 scores directory")
    contents = path.read_bytes()
    document = json.loads(contents)
    e.check(tuple(document[key] for key in ("split", "support_seed", "reorder", "batch")) == _CONDITION
            and document["training_seed"] == 42 and tuple(document["stages"]) == _STAGES
            and document["n_visible"] == 96 and document["n_workpieces"] == 192
            and document["draws"] == 2000 and document["command"][3:5] == ["-m", "direction_probe"]
            and document["definitions"]["fixed_controls"] == {rule: i for i, rule in enumerate(probe._FLIPS)}
            and set(document["outputs"]) == {"direction-probe.csv", "direction-margins.csv"},
            "expected the primary three-stage direction probe")
    for name, digest in document["outputs"].items():
        analysis_record.verified(path.parent / name, digest)
    attempts = list(dict.fromkeys(Path(source["path"]).parent for source in document["sources"]))
    e.check({str(attempt) for attempt in attempts} == document["attempts"].keys(), "inconsistent probe attempts")
    return document, attempts, dict(path=str(path), sha256=sha256(contents).hexdigest())


def _collect_probe(path):
    document, attempts, seal = _probe_receipt(path)
    probe._check_low()
    names = probe._names(_STAGES)
    panel, provenance = joint_factors._collect(attempts, names)
    e.check(panel.sources == document["sources"] and panel.specs == document["arms"]
            and all(document[key] == provenance[key] for key in ("manifests", "decoder", "parents", "attempts"))
            and probe._runner_sources(attempts) == document["gpu_sources"],
            "registered probe evidence differs from its receipt")
    probe._validate_specs(panel, _STAGES)
    probe._check_low()
    maps = direction_signal.gpu_maps(panel, names)
    directions, layout_checks = probe._verify_layouts(panel, _STAGES, maps, document["donor_geometry"]["centered"])
    e.check(layout_checks == document["layouts"], "probe layout replay differs from its receipt")
    return panel, provenance, maps, directions, dict(**seal, outputs=document["outputs"], layout_checks=layout_checks)


def _validate_route_panel(panel, probe_panel):
    names = set(_ROUTE_ARMS.values())
    e.check((panel.split, panel.seed, panel.reorder, panel.batch) == _CONDITION and panel.rows == probe_panel.rows
            and panel.specs.keys() == panel.pred.keys() == panel.layout.keys() == names,
            "expected the same primary dev1 panel for all four Wide score maps")
    model = panel.specs[_ROUTE_ARMS["AB"]]["model"]
    e.check(model["seed"] == 42 and not model.get("head") and not model.get("native")
            and not model.get("details") and model["weights"]["step"] == 384,
            "expected the frozen T1 router reference arms")
    for source, name in _ROUTE_ARMS.items():
        spec = panel.specs[name]
        e.check((spec["name"], spec["k"], spec["mode"], spec["which"]) == (name, 16, "wide", source)
                and spec["model"] == model and spec.get("position", "p0") == "p0"
                and not spec.get("controls") and spec.get("router_head") is None,
                f"unexpected router map condition: {name}")


def _score_directions(panel, maps, probe_panel, probe_maps, probe_peaks):
    """Use only routed scores for the arm assignment, before looking at answer truth."""
    directions = {}
    for row in panel.rows:
        gid = row["group_id"]
        route_ab = panel.layout[_ROUTE_ARMS["AB"]][gid]
        probe_ab_name = probe._arm("t1", "zero")
        probe_ab = probe_panel.layout[probe_ab_name][gid]
        e.check(all(route_ab[key] == probe_ab[key] for key in _SAME_AB)
                and route_ab["adapted"] == probe_ab["adapted"]
                and np.array_equal(maps[_ROUTE_ARMS["AB"], gid], probe_maps[probe_ab_name, gid]),
                f"reference AB layout, adapter or FP32 scores differ from probe: {gid}")
        banks = [ref[1] for ref in row["refs"][:4]]
        e.check(len(banks) == len(set(banks)) == 4 and row["support_view_ids"] == banks[:1],
                f"expected the four locked same-camera supports and language A: {gid}")
        match = {}
        for source, name in _ROUTE_ARMS.items():
            item = panel.layout[name][gid]
            score = maps[name, gid]
            e.check(item["router_support_ids"] == [banks[ord(letter) - ord("A")] for letter in source]
                    and item["llm_support_ids"] == banks[:1] and item["a_sha256"] == route_ab["a_sha256"]
                    and utilization._sha256(item["a_sha256"]) and score.dtype == np.float32,
                    f"unexpected support identity or original scores: {name}/{gid}")
            match[source] = direction_signal.votes(score, 16, item["idx"])["maximum"][0]
        e.check(match["AB"] == probe_peaks[gid], f"original AB peak differs from probe: {gid}")
        directions[gid] = match
    return directions


def _assignment(directions):
    """Map a source quadrant to a saved AB forward without consulting predictions."""
    return {source: probe._FLIPS[directions["AB"] ^ quadrant] for source, quadrant in directions.items()}


def _visible_outcomes(row, saved, directions, assignment):
    vis, type_q, loc = [row["questions"][field] for field in e.SINGLES]
    zero = saved["zero"]
    visible = vis["option_ids"].get(zero[vis["question_id"]]["pred"]) == "Yes"
    correct_type = type_q["option_ids"].get(zero[type_q["question_id"]]["pred"]) == type_q["semantic_answer"]
    truth = row["loc"]
    result = {}
    for source, rule in assignment.items():
        pred = saved[rule][loc["question_id"]]
        raw_correct = loc["option_ids"].get(pred["pred"]) == truth
        result[source] = dict(
            direction_correct=directions[source] == _QUADRANTS.index(truth),
            loc=raw_correct,
            loc_without_none=stats.specific(loc, pred["logits"])["specific_top1"],
            joint=visible and correct_type and raw_correct,
        )
    return result


def _counts(before, after, products, ids):
    result = stats._paired_rates(before, after, ids, products, 2000, True, False)
    rescue_ci = probe._ci(~before & after, products)
    loss_ci = probe._ci(before & ~after, products)
    return dict(
        n=result["n"], n_products=result["products"], before=result["base"]["numerator"],
        after=result["other"]["numerator"], before_rate=result["base"]["rate"], after_rate=result["other"]["rate"],
        rescued=result["rescued"], lost=result["lost"], retained=result["retained"],
        rescue_denominator=result["rescue_denominator"], loss_denominator=result["loss_denominator"],
        net=result["rescued"] - result["lost"], delta=result["delta"],
        ci_lo=result["ci95"]["lo"], ci_hi=result["ci95"]["hi"],
        rescued_ci_lo=rescue_ci[0], rescued_ci_hi=rescue_ci[1], lost_ci_lo=loss_ci[0], lost_ci_hi=loss_ci[1],
    )


def analyze(panel, directions):
    visible = [row for row in panel.rows if row["visibility"] == "visible"]
    e.check(len(visible) == 96, "expected 96 visible dev1 workpieces")
    ids = np.array([row["group_id"] for row in visible])
    products = np.array([row["category"] for row in visible])
    visible_directions = [directions[gid] for gid in ids]
    assignments = [_assignment(cues) for cues in visible_directions]
    selected = {source: dict(Counter(chosen[source] for chosen in assignments)) for source in _ROUTE_ARMS}
    table = []
    for stage in _STAGES:
        probe._check_low()
        saved = {rule: panel.pred[probe._arm(stage, rule)] for rule in probe._RULES}
        scored = [_visible_outcomes(row, saved, cues, chosen) for row, cues, chosen
                  in zip(visible, visible_directions, assignments, strict=True)]
        for base, other in _PAIRS:
            changed = np.array([cue[base] != cue[other] for cue in visible_directions])
            for scope, mask in (("all_visible", np.ones(len(ids), dtype=bool)), ("direction_changed", changed)):
                chosen = [row for row, include in zip(scored, mask, strict=True) if include]
                for metric in ("direction_correct", "loc", "loc_without_none", "joint"):
                    before, after = (np.array([row[source][metric] for row in chosen], dtype=bool)
                                     for source in (base, other))
                    table.append(dict(stage=stage, base=_ROUTE_ARMS[base], other=_ROUTE_ARMS[other],
                                      base_source=base, other_source=other, scope=scope, metric=metric,
                                      n_changed=int((changed & mask).sum()),
                                      **_counts(before, after, products[mask], ids[mask])))
    return table, selected


def report(out, receipt, route_attempt, argv):
    probe._check_low()
    probe_panel, probe_provenance, probe_maps, peaks, seal = _collect_probe(receipt)
    probe._check_low()
    names = set(_ROUTE_ARMS.values())
    route_panel, route_provenance = joint_factors._collect([route_attempt], names)
    _validate_route_panel(route_panel, probe_panel)
    e.check(all(route_provenance[key] == probe_provenance[key] for key in ("manifests", "decoder", "training_seed")),
            "route and probe manifests, decoder or initialization differ")
    probe._check_low()
    route_maps = direction_signal.gpu_maps(route_panel, names)
    directions = _score_directions(route_panel, route_maps, probe_panel, probe_maps, peaks)
    table, assignments = analyze(probe_panel, directions)
    probe._check_low()
    out.mkdir(parents=True, exist_ok=False)
    file = out / "direction-source.csv"
    quality.csv_table(file, table)
    e.write(out / "receipt.json", dict(
        command=["CUDA_VISIBLE_DEVICES=", "bash", "with-e001.sh", "-m", "direction_source", *argv],
        split=probe_panel.split, seed=probe_panel.seed, support_seed=probe_panel.seed,
        reorder=probe_panel.reorder, batch=probe_panel.batch, training_seed=42,
        stages=_STAGES, route_arms=route_panel.specs, probe_arms=probe_panel.specs,
        sources=[probe_panel.sources, route_panel.sources], probe_receipt=seal,
        probe_provenance=probe_provenance, route_provenance=route_provenance,
        pairs=[(_ROUTE_ARMS[a], _ROUTE_ARMS[b]) for a, b in _PAIRS],
        n_workpieces=len(probe_panel.rows), n_visible=96, draws=2000, bootstrap_seed=42,
        visible_forward_counts=assignments,
        definitions=dict(
            scope="offline fixed Wide AB probe; every forward uses AB-selected query cells and language image A",
            direction="quadrant of the highest original FP32 score from the named retrieval bank; raster ties",
            bank_comparison="A, B, AB and ABCD supply only the direction; the forward always reads AB-selected content",
            assignment="XOR the source quadrant with the original AB peak quadrant to choose a saved centered arm; "
                       "retain the original AB centered RMS and use no labels or model answers to choose the arm",
            direction_changed="subset with unequal source quadrants on the same visible workpiece",
            loc="recorded full-vocabulary location answer from the mapped AB forward",
            loc_without_none="highest of four saved quadrant candidate logits using displayed option order on ties",
            joint="zero AB replay's raw visibility and type plus the mapped AB forward's raw location",
            bootstrap="paired whole-product bootstrap within each scope, 2,000 draws from seed 42; "
                      "rescue and loss intervals use the size of the named scope as denominator",
        ),
        analysis={Path(module).name: e.digest(module) for module in
                  (__file__, probe.__file__, direction_signal.__file__, quality.__file__,
                   stats.__file__, joint_factors.__file__, analysis_record.__file__)},
        outputs={file.name: e.digest(file)},
    ))
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--route-attempt", required=True, type=Path)
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    rows = report(args.out, args.probe, args.route_attempt, argv)
    print(f"{len(rows)} fixed AB direction-source rows written to {args.out}")


if __name__ == "__main__":
    main()
