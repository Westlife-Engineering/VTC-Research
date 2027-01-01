"""Decompose E003 joint accuracy on dev1 attempts or a complete locked dev2 report."""
import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

import analysis_record
import engine as e
import formal_stats as stats
from lt.score_io import NONE
import quality


_DETAILS = ("type", "loc")
_STRATA = dict(visible=96, normal=48, invisible=48)
_DRAWS = 2000


@dataclass
class Outcomes:
    gate: np.ndarray
    detail: np.ndarray
    joint: np.ndarray
    residual: np.ndarray


def _outcomes(name, rows, predictions):
    gates, details, joints, exceptions, mismatches = [], [], [], Counter(), []
    for row in rows:
        # The parent manifest also carries a combined question that E003 never asks.
        questions = {field: row["questions"][field] for field in stats._FIELDS}
        saved = {field: predictions[questions[field]["question_id"]] for field in ("vis", *_DETAILS)}
        answer = {field: q["option_ids"].get(saved[field]["pred"]) for field, q in questions.items()}
        yes = answer["vis"] == "Yes"
        gate = yes and all(answer[field] not in (None, NONE) for field in _DETAILS)
        joint = yes and all(answer[field] == questions[field]["semantic_answer"] for field in _DETAILS)
        specific = []
        tied, differs = {}, {}
        for field in _DETAILS:
            question, prediction = questions[field], saved[field]
            logits = prediction["logits"]
            choices = [i for i, letter in enumerate(question["letters"]) if question["option_ids"][letter] != NONE]
            winner = max(choices, key=logits.__getitem__)
            tied[field] = sum(logits[i] == logits[winner] for i in choices) > 1
            differs[field] = (tied[field] and answer[field] not in (None, NONE)
                              and prediction["pred"] != question["letters"][winner])
            specific.append(stats.specific(question, logits)["specific_top1"])
        detail = all(specific)
        invalid = {field: value is None for field, value in answer.items()}
        residual = int(joint) - int(gate and detail)
        flags = dict(
            **{f"invalid_{field}": invalid[field] for field in ("vis", *_DETAILS)},
            invalid_any=any(invalid.values()),
            **{f"specific_tie_{field}": tied[field] for field in _DETAILS},
            specific_tie_any=any(tied.values()),
            **{f"full_vocab_tie_break_{field}": differs[field] for field in _DETAILS},
            full_vocab_tie_break_any=any(differs.values()),
            factor_mismatch=residual != 0,
            factor_mismatch_specific_tie=bool(residual) and any(tied.values()),
            factor_mismatch_full_vocab_tie_break=bool(residual) and any(differs.values()),
            factor_mismatch_invalid=bool(residual) and any(invalid.values()),
            factor_mismatch_other=bool(residual) and not any(differs.values()),
            residual_positive=residual == 1,
            residual_negative=residual == -1,
        )
        exceptions.update({key: int(flag) for key, flag in flags.items()})
        if residual:
            mismatches.append(dict(workpiece=row["group_id"], gate=int(gate), detail=int(detail),
                                   joint=int(joint), residual=residual,
                                   specific_tie_fields=[field for field in _DETAILS if tied[field]],
                                   full_vocab_tie_break_fields=[field for field in _DETAILS if differs[field]],
                                   invalid_fields=[field for field, flag in invalid.items() if flag]))
        gates.append(gate)
        details.append(detail)
        joints.append(joint)
    g, d, j = (np.asarray(bits, dtype=bool) for bits in (gates, details, joints))
    return (Outcomes(g, d, j, j.astype(np.int8) - (g & d)),
            dict(arm=name, n=len(rows), **exceptions), mismatches)


def _transition(before, after, ids, categories):
    stats_row = stats._paired_rates(before, after, ids, categories, _DRAWS, True, False)
    return dict(n=stats_row["n"], products=stats_row["products"],
                before=stats_row["base"]["numerator"], after=stats_row["other"]["numerator"],
                rescued=stats_row["rescued"], lost=stats_row["lost"], retained=stats_row["retained"],
                rescue_denominator=stats_row["rescue_denominator"], loss_denominator=stats_row["loss_denominator"],
                delta=stats_row["delta"], ci_lo=stats_row["ci95"]["lo"], ci_hi=stats_row["ci95"]["hi"])


def _effect(values, categories, divisor=1):
    draws = stats._resampled_delta(values, categories, _DRAWS)
    ci = stats.interval(None if draws is None else draws / divisor)
    return dict(numerator=int(values.sum()), delta=float(values.mean()) / divisor,
                ci_lo=ci["lo"], ci_hi=ci["hi"])


def _pair(left, right, ids, categories):
    q00, q01 = left.gate & left.detail, left.gate & right.detail
    q10, q11 = right.gate & left.detail, right.gate & right.detail
    a, b, c, d = (bits.astype(np.int8) for bits in (q00, q01, q10, q11))
    gate_twice = (c - a) + (d - b)
    detail_twice = (b - a) + (d - c)
    residual_delta = right.residual - left.residual
    joint_delta = right.joint.astype(np.int8) - left.joint
    e.check(np.array_equal(gate_twice + detail_twice, 2 * (d - a))
            and np.array_equal(d - a + residual_delta, joint_delta), "joint factor arithmetic does not close")
    all_visible = np.ones(len(ids), dtype=bool)
    both_gates = left.gate & right.gate
    row = dict(n_visible=len(ids), products=len(set(categories)), g0d0=int(a.sum()), g0d1=int(b.sum()),
               g1d0=int(c.sum()), g1d1=int(d.sum()), g0_pass=int(left.gate.sum()), g1_pass=int(right.gate.sum()),
               residual_base=int(left.residual.sum()), residual_other=int(right.residual.sum()))
    for prefix, before, after, members in (
        ("d_at_g0", q00, q01, all_visible),
        ("d_at_g1", q10, q11, all_visible),
        ("d_both_gate", left.detail, right.detail, both_gates),
        ("d", left.detail, right.detail, all_visible),
        ("j", left.joint, right.joint, all_visible),
    ):
        outcome = _transition(before[members], after[members], ids[members], categories[members])
        row.update({f"{prefix}_{key}": value for key, value in outcome.items()})
    for prefix, values, divisor in (("gate_effect", gate_twice, 2), ("detail_effect", detail_twice, 2),
                                    ("gd", d - a, 1), ("residual", residual_delta, 1)):
        row.update({f"{prefix}_{key}": value for key, value in _effect(values, categories, divisor).items()})
    return row


def _pairs(pairs):
    ordered = [tuple(pair) for pair in pairs]
    e.check(ordered and all(len(pair) == 2 and pair[0] != pair[1] for pair in ordered),
            "expected pairs of distinct arms")
    e.check(len(ordered) == len(set(ordered)), "duplicate paired contrasts")
    return ordered


def analyze(panel, pairs):
    e.check(panel.split == "dev1", "expected the complete dev1 panel")
    return _analyze(panel, pairs)


def _analyze(panel, pairs):
    pairs = _pairs(pairs)
    names = {name for pair in pairs for name in pair}
    e.check(Counter(row["visibility"] for row in panel.rows) == _STRATA, "incomplete panel strata")
    e.check(names <= panel.specs.keys() and names <= panel.pred.keys(), "unknown paired arm")
    budgets = stats._validate_predictions({name: panel.pred[name] for name in sorted(names)},
                                          stats._questions(panel.rows))
    e.check(all(budgets[name] == panel.specs[name]["k"] for name in names), "prediction budget drift")
    visible = [row for row in panel.rows if row["visibility"] == "visible"]
    ids = np.asarray([row["group_id"] for row in visible])
    categories = np.asarray([row["category"] for row in visible])
    observed, exceptions, mismatches = {}, [], {}
    for name in sorted(names):
        observed[name], counts, mismatches[name] = _outcomes(name, visible, panel.pred[name])
        exceptions.append(counts)
    table = [dict(base=a, other=b, base_k=budgets[a], other_k=budgets[b],
                  **_pair(observed[a], observed[b], ids, categories)) for a, b in pairs]
    return table, exceptions, mismatches


def _collect(attempts, names):
    """Validate scope and registered byte seals before reading the selected predictions."""
    root = Path(e.ROOT).resolve()
    roots = [Path(path).resolve() for path in attempts]
    runs = root / "runs"
    e.check(roots and len(roots) == len(set(roots))
            and all(path.is_relative_to(runs) and len(path.relative_to(runs).parts) == 2 and
                    path.name.startswith("attempt-") for path in roots), "invalid or duplicate attempt path")
    conditions, revisions, selected, sources = set(), set(), {}, []
    for attempt in roots:
        raw = (attempt / "config.json").read_bytes()
        config, digest = json.loads(raw), sha256(raw).hexdigest()
        jobs = config["spec"]["jobs"]
        for job in jobs:
            seed, reorder, batch = job["support_seed"], job["reorder"], job.get("batch", 3)
            e.check(job["module"] == "study" and job["action"] == "evaluate" and job["split"] == "dev1"
                    and seed in (42, 2027) and type(reorder) is bool and batch in (1, 3),
                    "attempt is outside the dev1 evaluation condition")
            allowed = set(e.file_names("dev1", seed)) | set(e.file_names("dev1", seed, True))
            e.check(config["manifests"] and set(config["manifests"]) <= allowed, "manifest outside dev1 condition")
            conditions.add((seed, reorder, batch, job["decoder"]))
        revisions.add((config["e001"], config["model"], config["data"]))
        for rank, job in enumerate(jobs):
            arms = [arm for arm in job["arms"] if arm["name"] in names]
            if not arms:
                continue
            matched = sorted(arm["name"] for arm in arms)
            e.check(len(matched) == len(set(matched)) and set(matched).isdisjoint(selected),
                    "duplicate selected arm across workers or attempts")
            selected.update({arm["name"]: arm for arm in arms})
            worker = attempt / f"worker-{rank}"
            inventory = e.read(attempt / "evidence.json")
            sources.append(dict(path=str(worker), arms=matched, config=digest,
                                files={name: inventory[f"{worker.name}/{name}"]["sha256"]
                                       for name in sorted(analysis_record.RAW)}))
    e.check(selected.keys() == names and len(conditions) == len(revisions) == 1,
            "missing selected arm or mixed split, support, options, batch, decoder or revisions")
    training_seeds = {arm["model"].get("seed", 42) for arm in selected.values() if not arm["model"].get("native")}
    e.check(len(training_seeds) <= 1 and training_seeds <= {42, 43, 44}, "mixed or unsupported training seeds")

    analysis_record.quota(root)
    parents, sealed_attempts, _ = analysis_record.check_sources(root, sources, "dev1", require_registered=True)
    seed, reorder, batch, decoder = conditions.pop()
    manifests = analysis_record.validate_panel_inputs(e, dict(split="dev1", seed=seed, coverage=False),
                                                     sealed_attempts)
    analysis_record.quota(root)
    panel = quality.collect([path for path in roots if path in sealed_attempts], names)
    e.check((panel.split, panel.seed, panel.reorder, panel.batch) == ("dev1", seed, reorder, batch)
            and panel.specs == selected and panel.sources == sources, "quality replay differs from sealed sources")
    return panel, dict(manifests=manifests, decoder=decoder, training_seed=next(iter(training_seeds), None),
                       parents={name: {k: v for k, v in value.items() if k != "record"}
                                for name, value in parents.items()},
                       attempts={str(path): dict(config_sha256=value[1], evidence=value[3])
                                 for path, value in sealed_attempts.items()})


def report(out, attempts, pairs):
    pairs = _pairs(pairs)
    panel, provenance = _collect(attempts, {name for pair in pairs for name in pair})
    return _write(out, panel, pairs, provenance, analyze(panel, pairs))


def confirmed(out, receipt):
    """Only evaluate contrasts explicitly identified for decomposition before confirmation."""
    import confirmation as cc
    import fixed_gate
    import utilization
    path = Path(receipt).resolve()
    source_sha = e.digest(path)
    doc, design = analysis_record.receipt_inputs(path, "dev2")
    fixed_gate._check_source_inventory(doc)
    for filename, sha in doc["outputs"].items():
        analysis_record.verified(path.with_name(filename), sha)
    manifests, locks, lock = fixed_gate._dev2_inputs(doc)
    root = Path(lock["index"]).parent
    item, = [x for x in cc.inspect(root) if x["tag"] == lock["tag"]]
    frozen = e.read(root / (item["tag"] + ".json"))
    e.check(item["design"] == design and doc["arms"] == {a["name"]: a for a in frozen["arms"]}
            and e.read(path.with_name("thresholds.json")) == frozen["thresholds"],
            "receipt differs from confirmation")
    pairs = _pairs(item["factor_pairs"])
    names = {name for pair in pairs for name in pair}
    panel, parents = utilization.collect_receipts([path], names, "dev2")
    e.check(all(panel.thresholds[n] == frozen["thresholds"][n] for n in names)
            and e.digest(path) == source_sha, "changed confirmation inputs")
    e.check(all((Path(__file__).parent / "results" / "runs" /
                 (Path(s["path"]).parent.parent.name + ".json")).is_file() for s in panel.sources),
            "unregistered confirmation worker")
    provenance = dict(manifests=manifests, parent_receipts=parents, confirmation=lock,
                      training_seed=item["model_seed"], dev1_locks=locks,
                      verification={Path(m.__file__).name: e.digest(m.__file__)
                                    for m in (cc, fixed_gate, utilization)})
    return _write(out, panel, pairs, provenance, _analyze(panel, pairs))


def _write(out, panel, pairs, provenance, results):
    table, exceptions, mismatches = results
    analysis_record.quota(Path(e.ROOT))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    tables = {"joint-factors.csv": table, "joint-factor-exceptions.csv": exceptions}
    for filename, rows in tables.items():
        quality.csv_table(out / filename, rows)
    e.write(out / "receipt.json", dict(
        split=panel.split, seed=panel.seed, reorder=panel.reorder, batch=panel.batch, arms=panel.specs,
        pairs=pairs, sources=panel.sources, draws=_DRAWS, n_workpieces=len(panel.rows),
        bootstrap=dict(unit="category", seed=stats._SEED, draws=_DRAWS, percentiles=[2.5, 97.5]),
        **provenance, mismatches=mismatches, shapley_denominator=2,
        definitions=dict(
            gate="original Yes and both original detail answers are legal specific options",
            detail="both top non-empty detail options are correct using E001 option order to resolve ties",
            joint="original first-answer Yes and both original detail answers correct",
            crosses="g0d0 and g1d1 use each arm's own factors; g0d1 uses base G and other D, and g1d0 the reverse",
            fixed_gate="D change with base or other gate fixed, denominator all visible workpieces",
            d_both_gate="D change conditional on both gates passing, denominator that subset",
            effects="gate and detail contributions average the two replacement orders per workpiece; "
                    "divide each effect numerator by 2 for counts, or by twice the sample size for rates",
            residual="original joint minus gate times detail; its paired change closes the original joint difference",
            ties="full_vocab_tie_break records a legal first answer choosing a different tied specific option "
                 "from E001's first displayed maximum",
            rates="other minus base as a fraction of the named denominator",
        ),
        analysis={Path(file).name: e.digest(file) for file in
                  (__file__, quality.__file__, stats.__file__, analysis_record.__file__)},
        outputs={filename: e.digest(out / filename) for filename in tables},
    ))
    return table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--attempt", action="append", type=Path)
    mode.add_argument("--confirmed", type=Path)
    parser.add_argument("--pair", action="append", nargs=2, metavar=("BASE", "OTHER"))
    args = parser.parse_args(argv)
    e.check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "run with CUDA_VISIBLE_DEVICES='' via with-e001.sh")
    analysis_record.quota(Path(e.ROOT))
    if args.confirmed:
        e.check(not args.pair, "dev2 uses the prespecified factor pairs")
        rows = confirmed(args.out, args.confirmed)
    else:
        e.check(args.pair, "dev1 requires explicit --pair entries")
        rows = report(args.out, args.attempt, args.pair)
    print(f"{len(rows)} verified joint factor contrasts written to {args.out}")


if __name__ == "__main__":
    main()
