"""Score sealed Full controls against matching, receipt-verified E002 Full originals."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re
from types import SimpleNamespace

from ivt.spec import ROOT, digest, put, read, sha
from real_eval.paired import (Reading, by_category, matched_slices, mean, paired_transition, rate,
                              roster)
from real_eval.scoring import check_result, require

from . import receipts
from .controls import MODULE, VARIANTS, add_panel_args, protocol, requests, review_inputs
from .questions import make_controls
from .review import SEED


SCHEMA = "e002-review-full-control-scores-v1"
RUN_ID = re.compile(r"[0-9]{8}T[0-9]{6}Z-gpu41-[0-9a-f]{32}")


def run_ids(listing):
    lines = [line.strip() for line in listing.read_text().splitlines()]
    ids = [line for line in lines if line and not line.startswith("#")]
    require(ids and len(ids) == len(set(ids)) and all(RUN_ID.fullmatch(run) for run in ids),
            "Provide a list of unique E002 gpu41 run IDs")
    return ids


def scoring_roster(panel, by_view):
    original = panel.rows("questions")
    native = {view: row["native_image"] for view, row in panel.images.items()}
    mates = {view: panel.mate(view)["view_id"] for view in panel.images}
    controls, gaps = make_controls(original, mates, native, seed=SEED)
    require(controls == panel.rows("controls") and gaps == panel.rows("control_gaps")
            and Counter(f"{g['variant']}:{g['kind']}:{g['reason']}" for g in gaps)
            == panel.lock["control_gaps"], "Frozen control menus, answers or eligibility changed")
    adapter = SimpleNamespace(rows=panel.rows, base_q=panel.questions, keys={"quick": ()},
                              batches={"control": {v: [s for s, _ in batch] for v, batch in by_view.items()}})
    questions, gold, _ = roster(adapter)
    return questions, gold


def load_control_run(directory, panel, spec, by_view, prelock_sha, cal_sha, threshold, band):
    request, exit_row = (read(directory / name) for name in ("request.json", "exit.json"))
    require(request["run_id"] == exit_row["run_id"] == directory.name and request["experiment"] == "E002"
            and request["module"] == MODULE and exit_row["rc"] == 0 and exit_row["conflict"] is False,
            "Require a completed, conflict-free E002 control launcher receipt")
    files = exit_row["files"]
    request_path, snapshot, summary_path, protocol_path, raw = (
        receipts.checked_artifact(directory, rel, files) for rel in (
            "request.json", "snapshot.json", "output/summary.json", "output/protocol.json",
            "output/answers.jsonl.gz"))
    manifest = read(snapshot)
    require(request["source"] == digest(manifest) and re.fullmatch(r"[0-9a-f]{40}", request["git"]),
            "Control launcher source snapshot does not match the receipt")
    actual, summary = read(protocol_path), read(summary_path)
    names = panel.selected("all", actual["index"], actual["total"])
    expected = protocol(panel, spec, names, actual["index"], actual["total"], prelock_sha, cal_sha, threshold, band)
    source_file = str(Path(__file__).with_name("controls.py").resolve().relative_to(ROOT))
    require(expected == actual and manifest[source_file] == actual["controls_code_sha256"]
            and sha(directory / "source" / source_file) == actual["controls_code_sha256"]
            and summary["protocol_sha256"] == sha(protocol_path)
            and summary["outputs_sha256"] == sha(raw), "Control run changed the locked protocol or evidence")
    result = {}
    with gzip.open(raw, "rt", encoding="utf-8") as stream:
        for view in names:
            for stim, input_view in by_view[view]:
                line = next(stream, None)
                require(line is not None, "Missing ordered E002 control prediction")
                row = json.loads(line)
                source = panel.questions[stim.question_id].native_image
                check_result(row, stim, source, "full", "last", 672)
                require(row["nt"] <= stim.limit, "Control generation exceeded its frozen limit")
                result[stim.question_id, stim.variant] = row, input_view
        require(next(stream, None) is None, "Unexpected extra E002 control prediction")
    require(len(result) == summary["requests"] > 0, "Control prediction count changed")
    provenance = dict(run_id=directory.name, git=request["git"], source=request["source"],
                      requests=len(result), request_sha256=sha(request_path), exit_sha256=sha(directory / "exit.json"),
                      summary_sha256=sha(summary_path), outputs_sha256=summary["outputs_sha256"])
    return result, provenance


def original_full(jobs, panel, spec, cal_sha, threshold, band, evidence):
    methods = tuple(spec["selectors"])
    final_sha = spec["artifacts"]["training"]["sha256"] if "s0" in methods else None
    result = {}
    for item in receipts.collect(jobs, panel, methods, threshold, band, cal_sha, final_sha, None, {},
                                 evidence, panel.selected("all", 0, 1)):
        for question in item["questions"]:
            qid = question["question_id"]
            require(qid not in result, "Duplicate original E002 Full question")
            answer = question["answers"]["full"]
            stim = panel.questions[qid]
            source = stim.native_image
            record = dict(**answer, arm="full", edge=672, question_id=qid, source=source,
                          native_image=source, kind=stim.kind, variant="original", repeat=0,
                          prompt_hash=digest(stim.prompt))
            check_result(record, stim, source, "full", "last", 672)
            result[qid] = record
    require(result.keys() == panel.questions.keys(), "Original E002 Full predictions do not cover the review cohort")
    return result


def verify_inputs(questions, original, predictions):
    by_view_kind = {(question.view, question.kind): qid for qid, question in questions.items()}
    for (qid, variant), (row, input_view) in predictions.items():
        before = original[qid]
        require(row["option_ids"] == before["option_ids"], "Control changed answer token IDs")
        if input_view is not None:
            target = original[by_view_kind[input_view, questions[qid].kind]]
            require(row["visual_hash"] == target["visual_hash"], "Control image is not the frozen Full tensor")
        if variant == "swapped-image":
            require(all(row[k] == before[k] for k in ("input_hash", "pre_position_hash", "position_hash")),
                    "Image swap changed the Full text or position grid")
        if variant == "reordered-options":
            require(row["input_hash"] != before["input_hash"], "Reordered options did not change the model prompt")


def control_tables(questions, gold, original, predictions, threshold):
    original = {qid: Reading.from_row(row, threshold) for qid, row in original.items()}
    readings = {key: Reading.from_row(row, threshold) for key, (row, _) in predictions.items()}
    tables, categories = [], []
    for variant in VARIANTS:
        eligible = {qid for qid, name in gold if name == variant}
        for (kind, slice_name), ids in sorted(matched_slices(eligible, questions).items()):
            rules = ("generated", "period", "common", "zero") if kind == "binary" else ("generated", "period")
            for rule in rules:
                keys = dict(kind=kind, slice=slice_name, variant=variant, rule=rule)
                prev = {qid: getattr(original[qid], rule) for qid in ids}
                post = {qid: getattr(readings[qid, variant], rule) for qid in ids}
                before = {qid: prev[qid] == questions[qid].truth for qid in ids}
                after = {qid: post[qid] == gold[qid, variant].truth for qid in ids}

                def metrics(group):
                    moves = paired_transition(group, questions, before.__getitem__, after.__getitem__,
                                              swap=variant == "swapped-image")
                    return dict(**keys, **moves, expected=len(group),
                                original_invalid=sum(prev[qid] is None for qid in group),
                                control_invalid=sum(post[qid] is None for qid in group),
                                control_follows_original=sum(post[qid] == questions[qid].truth for qid in group),
                                control_follows_original_given_correct=rate(sum(
                                    before[qid] and post[qid] == questions[qid].truth for qid in group), moves["before"]),
                                control_follows_target_given_correct=rate(moves["both_right"], moves["before"]),
                                changed_output=sum(prev[qid] != post[qid] for qid in group),
                                same_valid_letter=sum(prev[qid] is not None and prev[qid] == post[qid] for qid in group),
                                same_valid_concept=sum(prev[qid] is not None and post[qid] is not None
                                                       and questions[qid].options[prev[qid]]
                                                       == gold[qid, variant].options[post[qid]] for qid in group))

                summary = metrics(ids)
                if kind == "binary":
                    summary["mean_score_delta"] = mean(readings[qid, variant].row["s"] - original[qid].row["s"] for qid in ids)
                tables.append(summary)
                for category, group in sorted(by_category(ids, questions).items()):
                    categories.append(dict(category=category, **metrics(group)))
    return tables, categories


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_panel_args(parser)
    parser.add_argument("--original-runs", type=Path, required=True)
    parser.add_argument("--control-runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require(__debug__ and not args.output.exists(), "Require Python assertions and a new score output")
    panel, spec, threshold, band = review_inputs(args.panel, args.panel_sha256, args.prelock_sha256,
                                                  args.calibration_sha256)
    by_view = requests(panel)
    questions, gold = scoring_roster(panel, by_view)
    predictions, control_evidence, original_evidence = {}, [], []
    for job in run_ids(args.control_runs):
        rows, proof = load_control_run(receipts.BASE / job, panel, spec, by_view, args.prelock_sha256,
                                       args.calibration_sha256, threshold, band)
        require(predictions.keys().isdisjoint(rows), "Control run shards overlap")
        predictions.update(rows)
        control_evidence.append(proof)
    require(predictions.keys() == gold.keys(), "Control runs do not cover every frozen, eligible control")
    original = original_full(run_ids(args.original_runs), panel, spec, args.calibration_sha256,
                             threshold, band, original_evidence)
    verify_inputs(questions, original, predictions)
    summaries, categories = control_tables(questions, gold, original, predictions, threshold)
    put(args.output, dict(schema=SCHEMA, cohort_sha256=panel.sha, prelock_sha256=args.prelock_sha256,
                          calibration_sha256=args.calibration_sha256, threshold=threshold, band=band,
                          original_runs_sha256=sha(args.original_runs), control_runs_sha256=sha(args.control_runs),
                          scorer_sha256=sha(Path(__file__)), control_gaps=panel.lock["control_gaps"],
                          original_evidence=original_evidence, control_evidence=control_evidence,
                          controls=summaries, controls_by_category=categories))


if __name__ == "__main__":
    main()
