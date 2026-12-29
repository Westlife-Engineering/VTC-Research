"""CPU-only coverage, paired effects, and evidence locators for deep LLM batches."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import csv
import json
import math
from pathlib import Path
from statistics import median

from .cohort import Sample
from .config import digest, run_dir
from .deep_llm import (
    ATTENTION_ARM, BANDS, BASE_ARM, D4_SETTINGS, D5_SETTINGS, D6_SETTINGS, MASK_BANDS, READERS, RAW,
    answer_matches, band_maps, query_map, selected_pairs, shared_map,
)
from .features import Attention, attention_order, select_scores
from .records import Store
from .runlog import write_json
from .scoring import READINGS, outcome
from .signals import random_control

REQUIRED = {"d4": (("ad", D4_SETTINGS),), "d5": (("qwen", D5_SETTINGS),),
            "d6": (("qwen", D6_SETTINGS), ("ad", D6_SETTINGS))}


def stats(values):
    return dict(n=len(values), mean=sum(values) / len(values), median=median(values),
                min=min(values), max=max(values)) if values else dict(n=0)


def expect(condition, message):
    if not condition:
        raise ValueError(message)


def csv_write(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def verify_d4(row, settings, arm_answers, qid):
    setting = row["setting"]
    direction, subset = setting.split(":")
    n = int(subset.lstrip("abcdefghijklmnopqrstuvwxyz"))
    cells = row["selection"]["cells"]
    expect(len(cells) == len(set(cells)) == n == row["n_cells"] and all(0 <= c < RAW for c in cells), setting)
    start, end = (("ad-paired", "ad-self") if direction == "p2s" else ("ad-self", "ad-paired"))
    expect((row["start_arm"], row["end_arm"]) == (start, end), setting)
    base = arm_answers[start, qid]
    expect(row["delta"] == row["margin"] - base["margin"], f"{setting} differs from the baseline margin")
    if n in (0, RAW):
        baseline = base if n == 0 else arm_answers[end, qid]
        expect(row["reaggregation_matches_endpoint"] and answer_matches(row, baseline), f"{setting} endpoint failed")
    ranked = settings.get((f"{direction}:top576", qid))
    if ranked is not None:
        top = ranked["selection"]["cells"][:n]
        if subset.startswith("top"):
            expect(cells == top, f"{setting} is inconsistent with the full ranking")
        elif subset.startswith("random"):
            expected = random_control(row["view_id"], f"d4-{direction}", RAW, top, n)
            expect(cells == expected, f"{setting} does not match the frozen random control")
        else:
            scores = dict(zip(ranked["selection"]["cells"], ranked["changed_score_cells"]))
            low = sorted(scores, key=lambda cell: (scores[cell], cell))[:n]
            expect(cells == low, f"{setting} is inconsistent with the low-change ranking")
    return base


def verify_d5(row, question, sample, arm_answers, attention, cache):
    qid = question["question_id"]
    source, reading = row["setting"].split(":")
    view = question["view_id"]
    questions = sample.questions_of(view)
    if (source, view) not in cache:
        recs = {q["question_id"]: attention.get(source, q["question_id"]) for q in questions}
        maps = {key: query_map(record) for key, record in recs.items()}
        cache[source, view] = recs, maps, select_scores(shared_map(list(maps.values())))["cells"]
    records, maps, shared = cache[source, view]
    if reading == "maps":
        expect(row["readout"] == band_maps(records[qid]), "attention maps fail recomputation")
        expect(row["common_question_ids"] == list(maps) and row["shared_cells"] == shared,
               "shared attention map differs from its source questions")
        return None
    baseline = arm_answers[ATTENTION_ARM[source], qid]
    own = select_scores(maps[qid])["cells"]
    expect(own == baseline["selection"]["query_cells"], "main attention does not match the per-question map")
    expected = own if reading == "per-question" else shared
    baseline_indices = baseline["input"]["query_index"]
    expect(len(baseline_indices) == len(own), "baseline query index count")
    offsets = {idx - cell for idx, cell in zip(baseline_indices, own)}
    expect(len(offsets) == 1 and next(iter(offsets)) > 0, "baseline original prompt positions")
    offset = next(iter(offsets))
    expect(row["input"]["rows_ref"] == 16 and row["input"]["rows_query"] == 72
           and row["selection"]["query_cells"] == expected
           and row["input"]["query_index"] == [cell + offset for cell in expected], "shared readout row budget")
    if reading == "per-question" or shared == own:
        expect(answer_matches(row, baseline), "same Qwen inputs produced different answers")
    return baseline


def verify_d6(row, arm_answers, qid, attention, cache):
    model = row["model"]
    target, name, layer_range = row["setting"].split(":")
    lo, hi = map(int, layer_range[1:].split("-"))
    if (model, qid) not in cache:
        record = attention.get(model, qid)
        cache[model, qid] = record, attention_order(record)
    record, order = cache[model, qid]
    sets = dict(none=[], top4=order[:4], top72=order[:72], all576=list(range(RAW)),
                random4=random_control(row["view_id"], "d6", RAW, order[:4], 4))
    cells = sets[name]
    layers = set(map(str, range(lo, hi + 1)))
    selection = row["selection"]
    expect((lo, hi) in MASK_BANDS and [lo, hi] == selection["layers"] and cells == selection["cells"],
           "mask dose, coordinates or treated segment changed")
    expect(row["source_rows"] == record["query_rows"][:RAW][cells].tolist(), "masked a non-raw row")
    expect(set(row["in_forward"]) == (layers if cells else set()) and set(row["blocked_mass"]) == layers,
           "wrong layers were blocked")
    targets = row["target_rows"]
    expect(len(targets) == len(set(targets)) > 0 and row["n_edges"] == len(targets) * len(cells) * len(layers),
           "mask edge count")
    expect((record["pred_row"] in targets) == (target != "stem"), "mask target includes wrong prediction row")
    base = arm_answers[BASE_ARM[model], qid]
    expect(row["delta"] == row["margin"] - base["margin"], "wrong d6 baseline")
    if not cells:
        expect(answer_matches(row, base) and all(mass == 0 for mass in row["blocked_mass"].values()), "empty mask failed")
    return base


def verify_run(run, batches, tasks, models):
    sample = Sample(run)
    arm_answers = {(row["arm"], row["question_id"]): row for row in Store(run / "answers" / "main.jsonl").all()
                   if row.get("status") == "passed" and row["variant"] == "base"}
    attention, cache = Attention(run), {}
    coverage, evidence, effects, slot_mass, question_overlap = [], [], [], [], []
    for batch in batches:
        ids = {p["pair_id"] for p in selected_pairs(sample, batch, 0, 1)}
        for task in tasks:
            questions = [q for q in sample.questions if q["pair_id"] in ids and (task == "d5" or q["kind"] == "binary")]
            qids = {q["question_id"] for q in questions}
            for model, settings in REQUIRED[task]:
                if model not in models:
                    continue
                files = sorted((run / "answers" / "deep-llm").glob(f"{task}-b{batch}-{model}-s*-of-*.jsonl"))
                rows = {}
                for path in files:
                    for row in Store(path).all():
                        if row["status"] != "passed":
                            continue
                        key = tuple(row["key"])
                        expect(key not in rows, f"duplicate {key} in {path}")
                        rows[key] = row
                    evidence.append(dict(path=str(path), sha256=digest(path), bytes=path.stat().st_size))
                expected = {(setting, qid) for setting in settings for qid in qids}
                expect(not set(rows) - expected, f"{run} contains unexpected {task} keys")
                missing = sorted(expected - set(rows))
                coverage.append(dict(run=str(run), batch=batch, task=task, model=model, pair_ids=sorted(ids),
                                     questions=len(qids), expected=len(expected), passed=len(rows), missing=missing,
                                     manifest_sha256=sample.manifest_sha256))
                maps_by_view = defaultdict(list)
                for (setting, qid), row in rows.items():
                    q = sample.by_question[qid]
                    try:
                        expect(row["key"] == [row["setting"], row["question_id"]], "key does not match record metadata")
                        expect(row["model"] == model and row["test"] == task and row["deep_batch"] == batch
                               and row["manifest_sha256"] == sample.manifest_sha256, "run metadata")
                        if task == "d4":
                            base = verify_d4(row, rows, arm_answers, qid)
                        elif task == "d5":
                            base = verify_d5(row, q, sample, arm_answers, attention, cache)
                        else:
                            base = verify_d6(row, arm_answers, qid, attention, cache)
                    except (ValueError, KeyError, FileNotFoundError) as ex:
                        raise ValueError(f"{run} {task}/b{batch}/{model} {setting} {qid}: {ex}") from ex
                    if base is None:
                        source = setting.split(":")[0]
                        maps_by_view[source, q["view_id"]].append((q, row["readout"]))
                        slot_mass.extend(dict(batch=batch, source=source, question_id=qid, role=q["role"], kind=q["kind"],
                                              product=q["product"], reader=per["reader"], lo=per["layers"][0],
                                              hi=per["layers"][1], status=per["status"], **per.get("mass", {}))
                                         for per in row["readout"])
                        continue
                    other = {key: row[key] for key in ("product", "role", "kind", "area_bin", "defect_code")}
                    if task == "d4":
                        other |= dict(changed_rows=row["changed_rows"], endpoint_width=row["endpoint_width"]["rows_cos_mean"],
                                      endpoint_delta=row["end_margin"] - row["baseline_margin"])
                    elif task == "d5" and setting.endswith(":shared"):
                        other |= dict(overlap72=row["overlap72"])
                    elif task == "d6":
                        other |= dict(blocked_mass=sum(row["blocked_mass"].values()),
                                      max_in_forward_mass=max((v[0] for v in row["in_forward"].values()), default=0.0))
                    delta = row["margin"] - base["margin"]
                    expect(math.isfinite(delta), "nonfinite candidate margin change")
                    for reading in READINGS if q["kind"] == "binary" else ("strict",):
                        before, after = (outcome(q, r["answer"], reading) for r in (base, row))
                        effects.append(dict(task=task, model=model, batch=batch, setting=setting, question_id=qid,
                                            reading=reading, baseline=before["parsed"], answer=after["parsed"],
                                            delta=delta, first_token_changed=base["answer"]["first_token"] != row["answer"]["first_token"],
                                            invalid=not after["valid"], correct=after["correct"],
                                            rescue=after["correct"] and not before["correct"], loss=before["correct"] and not after["correct"],
                                            false_alarm=after["false_alarm"], miss=after["miss"], **other))
                for (source, view), maps in maps_by_view.items():
                    for (q1, one), (q2, two) in combinations(sorted(maps, key=lambda entry: entry[0]["kind"]), 2):
                        for a, b in zip(one, two):
                            expect(a["layers"] == b["layers"] and a["reader"] == b["reader"], "mismatched attention maps")
                            if a["status"] == b["status"] == "present":
                                question_overlap.append(dict(
                                    batch=batch, source=source, view_id=view, role=q1["role"], product=q1["product"],
                                    area_bin=q1["area_bin"], left_kind=q1["kind"], right_kind=q2["kind"],
                                    reader=a["reader"], lo=a["layers"][0], hi=a["layers"][1],
                                    overlap72=len(set(a["cells"]) & set(b["cells"]))))
    return coverage, evidence, effects, slot_mass, question_overlap


def aggregate(effects, selected_reading):
    groups = defaultdict(list)
    for row in effects:
        key = tuple(row[name] for name in ("task", "model", "batch", "setting", "role", "kind"))
        groups[key + (row["reading"],)].append(row)
    summary, cases = [], []
    for key, values in sorted(groups.items()):
        brief = dict(zip(("task", "model", "batch", "setting", "role", "kind", "reading"), key))
        counts = {name: sum(row[name] for row in values)
                  for name in ("correct", "invalid", "rescue", "loss", "false_alarm", "miss", "first_token_changed")}
        margin = stats([row["delta"] for row in values])
        summary.append(brief | counts | dict(n=len(values), mean_delta=margin["mean"], median_delta=margin["median"],
                                             median_abs_delta=median(abs(row["delta"]) for row in values)))
        if key[-1] != (selected_reading if key[-2] == "binary" else "strict"):
            continue
        for side in ("rescue", "loss"):
            witnesses = [row for row in values if row[side]]
            if witnesses:
                best = min(witnesses, key=lambda row: (-abs(row["delta"]), row["question_id"]))
                cases.append(brief | dict(witness=side, question_id=best["question_id"], delta=best["delta"],
                                          baseline=best["baseline"], answer=best["answer"]))
            else:
                cases.append(brief | dict(witness=f"no-{side}"))
    return summary, cases


def d4_controls(effects, reading):
    by_question = defaultdict(dict)
    for row in effects:
        if row["task"] == "d4" and row["reading"] == reading:
            key = tuple(row[name] for name in ("batch", "role", "question_id"))
            by_question[key][row["setting"]] = row
    groups = defaultdict(list)
    for (batch, role, _), rows in by_question.items():
        for direction in ("p2s", "s2p"):
            for k in (4, 16, 72, 288):
                for control in ("random", "low"):
                    a, b = f"{direction}:top{k}", f"{direction}:{control}{k}"
                    if a in rows and b in rows:
                        top, placebo = rows[a], rows[b]
                        width = top["endpoint_delta"]
                        toward = 1 if width > 0 else -1 if width < 0 else 0
                        groups[batch, role, direction, k, control].append(
                            (abs(top["delta"]) - abs(placebo["delta"]), toward * (top["delta"] - placebo["delta"])))
    return [dict(batch=b, role=r, direction=d, dose=k, control=c,
                 absolute_response_difference=stats([v[0] for v in values]),
                 toward_endpoint_difference=stats([v[1] for v in values]))
            for (b, r, d, k, c), values in sorted(groups.items())]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cohort-run", type=Path, help="full frozen manifest to verify coverage across worker runs")
    parser.add_argument("--batch", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    parser.add_argument("--task", nargs="+", choices=tuple(REQUIRED), default=tuple(REQUIRED))
    parser.add_argument("--model", nargs="+", choices=tuple(BASE_ARM), default=tuple(BASE_ARM))
    parser.add_argument("--parse-rule", required=True, type=Path)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    rule = json.loads(args.parse_rule.read_text())
    reading = rule["primary"]
    expect(reading in READINGS, "unknown registered binary reading")
    runs = list(dict.fromkeys(path.resolve() for path in (args.runs or [run_dir()])))
    dest = args.output or runs[0] / "summary" / "deep-llm"
    dest.mkdir(parents=True, exist_ok=True)
    coverage, evidence, effects, slots, overlap = [], [], [], [], []
    for run in runs:
        for all_rows, per_run in zip((coverage, evidence, effects, slots, overlap),
                                     verify_run(run, args.batch, args.task, args.model)):
            all_rows.extend(per_run)
    counts = Counter((row["batch"], row["task"], row["model"], pid) for row in coverage for pid in row["pair_ids"])
    expect(all(n == 1 for n in counts.values()), "overlapping deep pair IDs across execution shards")
    absent = []
    if args.cohort_run:
        master = Sample(args.cohort_run.resolve())
        for batch in args.batch:
            expected = {p["pair_id"] for p in selected_pairs(master, batch, 0, 1)}
            for task in args.task:
                for model, _ in REQUIRED[task]:
                    if model not in args.model:
                        continue
                    seen = {pid for b, test, m, pid in counts if (b, test, m) == (batch, task, model)}
                    expect(not seen - expected, "worker includes a pair outside the master deep cohort")
                    absent.extend(dict(batch=batch, task=task, model=model, pair_id=pid) for pid in sorted(expected - seen))
    summary, cases = aggregate(effects, reading)
    csv_write(dest / "conditions.csv", summary)
    csv_write(dest / "cases.csv", cases)
    csv_write(dest / "slot-mass-per-question.csv", slots)
    csv_write(dest / "same-image-question-overlap.csv", overlap)
    groups = defaultdict(list)
    fields = ("batch", "source", "role", "left_kind", "right_kind", "reader", "lo", "hi")
    for row in overlap:
        groups[tuple(row[key] for key in fields)].append(row["overlap72"])
    csv_write(dest / "same-image-question-overlap-summary.csv",
              [dict(zip(fields, key)) | stats(values) for key, values in sorted(groups.items())])
    write_json(dest / "d4-matched-controls.json", d4_controls(effects, reading))
    complete = sum(len(row["missing"]) for row in coverage)
    write_json(dest / "verification.json", dict(
        status="incomplete" if complete or absent else "passed", missing=complete, missing_pairs=absent,
        coverage=coverage, evidence=evidence, parse_rule=dict(path=str(args.parse_rule), sha256=digest(args.parse_rule),
                                                             primary=reading)))
    print(f"Deep LLM verification: {sum(row['passed'] for row in coverage)} passed, {complete} missing; {dest}")
    if (complete or absent) and not args.allow_incomplete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
