"""Optional D8 follow-ups for fixed query coordinates and fixed-layout evidence expression."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from . import scoring
from .cohort import Sample
from .config import digest, hkey, load_pilot
from .deep_reference import ARMS
from .features import Features, KEEP
from .main_table import HW, RAW, Runner, grid, support_rows
from .qwen import QwenHost
from .records import Store
from .runlog import Ledger, stage, write_json
from .signals import near_mask, pool_reference

BASELINE = "q16-global"
POOL_CONTROL_GRID = (6, 12)
ALPHA = 1.0
OUTPUT_FILES = {
    "reference": "reference_followup.jsonl",
    "b4": "evidence_expression.jsonl",
}
B4_ARMS = ("b4-residual", "b4-enhanced", "b4-shuffled", "b4-query-neighbor", "b4-normal-content")
REFERENCE_ARMS = ("ref-coordinates72", "ref-pool72")



def load_controls(source: Path, sample: Sample, arms):
    """Require successful base answers for the pinned questions and extract their exact query layout."""
    answers = Store(source / "answers" / "main.jsonl")
    selected = {}
    for row in answers.all():
        arm, qid = row["arm"], row["question_id"]
        if (row.get("status", "passed") != "passed" or row["variant"] != "base"
                or arm not in arms or qid not in sample.by_question):
            continue
        question = sample.by_question[qid]
        cells = row["selection"]["query_cells"]
        prompt_digest = hashlib.sha256(question["body"].encode()).hexdigest()
        absolute = row["input"]["query_index"]
        matches_offset = (isinstance(absolute, list) and len(absolute) == KEEP
                          and len({pos - cell for pos, cell in zip(absolute, cells)}) == 1)
        if (row["body_sha256"] != prompt_digest or row["selection"]["ref_mode"] != "pool16"
                or row["support"] != "R1" or row["input"]["rows_ref"] != 16
                or row["input"]["rows_query"] != KEEP or not matches_offset
                or len(cells) != KEEP or cells != sorted(set(cells))
                or cells[0] < 0 or cells[-1] >= RAW):
            raise ValueError(f"Invalid fixed-selection baseline: {row['key']}")
        selected[arm, qid] = row
    if len(selected) != len(arms) * len(sample.questions):
        raise ValueError("Missing successful fixed-selection baselines for the selected worker sample")
    return selected


def ref_variants(z_ref, z_query, index, control_pooling):
    """Read corresponding normal content or evenly pooled normal content at equal K."""
    pooled, anchors = control_pooling
    if anchors.numel() != index.numel():
        raise ValueError("The uniform reference and exact coordinate reference need the same budget")
    yield ("ref-coordinates72", z_ref.index_select(0, index), index, z_query,
           dict(ref_mode="same-coordinates72", reference_index=index.tolist(), source_cells=index.tolist()))
    yield ("ref-pool72", pooled, anchors, z_query,
           dict(ref_mode="pool72", reference_index=anchors.tolist(), pooling_grid=list(POOL_CONTROL_GRID),
                source_cells="all", source_cells_per_mean=RAW // anchors.numel()))


def match_rows(query, reference, valid):
    similarities = F.normalize(query.float(), dim=-1) @ F.normalize(reference.float(), dim=-1).T
    if not bool(torch.isfinite(similarities).all()) or not bool(valid.any(dim=1).all()):
        raise ValueError("Invalid embeddings or empty local matching neighborhood")
    return similarities.masked_fill(~valid, -torch.inf).argmax(dim=1)


def same_norm(candidate, original):
    """Match each query row's length in FP32 before the final BF16 cast."""
    old = original.float().norm(dim=-1, keepdim=True)
    new = candidate.norm(dim=-1, keepdim=True)
    if not bool(torch.isfinite(new).all()):
        raise ValueError("Nonfinite evidence expression")
    fallback = new <= torch.maximum(old * 1e-6, torch.full_like(old, 1e-8))
    scaled = (candidate * old / new.clamp_min(1e-8)).to(original.dtype)
    output = torch.where(fallback, original, scaled)
    abs_error = (output.float().norm(dim=-1) - old.flatten()).abs()
    return output, fallback.flatten(), abs_error


def shuffled_matches(matches, view_id, query, seed):
    """Permute the matched R1 rows without moving their query positions."""
    order = sorted(range(len(query)), key=lambda j: hkey(seed, "e002-control", [view_id, "b4-shuffle", str(query[j])]))
    permutation = torch.empty_like(matches)
    i = torch.tensor(order, device=matches.device)
    permutation[i] = i.roll(1)
    return matches.index_select(0, permutation)


def expression_variants(z_ref, z_all_query, index, pooling, match_neighborhood, view_id, seed):
    pooled, anchors = pooling
    z_query = z_all_query.index_select(0, index)
    fp = z_query.float()
    local = match_neighborhood.index_select(0, index)
    matched = match_rows(z_query, z_ref, local)
    shuffled = shuffled_matches(matched, view_id, index.tolist(), seed)
    self_neighbors = match_rows(z_query, z_all_query, local & (index[:, None] != torch.arange(RAW, device=index.device)))
    ref_selected = z_ref.index_select(0, matched).float()
    targets = (
        ("b4-residual", fp - ref_selected, matched, "R1", None),
        ("b4-enhanced", fp + ALPHA * (fp - ref_selected), matched, "R1", ALPHA),
        ("b4-shuffled", fp + ALPHA * (fp - z_ref.index_select(0, shuffled).float()), shuffled, "R1", ALPHA),
        ("b4-query-neighbor", fp + ALPHA * (fp - z_all_query.index_select(0, self_neighbors).float()),
         self_neighbors, "query", ALPHA),
        ("b4-normal-content", z_ref.index_select(0, index).float(), index, "R1", None),
    )
    for label, target, source_cells, source, alpha in targets:
        transformed, fallback, errors = same_norm(target, z_query)
        selection = dict(ref_mode="pool16", reference_index=anchors.tolist(), expression=label, alpha=alpha,
                         neighbor_reach=1, source_slot=source, source_cells=source_cells.tolist(),
                         match_cells=matched.tolist(), fallback_cells=index[fallback].tolist(),
                         max_abs_norm_error=float(errors.max()),
                         changed_rows=int((transformed != z_query).any(dim=-1).sum()))
        yield label, pooled, anchors, transformed, selection


def run_followup(task, sample, source, arms):
    controls = load_controls(source, sample, arms)
    cfg = load_pilot()
    features = Features(source)
    store = Store(sample.run / "answers" / OUTPUT_FILES[task])
    host = QwenHost()
    match_neighborhood = near_mask(HW).to(host.device) if task == "b4" else None
    ledger = Ledger(f"deep:d8-{task}-followup", run=sample.run)
    runner = Runner(host, sample, "qwen", "base", ledger)
    runner.store = store
    with stage(ledger, pairs=len(sample.pairs), answers=0):
        for pair in sample.pairs:
            support = pair["support"]["R1"]
            z_ref = support_rows(host, sample, support)
            runner.forwards += 1
            pooling = pool_reference(z_ref, HW)
            control_pooling = pool_reference(z_ref, HW, *POOL_CONTROL_GRID) if task == "reference" else None
            for _, item in sample.sides(pair):
                z_query = features.get("qwen", item["view_id"])["z"].to(host.device)
                for question in sample.questions_of(item["view_id"]):
                    ids = host.lm.ids_for(host.lm.template(question["body"]), [RAW, RAW])
                    positions = host.lm.positions(ids, grid(host.device))
                    for arm in arms:
                        control = controls[arm, question["question_id"]]
                        cells = control["selection"]["query_cells"]
                        if control["selection"]["ref_anchors"] != pooling[1].tolist():
                            raise ValueError(f"Frozen reference anchors differ: {control['key']}")
                        query_start = host.lm.layout(ids)[1][0]
                        if [query_start + cell for cell in cells] != control["input"]["query_index"]:
                            raise ValueError(f"Frozen absolute query positions differ: {control['key']}")
                        index = torch.tensor(cells, device=host.device)
                        if task == "reference":
                            variants = ref_variants(z_ref, z_query.index_select(0, index), index, control_pooling)
                        else:
                            variants = expression_variants(z_ref, z_query, index, pooling, match_neighborhood,
                                                           item["view_id"], cfg["seed"])
                        for label, ref_rows, ref_index, query_rows, extra in variants:
                            selection = dict(extra, support="R1", support_view_id=support, query_mode="cells",
                                             query_cells=cells, source_arm=arm, source_record_key=control["key"],
                                             source_run=str(source), reference_rows=len(ref_rows), query_rows=len(query_rows))
                            name = f"{label}::{arm}" if task == "reference" else label
                            # A shared position layout does not make different row contents interchangeable.
                            runner.answer(name, question, ids, positions, [ref_rows, query_rows],
                                          [ref_index, index], selection)
        ledger.notes(forwards=runner.forwards, source=str(source), source_arms=list(arms),
                     manifest_sha256=sample.manifest_sha256)


def check_comparable(question, row, baseline, expected_ref_rows):
    if (row["body_sha256"] != baseline["body_sha256"] or row["support"] != baseline["support"]
            or row["input"]["query_index"] != baseline["input"]["query_index"]
            or row["input"]["rows_query"] != KEEP or row["input"]["rows_ref"] != expected_ref_rows
            or row["scores"].keys() != baseline["scores"].keys() or question["truth_letter"] not in row["scores"]):
        raise ValueError(f"Fixed-layout controls disagree for {row['key']}")


def truth_margin(row, question):
    truth = question["truth_letter"]
    scores = row["scores"]
    return scores[truth] - max(score for label, score in scores.items() if label != truth)


def summarize(task, sample, source, arms, output):
    """Read successful results on CPU and verify budgets, coordinates, and paired denominators."""
    controls = load_controls(source, sample, arms)
    followup = Store(sample.run / "answers" / OUTPUT_FILES[task])
    records = {(row["arm"], row["question_id"]): row for row in followup.all()
               if row.get("status", "passed") == "passed" and row["question_id"] in sample.by_question}
    if task == "b4":
        expected_arms = set(B4_ARMS)
    else:
        expected_arms = {f"{name}::{arm}" for name in REFERENCE_ARMS for arm in arms}
    actual_arms = {name for name, _ in records}
    if actual_arms != expected_arms or len(records) != len(expected_arms) * len(sample.questions):
        raise ValueError("Selected follow-up arms must have exactly one result for each frozen question")

    full_path = sample.run / "answers" / "reference.jsonl"
    full = {}
    if task == "reference" and full_path.exists():
        full = {(row["arm"], row["question_id"]): row for row in Store(full_path).all()
                if row.get("status", "passed") == "passed" and row["variant"] == "base"
                and row["arm"] in arms and row["question_id"] in sample.by_question}
        if full and len(full) != len(controls):
            raise ValueError("Existing full-reference comparison is incomplete")
    reading = "first-token"
    rows = defaultdict(list)
    for (name, qid), record in records.items():
        arm = record["selection"]["source_arm"]
        question = sample.by_question[qid]
        baseline = controls[arm, qid]
        check_comparable(question, record, baseline, 16 if task == "b4" else 72)
        if record["selection"]["source_record_key"] != baseline["key"]:
            raise ValueError(f"Wrong paired baseline for {record['key']}")
        references = [("pool16::" + arm, baseline)]
        if name == f"ref-coordinates72::{arm}":
            if record["selection"]["reference_index"] != baseline["selection"]["query_cells"]:
                raise ValueError(f"Wrong same-coordinate normal reference for {record['key']}")
            references.append((f"ref-pool72::{arm}", records[f"ref-pool72::{arm}", qid]))
        if full:
            full_record = full[arm, qid]
            check_comparable(question, full_record, baseline, RAW)
            references.append((f"ref-full576::{arm}", full_record))
        if name in ("b4-shuffled", "b4-query-neighbor"):
            references.append(("b4-enhanced", records["b4-enhanced", qid]))
        result = scoring.outcome(question, record["answer"], reading)
        for ref_name, ref in references:
            old = scoring.outcome(question, ref["answer"], reading)
            key = (name, ref_name, question["kind"], question["role"])
            label = ("both-correct" if old["correct"] and result["correct"] else
                     "rescued" if result["correct"] else "lost" if old["correct"] else "both-wrong")
            rows[key].append((label, result["parsed"] != old["parsed"], not result["valid"],
                              truth_margin(record, question) - truth_margin(ref, question)))

    comparisons = []
    for (name, ref, kind, role), values in sorted(rows.items()):
        counts = Counter(value[0] for value in values)
        comparisons.append(dict(arm=name, reference=ref, question_kind=kind, role=role, n=len(values),
                                reference_rows=RAW if ref.startswith("ref-full576::") else
                                16 if ref.startswith("pool16::") or task == "b4" else 72,
                                rows_ref=16 if task == "b4" else 72, rows_query=KEEP,
                                changed_answer=sum(value[1] for value in values), invalid=sum(value[2] for value in values),
                                median_truth_margin_change=median(value[3] for value in values),
                                transitions={key: counts[key] for key in scoring.FLIPS}))
    output.parent.mkdir(parents=True, exist_ok=True)
    inputs = [followup.path, source / "answers/main.jsonl"]
    if full:
        inputs.append(full_path)
    write_json(output, dict(task=task, reading=reading, manifest_sha256=sample.manifest_sha256,
                            sources={str(path): digest(path) for path in inputs},
                            cohort=sample.manifest.get("worker_cohort"), arms=sorted(expected_arms),
                            comparisons=comparisons))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(OUTPUT_FILES), required=True)
    parser.add_argument("--source-run", type=Path, help="main answer and raw query feature source")
    parser.add_argument("--arms", nargs="+", choices=ARMS, help="fixed selection arms for the reference follow-up")
    parser.add_argument("--summarize", action="store_true", help="validate and score completed outputs using CPU")
    parser.add_argument("--output", type=Path, help="summary JSON path")
    args = parser.parse_args()
    if args.task == "b4" and args.arms:
        parser.error("B4 only uses the frozen Global query coordinates")
    if args.arms is not None and len(set(args.arms)) != len(args.arms):
        parser.error("Specify each reference comparison arm once")
    sample = Sample()
    arms = (BASELINE,) if args.task == "b4" else args.arms or ARMS
    source = args.source_run.resolve() if args.source_run else sample.run
    if args.summarize:
        output = args.output or sample.run / "summary" / OUTPUT_FILES[args.task].replace(".jsonl", ".json")
        summarize(args.task, sample, source, arms, output)
    else:
        if args.output:
            parser.error("--output is used with --summarize")
        run_followup(args.task, sample, source, arms)


if __name__ == "__main__":
    main()
