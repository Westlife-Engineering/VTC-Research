"""Small-batch acceptance of what the main table relies on.

`--model qwen|ad` checks labels, image order, grid, comparison rows, first answers and identity replays on
one GPU and writes <run>/acceptance/<model>.json. `--model rules` is CPU-only: it applies the binary
reading rule registered in the RUNBOOK before the main table and writes <run>/acceptance/parse-rule.json.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json

import torch

from . import signals
from .cohort import SIDES, Sample
from .features import ALL_ARMS, Features
from .images import load, rgb
from .main_table import HW, RAW, grid, support_rows
from .questions import DEFECT_LABELS, NONE, OPTIONS, QUADRANTS
from .records import Store
from .runlog import progress, write_json
from .scoring import READINGS, binary_reading
from .vision import CELLS, blocks, merge, prefix, row_probe

KINDS = ("binary", "type", "location")
FULL = {"qwen": "qwen", "ad": "ad-paired"}
CMP = 100


def label_audit(sample: Sample) -> dict:
    """Questions against items, independent of the code that wrote them."""
    problems = []
    by_view = defaultdict(dict)
    for question in sample.questions:
        item = sample.items[question["view_id"]]
        by_view[question["view_id"]][question["kind"]] = question
        kind, role = question["kind"], item["role"]
        if question["role"] != role or question["pair_id"] != item["pair_id"] or question["product"] != item["product"]:
            problems.append(f"{question['question_id']}: item link")
        if kind == "binary":
            expected = "Yes" if role == "visible" else "No"
            if question["truth_letter"] != expected or question["truth_semantic"] != expected or question["menu"]:
                problems.append(f"{question['question_id']}: binary truth")
            continue
        semantic = question["menu"].get(question["truth_letter"])
        if (semantic != question["truth_semantic"] or semantic not in OPTIONS[kind]
                or question["options"] != {name: OPTIONS[kind][value] for name, value in question["menu"].items()}
                or sorted(question["menu"]) != list("ABCDE" if kind == "location" else "ABCDEFGHI")
                or len(set(question["menu"].values())) != len(question["menu"])):
            problems.append(f"{question['question_id']}: menu or truth letter")
        if role == "normal" and semantic != NONE:
            problems.append(f"{question['question_id']}: normal item with a defect truth")
        if role == "visible":
            if semantic == NONE:
                problems.append(f"{question['question_id']}: visible item without a defect truth")
            if kind == "type" and (semantic != item["defect_code"]
                                   or question["options"][question["truth_letter"]] != DEFECT_LABELS[item["defect_code"]]):
                problems.append(f"{question['question_id']}: type truth differs from the defect code")
            if kind == "location" and semantic != item["quadrant"]:
                problems.append(f"{question['question_id']}: location truth differs from the item quadrant")
    for item in sample.items.values():
        kinds = set(by_view[item["view_id"]])
        gaps = {gap["kind"] for gap in sample.gaps if gap["view_id"] == item["view_id"]}
        if kinds != set(KINDS) - gaps:
            problems.append(f"{item['view_id']}: questions and gaps do not add up to the three kinds")
        if item["role"] == "visible":
            counts = item["quadrant_counts"]
            total, largest = sum(counts.values()), max(counts.values())
            winners = [name for name in QUADRANTS if counts[name] == largest]
            rule = winners[0] if len(winners) == 1 and largest * 5 >= total * 3 else None
            if total != item["mask_pixels"] or rule != item["quadrant"] or ("location" in kinds) != (rule is not None):
                problems.append(f"{item['view_id']}: the 60% quadrant rule does not reproduce the truth")
    for pair in sample.pairs:
        for kind in ("type", "location"):
            menus = {json.dumps(question["menu"], sort_keys=True) for side in SIDES
                     for question in sample.questions_of(pair[side]["view_id"]) if question["kind"] == kind}
            if len(menus) > 1:
                problems.append(f"{pair['pair_id']}: {kind} menu differs between the two items")
            r1, r2 = (sample.support_rows[pair["support"][label]] for label in ("R1", "R2"))
            if (r1["view_id"] == r2["view_id"] or r1["camera"] != pair["camera"] or r2["camera"] != pair["camera"]
                    or {r1["group_id"], r2["group_id"]} & {sample.items[pair[side]["view_id"]]["group_id"] for side in SIDES}):
                problems.append(f"{pair['pair_id']}: supports share a group with an item, each other, or another camera")
    small = [pair for pair in sample.pairs if pair["small_batch"]]
    kinds = Counter(question["kind"] for pair in small for _, item in sample.sides(pair) for question in sample.questions_of(item["view_id"]))
    return dict(questions=len(sample.questions), items=len(sample.items), pairs=len(sample.pairs), n_problems=len(problems),
                problems=problems[:30], passed=not problems,
                small_batch=dict(pairs=len(small), products=[pair["product"] for pair in small], **kinds))


def small_records(sample: Sample) -> list[dict]:
    return [row for row in Store(sample.run / "answers" / "main.jsonl").all() if row.get("variant") == "base" and row["small_batch"]]


def answer_checks(records: list[dict], arm: str) -> dict:
    """Library generation, opening token and decode positions on the small batch's full arm."""
    rows = [row for row in records if row["arm"] == arm]
    if not rows:
        raise ValueError(f"no small-batch records for {arm}")
    same = [row["generate"]["ids"] == row["answer"]["ids"] for row in rows if row.get("generate")]
    opening = [row["answer"]["first_token"] == row["answer"]["library_token"] or row["answer"]["bf16_tie"] for row in rows]
    return dict(
        n=len(rows), stock_bitwise=sum(bool(row["checks"]["stock_bitwise"]) for row in rows),
        stock_max_abs_diff=max(row["checks"]["stock_max_abs_diff"] for row in rows),
        generate_compared=len(same), generate_identical=sum(same),
        generate_first_identical=sum(row["generate"]["ids"][0] == row["answer"]["first_token"] for row in rows if row.get("generate")),
        opening_matches_library=sum(opening), decode_positions_ok=sum(bool(row["answer"]["decode_ok"]) for row in rows),
        bf16_ties=sum(bool(row["answer"]["bf16_tie"]) for row in rows),
        answers=dict(Counter(row["answer"]["text"] for row in rows)),
        reused=sum("reused_from" in row for row in rows))


def parse_rule(records: list[dict]) -> dict:
    """The pre-registered binary reading rule (RUNBOOK convention 3), applied to the small batch's base records."""
    per_arm = {}
    for arm in ALL_ARMS:
        rows = [row for row in records if row["arm"] == arm and row["kind"] == "binary" and row.get("variant") == "base"
                and row.get("small_batch")]
        if not rows:
            continue
        read = {reading: [binary_reading(row["answer"], reading) for row in rows] for reading in READINGS}
        per_arm[arm] = dict(n=len(rows), invalid={reading: parsed.count(None) for reading, parsed in read.items()},
                            yes={reading: parsed.count("Yes") for reading, parsed in read.items()})
    complete = set(per_arm) == set(ALL_ARMS) and all(row["n"] == 8 for row in per_arm.values())
    worst = max((row["invalid"]["strict"] / row["n"] for row in per_arm.values()), default=1.0)
    decision = dict(rule="primary binary reading is the first token when any arm's strict invalid rate exceeds 20% on the small batch",
                    threshold=0.2, worst_strict_invalid_rate=round(worst, 4) if complete else None, complete_small_batch=complete,
                    primary=("first-token" if worst > 0.2 else "strict") if complete else None, arms=per_arm)
    return decision


def tower_checks(host, sample: Sample, model: str) -> dict:
    """Vision rows against the stock tower, grid and positions, row probe, and block-by-block replay on one small-batch pair."""
    pair = sample.small_pairs()[0]
    support = pair["support"]["R1"]
    _, item = sample.sides(pair)[1]
    ref_px, grid1 = load(sample.support_image(support), host.device)
    qry_px, _ = load(sample.data / item["image"], host.device)
    images = [rgb(sample.support_image(support)), rgb(sample.data / item["image"])]
    body = sample.questions_of(item["view_id"])[0]["body"]
    stock = (host.stock_inputs(*images, body) if model == "qwen" else host.stock_inputs(body, ref_px, qry_px))
    z_ref = support_rows(host, sample, support) if model == "qwen" else host.vision(ref_px, 1)[0][0]["z"]
    z_qry = (Features(sample.run).get("qwen", item["view_id"])["z"].to(host.device) if model == "qwen" else host.vision(qry_px, 1)[0][0]["z"])
    with torch.no_grad():
        vision = host.vi(stock["pixel_values"], grid_thw=stock["image_grid_thw"])
        merged = vision[0] if isinstance(vision, tuple) else vision
        ids, pos = stock["input_ids"], host.lm.positions(stock["input_ids"], stock["image_grid_thw"])
        slots = host.lm.layout(ids)
        # M-RoPE on the merged 24 x 24 grid: height = row + text offset, width = column + text offset, time constant.
        expected = torch.arange(CELLS, device=host.device)
        positions_ok = all(
            torch.equal(pos[1, 0, start:start + CELLS] - pos[1, 0, start], expected // 24)
            and torch.equal(pos[2, 0, start:start + CELLS] - pos[2, 0, start], expected % 24)
            and bool((pos[0, 0, start:start + CELLS] == pos[0, 0, start]).all()) for start, _ in slots)
        grid = torch.tensor([[1, 48, 48]], device=host.device)
        hidden, position, cu, cu_window, window = prefix(host.vi, qry_px, grid)
        replay = merge(host.vi, blocks(host.vi, hidden, 0, 32, cu, cu_window, position), window)
        swapped = (host.stock_inputs(*images[::-1], body) if model == "qwen" else host.stock_inputs(body, qry_px, ref_px))
        gap = float((host.stock_first_logits(stock) - host.stock_first_logits(swapped)).abs().max())
        out = dict(
            grid=stock["image_grid_thw"].tolist(), image_slots=len(slots), raw_rows_match_stock=bool(
                torch.equal(merged[:CELLS], z_ref) and torch.equal(merged[CELLS:2 * CELLS], z_qry)),
            image_positions_ok=positions_ok, row_probe=row_probe(host.vi, qry_px),
            tower_replay_bitwise=bool(torch.equal(replay, z_qry)), swapped_order_logit_gap=gap)
        if model == "ad":
            feats, compare = host.vision(torch.cat([ref_px, qry_px]), 2)
            paired = host.compare([feats[0]["pre"], feats[1]["pre"]])
            alone = host.self_compare(feats[0]["pre"])
            start, end = slots[1][0] + CELLS, slots[1][1]
            height, width, time = pos[1, 0, start:end], pos[2, 0, start:end], pos[0, 0, start:end]
            out["comparison_rows"] = dict(
                reference_self=bool(torch.equal(compare[0], alone["rows"][1])),
                query_paired=bool(torch.equal(compare[1], paired["rows"][1])),
                count=end - start, first_height_offset=int(height[0] - pos[1, 0, slots[1][0] + CELLS - 1] - 1),
                compare_positions_diagonal=bool(
                    end - start == CMP and torch.equal(height, width) and torch.equal(height - height[0], torch.arange(CMP, device=host.device))
                    and bool((time == time[0]).all())))
    return out



def pooled_replay(host, sample: Sample) -> dict:
    """`full-576` against `qwen`: the query rows and every text row must enter the model unchanged."""
    pair = sample.small_pairs()[0]
    support = pair["support"]["R1"]
    z_ref = support_rows(host, sample, support)
    pooled, anchors = signals.pool_reference(z_ref, HW)
    results = []
    for _, item in sample.sides(pair):
        z_qry = Features(sample.run).get("qwen", item["view_id"])["z"].to(host.device)
        for question in sample.questions_of(item["view_id"]):
            ids = host.lm.ids_for(host.lm.template(question["body"]), [RAW, RAW])
            pos = host.lm.positions(ids, grid(host.device))
            full = host.lm.assemble(ids, pos, [z_ref, z_qry], prompt=question["body"])
            part = host.lm.assemble(ids, pos, [pooled, z_qry], [anchors, None], prompt=question["body"])
            def text_indices(pack):
                keep = torch.ones(pack.embeds.size(1), device=host.device, dtype=torch.bool)
                keep[pack.query_rows] = False
                keep[pack.ref_rows] = False
                return keep.nonzero().flatten()
            old_text, new_text = text_indices(full), text_indices(part)
            results.append(bool(torch.equal(full.embeds[0, full.query_rows], part.embeds[0, part.query_rows])
                                and torch.equal(full.embeds[0, old_text], part.embeds[0, new_text])
                                and torch.equal(full.pos[:, :, old_text], part.pos[:, :, new_text])
                                and torch.equal(full.pos[:, :, full.query_rows], part.pos[:, :, part.query_rows])
                                and full.pred_row - full.query_rows[-1] == part.pred_row - part.query_rows[-1]))
    return dict(n=len(results), unchanged=sum(results), passed=all(results))


def nested_replays(sample: Sample, model: str) -> dict:
    path = sample.run / "answers" / f"nested-{model}.jsonl"
    if not path.exists():
        return dict(ready=False)
    rows = list(Store(path).all())
    d2 = [row for row in rows if row["arm"] == "d2-swap"]
    d4 = [row for row in rows if row["arm"] == "d4-replace"]
    d6 = [row for row in rows if row["arm"] == "d6-block" and row["setting"] == "pred:none:L15-21"]
    return dict(
        ready=True, d2_identity=dict(n=len(d2), exact=sum(bool(row["identity_exact"]) for row in d2)),
        d4=dict(n=len(d4), decomposition=sum(bool(row["checks"]["decomposition_exact"]) for row in d4),
                reaggregation=sum(bool(row["checks"]["reaggregation_exact"]) for row in d4),
                endpoints=sum(bool(row["endpoint"]["rows_exact"]) for row in d4 if row["n_cells"] == CELLS),
                endpoints_n=sum(row["n_cells"] == CELLS for row in d4)),
        d6_empty_block=dict(n=len(d6), zero_delta=sum(row["delta"] == 0 for row in d6), max_abs_delta=max((abs(row["delta"]) for row in d6), default=None)))


def run(model: str) -> dict:
    sample = Sample()
    if model == "rules":
        decision = parse_rule(small_records(sample))
        write_json(sample.run / "acceptance" / "parse-rule.json", decision)
        progress(f"acceptance:rules binary primary reading = {decision['primary']} (worst strict invalid rate "
                 f"{decision['worst_strict_invalid_rate']}, complete={decision['complete_small_batch']})")
        return decision
    from .adcopilot import ADHost
    from .qwen import QwenHost
    host = QwenHost() if model == "qwen" else ADHost()
    records = small_records(sample)
    report = dict(model=model, labels=label_audit(sample), answers=answer_checks(records, FULL[model]),
                  tower=tower_checks(host, sample, model), nested=nested_replays(sample, model))
    if model == "qwen":
        report["pooled"] = pooled_replay(host, sample)
    del host
    torch.cuda.empty_cache()
    hard = [report["labels"]["passed"], report["answers"]["n"] == 24, report["answers"]["stock_bitwise"] == 24,
            report["answers"]["opening_matches_library"] == 24, report["answers"]["decode_positions_ok"] == 24,
            report["tower"]["raw_rows_match_stock"], report["tower"]["image_positions_ok"], report["tower"]["tower_replay_bitwise"],
            report["tower"]["swapped_order_logit_gap"] > 0, *report["tower"]["row_probe"].values()]
    if model == "ad":
        cmp = report["tower"]["comparison_rows"]
        hard += [cmp["count"] == CMP, cmp["reference_self"], cmp["query_paired"], cmp["compare_positions_diagonal"]]
    if report["nested"]["ready"] and model == "ad":
        hard += [report["nested"]["d4"]["decomposition"] == report["nested"]["d4"]["n"] > 0,
                 report["nested"]["d4"]["endpoints"] == report["nested"]["d4"]["endpoints_n"]]
    report["passed"] = all(hard)
    write_json(sample.run / "acceptance" / f"{model}.json", report)
    progress(f"acceptance:{model} passed={report['passed']} generate {report['answers']['generate_identical']}/"
             f"{report['answers']['generate_compared']} identical")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("qwen", "ad", "rules"), required=True)
    args = parser.parse_args()
    report = run(args.model)
    print(json.dumps({key: value for key, value in report.items() if key != "arms"}, indent=1, sort_keys=True, default=str)[:3000])
    if "passed" in report and not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
