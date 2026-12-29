"""Combine validated E002 worker artefacts and score discovery batches without CUDA."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median

from .acceptance import label_audit
from .cohort import Sample
from .config import digest, load_pilot, run_dir
from .deep_dispatch import PILOT_RUN, write_lines
from .features import ALL_ARMS
from .questions import reordered
from .runlog import write_json
from .scoring import outcome
from .summarize import write_csv

WIDTHS = {"qwen": (576, 576), "full-576": (16, 576), "ad-self": (676, 676), "ad-paired": (676, 676)}
REF_ARMS = ("q16-global", "div", "ad16", "ad-attn")


def read_rows(path):
    if path.exists():
        with path.open() as stream:
            yield from (json.loads(line) for line in stream if line.strip())


def hardlink(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        os.link(src, dst)
    elif not os.path.samefile(src, dst) and digest(src) != digest(dst):
        raise ValueError(f"Conflicting merged artefacts: {src} and {dst}")


def collect(sources, rel, target, required=False):
    seen, rows = set(), []
    for source in sources:
        for row in read_rows(source / rel):
            key = tuple(row["key"])
            if key in seen:
                raise ValueError(f"Duplicate {rel} key {key} in {source}")
            seen.add(key)
            rows.append(row)
    if rows or required:
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(".merge")
        write_lines(temp, rows)
        temp.replace(target)
    return seen, rows


def path_worker_map(sample, workers):
    cohorts = sample.manifest["cohorts"]
    pilot = sample.run.parent / PILOT_RUN
    original = Sample(pilot)
    for q in original.questions:
        if q != sample.by_question[q["question_id"]]:
            raise ValueError(f"Frozen pilot question changed: {q['question_id']}")
    for view, item in original.items.items():
        if item != sample.items[view]:
            raise ValueError(f"Frozen pilot item changed: {view}")
    sources = {pilot: set(original.by_question)}
    if {p["pair_id"] for p in original.pairs} != set(cohorts["pilot"]):
        raise ValueError("Pilot IDs differ from the parent run")
    assigned = set(sources[pilot])
    for worker in workers:
        ids = {r["question_id"] for r in read_rows(worker / "data" / "questions.jsonl")}
        if not ids <= set(sample.by_question):
            raise ValueError(f"Unexpected question in {worker}")
        if worker.name.startswith("pilot-"):
            if not ids <= sources[pilot]:
                raise ValueError(f"Unexpected pilot question in {worker}")
            continue
        if ids & assigned:
            raise ValueError(f"Question overlap in {worker}")
        assigned.update(ids)
        sources[worker] = ids
    if assigned != set(sample.by_question):
        raise ValueError("Shards do not cover the complete frozen question list")
    return sources


def verify_main(sample, keys, rows):
    nested = load_pilot()["nested"]
    expected = {(a, "base", q) for q in sample.by_question for a in ALL_ARMS}
    for q, item in sample.by_question.items():
        if item["small_batch"]:
            binary = item["kind"] == "binary"
            for a in nested["alternate_support_binary" if binary else "reorder_choice"]:
                expected.add((a, "r2" if binary else "shift", q))
    if keys != expected:
        raise ValueError(f"Main answers incomplete: {len(expected - keys)} missing, {len(keys - expected)} extras")
    counts, stock, reuse, ties, generation = Counter(), Counter(), Counter(), Counter(), Counter()
    for r in rows:
        a, v, q = r["key"]
        question = sample.by_question[q]
        asked = reordered(question) if v == "shift" else question
        input_ = r["input"]
        assert (r["arm"], r["variant"], r["question_id"]) == (a, v, q)
        assert r["status"] == "passed"
        assert all(r[k] == question[k] for k in ("view_id", "product", "kind", "role", "pair_id", "truth_semantic", "small_batch"))
        assert r["asked_id"] == asked["question_id"] and r["truth_letter"] == asked["truth_letter"]
        assert r["body_sha256"] == hashlib.sha256(asked["body"].encode()).hexdigest()
        assert r["support"] == ("R2" if v == "r2" else "R1")
        assert r["answer"]["decode_ok"] and r["answer"]["ids"][0] == r["answer"]["first_token"]
        assert all(math.isfinite(x) for x in r["scores"].values())
        assert set(r["scores"]) == ({"Yes", "No"} if question["kind"] == "binary" else set(asked["options"]))
        assert (input_["rows_ref"], input_["rows_query"]) == WIDTHS.get(a, (16, 72))
        if a not in WIDTHS:
            cells = r["selection"]["query_cells"]
            assert (len(set(cells)) == 72 and cells == sorted(cells) and 0 <= cells[0] <= cells[-1] < 576
                    and len(input_["query_index"]) == 72
                    and len({i - c for i, c in zip(input_["query_index"], cells)}) == 1)
        if a in ("qwen", "ad-paired"):
            assert r["checks"]["stock_bitwise"], r["key"]
            stock[a] += 1
            if gen := r.get("generate"):
                generation[a] += 1
                generation[f"{a}-identical"] += gen["ids"] == r["answer"]["ids"]
                generation[f"{a}-first-identical"] += gen["ids"][:1] == r["answer"]["ids"][:1]
                generation[f"{a}-first-diff-with-tie"] += (
                    gen["ids"][:1] != r["answer"]["ids"][:1] and bool(r["answer"]["bf16_tie"]))
        if a == "ad-self":
            assert r["checks"]["changed_rows_are_compare"] and r["checks"]["changed_query_rows"] == 100
        counts[v] += 1
        ties[v] += r["answer"]["bf16_tie"]
        reuse[v] += "reused_from" in r
    labels = label_audit(sample)
    if not labels["passed"]:
        raise ValueError(labels["problems"])
    return dict(counts=counts, stock_bitwise=stock, reused=reuse, ties=ties, library_generation=generation, labels=labels)


def features(sample, sources, support):
    folder_name = "features" if support == "R1" else "features-r2"
    expected = {item["view_id"] for item in sample.items.values() if support == "R1" or item["small_batch"]}
    for model in ("ad", "qwen"):
        combined = {}
        for source in sources:
            folder = source / folder_name / model
            if not (folder / "index.json").exists():
                continue
            for key, row in json.loads((folder / "index.json").read_text()).items():
                if key in combined:
                    raise ValueError(f"Duplicate feature {folder}/{key}")
                combined[key] = row
                hardlink(folder / row["file"], sample.run / folder_name / model / row["file"])
        if len(combined) != len(expected) or {r["view_id"] for r in combined.values()} != expected:
            raise ValueError(f"Incomplete {model} {support} feature index")
        pair_supports = {p["pair_id"]: p["support"][support] for p in sample.pairs}
        for row in combined.values():
            item = sample.items[row["view_id"]]
            assert row["support_view_id"] == pair_supports[item["pair_id"]]
        write_json(sample.run / folder_name / model / "index.json", combined)


def ref_scoring(sample, rows, main, reading, out):
    expected = {(a, "base", q) for a in REF_ARMS for q in sample.by_question}
    if {tuple(r["key"]) for r in rows} != expected:
        raise ValueError("Reference-576 fixed-coordinate responses do not cover all main questions")
    by_main = {(r["arm"], r["question_id"]): r for r in main if r["variant"] == "base" and r["arm"] in REF_ARMS}
    by_reference = {(r["arm"], r["question_id"]): r for r in rows}
    pilot = set(sample.manifest["cohorts"]["pilot"])
    deep = {p: b for b in ("deep_1", "deep_2") for p in sample.manifest["cohorts"][b]}
    crossed, cases = defaultdict(list), []
    for r in rows:
        q = sample.by_question[r["question_id"]]
        a, qid = r["arm"], r["question_id"]
        old = by_main[a, qid]
        assert r["status"] == "passed" and r["answer"]["decode_ok"] and r["body_sha256"] == old["body_sha256"]
        assert (r["input"]["rows_ref"], r["input"]["rows_query"]) == (576, 72)
        assert old["input"]["query_index"] == r["input"]["query_index"]
        assert old["selection"]["query_cells"] == r["selection"]["query_cells"]
        before, after = (outcome(q, x["answer"], reading) for x in (old, r))
        ref_old, ref_new = (outcome(q, x["answer"], reading)["correct"]
                            for x in (by_main["q16-global", qid], by_reference["q16-global", qid]))
        relative = (int(before["correct"]) - int(ref_old), int(after["correct"]) - int(ref_new))
        label = "pilot" if q["pair_id"] in pilot else "added"
        for cohort in ("all", label, deep.get(q["pair_id"])):
            if cohort is not None:
                crossed[cohort, a, q["role"], q["kind"]].append((before, after, relative, abs(r["margin"] - old["margin"])))
        if before["parsed"] != after["parsed"]:
            cases.append(dict(question_id=qid, pair_id=q["pair_id"], product=q["product"], cohort=label, arm=a,
                              role=q["role"], kind=q["kind"], truth=q["truth_letter"], pool16=before["parsed"],
                              ref576=after["parsed"], pool16_ok=before["correct"], ref576_ok=after["correct"],
                              relative_pool16=relative[0], relative_ref576=relative[1]))
    table = []
    for (label, arm, role, kind), group in sorted(crossed.items()):
        table.append(dict(cohort=label, arm=arm, role=role, kind=kind, n=len(group),
                          pool16_correct=sum(a["correct"] for a, b, d, m in group),
                          ref576_correct=sum(b["correct"] for a, b, d, m in group),
                          rescues=sum(not a["correct"] and b["correct"] for a, b, d, m in group),
                          losses=sum(a["correct"] and not b["correct"] for a, b, d, m in group),
                          semantic_changes=sum(a["parsed"] != b["parsed"] for a, b, d, m in group),
                          pool16_relative_Global=sum(d[0] for a, b, d, m in group),
                          ref576_relative_Global=sum(d[1] for a, b, d, m in group),
                          reverse_vs_Global=sum(d[0] * d[1] < 0 for a, b, d, m in group),
                          median_abs_margin_delta=round(median(m for a, b, d, m in group), 6)))
    write_csv(out / "reference_cross.csv", table)
    write_csv(out / "reference_cases.csv", cases)
    return dict(rows=len(rows), semantic_changes=len(cases), reverse_vs_Global=sum(
        c["reverse_vs_Global"] for c in table if c["cohort"] == "all"))


def timing(sample, workers, out):
    entries, seen = [], set()
    for folder in workers:
        ledgers = defaultdict(list)
        for row in read_rows(folder / "logs" / "timing.jsonl"):
            if row["event"] == "end":
                ledgers[row["pid"]].append({k: row[k] for k in ("name", "status", "seconds", "counts", "notes")})
        for file in sorted((folder / "logs").glob("*/*-20*T*Z.json")):
            for row in json.loads(file.read_text()):
                key = row["pid"], row["start"]
                if key in seen:
                    raise ValueError(f"Duplicate timing record {key}")
                seen.add(key)
                stages = ledgers[row["pid"]]
                entries.append(dict(worker=folder.name, wave=file.parent.name, task=row["command"][0], **row,
                                    seconds=round(row["end"] - row["start"], 3),
                                    stage_ledgers=json.dumps(stages, ensure_ascii=False)))
    if not entries:
        return {}
    write_csv(out / "deep_dispatch.csv", entries)
    points = sorted((t, delta) for row in entries for t, delta in ((row["start"], 1), (row["end"], -1)))
    prev, active, occupancy = points[0][0], 0, defaultdict(float)
    for t, delta in points:
        occupancy[active] += t - prev
        active, prev = active + delta, t
    assert active == 0
    by_wave = {}
    for wave in sorted({e["wave"] for e in entries}):
        use = [r for r in entries if r["wave"] == wave]
        by_wave[wave] = dict(commands=len(use), wall_s=round(max(r["end"] for r in use) - min(r["start"] for r in use), 3),
                             gpu_s=round(sum(r["seconds"] for r in use), 3), failed=sum(bool(r["code"]) for r in use))
    result = dict(
        by_wave=by_wave, first=datetime.fromtimestamp(points[0][0], timezone.utc).isoformat(),
        last=datetime.fromtimestamp(points[-1][0], timezone.utc).isoformat(),
        elapsed_s=round(points[-1][0] - points[0][0], 3),
        occupancy_s={n: round(s, 3) for n, s in sorted(occupancy.items())},
        gpu_hours=round(sum(e["seconds"] for e in entries) / 3600, 5),
        failed_gpu_s=round(sum(e["seconds"] for e in entries if e["code"]), 3),
        peak_mib={g: max(e["peak_mib"] for e in entries if e["gpu"] == g) for g in sorted({e["gpu"] for e in entries})})
    write_json(out / "deep_timing.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    sample = Sample(run_dir())
    run = sample.run
    if list((run / "logs").glob("gpu-*-restore.json")):
        raise ValueError("GPU holds must be restored before offline scoring")
    workers = sorted(p.parent.parent for p in (run / "workers").glob("*/data/MANIFEST.sha256"))
    sources = path_worker_map(sample, workers)
    acceptance = run / "acceptance"
    acceptance.mkdir(exist_ok=True)
    pilot = run.parent / PILOT_RUN
    rule = json.loads((pilot / "acceptance" / "parse-rule.json").read_text())
    write_json(acceptance / "parse-rule.json", dict(rule, source_run=str(pilot)))
    keys, rows = collect(sources, "answers/main.jsonl", run / "answers/main.jsonl", required=True)
    checked = verify_main(sample, keys, rows)
    for support in ("R1", "R2"):
        features(sample, sources, support)
    main_full = {p for source in sources for p in (source / "answers" / "attention").glob("*.pt")}
    if len(main_full) != len({p.name for p in main_full}):
        raise ValueError("Attention file collision among worker sources")
    for path in main_full:
        hardlink(path, run / "answers" / "attention" / path.name)
    if len(main_full) != sum(checked["stock_bitwise"].values()):
        raise ValueError("Attention file count does not match the verified full-answer count")
    out = run / "summary"
    out.mkdir(exist_ok=True)
    if not args.main_only:
        _, ref = collect(workers, "answers/reference.jsonl", run / "answers/reference.jsonl", required=True)
        checked["reference"] = ref_scoring(sample, ref, rows, rule["primary"], out)
        for model in ("qwen", "ad"):
            _, v = collect(workers, f"answers/deep-vit-{model}.jsonl", run / f"answers/deep-vit-{model}.jsonl")
            checked[f"deep_vit_{model}"] = dict(Counter(r["key"][0] for r in v))
        for worker in workers:
            for path in (worker / "answers" / "deep-llm").glob("*.jsonl"):
                hardlink(path, run / "answers" / "deep-llm" / worker.name / path.name)
    checked["gpu_timing"] = timing(sample, [*workers, run], out)
    write_json(out / ("main-acceptance.json" if args.main_only else "deep-acceptance.json"), checked)
    print(json.dumps(checked, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
