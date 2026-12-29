"""Join E002 deep ViT captures, standard 18-arm predictions and frozen development strata on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import median

import torch

from .cohort import Sample, read_lines
from .config import digest
from .deep_vit import LAYERS
from .features import Features, TAPS
from .runlog import write_json
from .scoring import outcome
from .summarize import write_csv

MODELS = ("qwen", "ad")
MAIN = dict(qwen=("q8", "q16-global", "q24", "q32"), ad=("ad8", "ad16", "ad24", "ad32"))


def records(root, path, index):
    result = {}
    for folder in root:
        source = folder / path
        if not source.exists():
            continue
        for row in read_lines(source):
            if row.get("status") != "passed":
                continue
            if path.name == "main.jsonl" and row["variant"] != "base":
                continue
            key = index(row)
            if key in result:
                raise ValueError(f"duplicate passed record {key} at {source}")
            result[key] = dict(row, source=str(source))
    return result


def tags(item):
    if item["role"] == "normal":
        return ("normal",)
    result = ["visible"]
    if item["area_bin"] == "tiny":
        result.append("tiny")
    if item["defect_code"] == "QS":
        result.append("missing-part")
    return result


def score(record, question):
    return outcome(question, record["answer"], "first-token") if record and "answer" in record else None


def transition(first, second, question):
    src, dest = score(first, question), score(second, question)
    if src is None or dest is None:
        return "missing"
    if dest["correct"]:
        return "both-correct" if src["correct"] else "rescue"
    return "loss" if src["correct"] else "both-wrong"


def feature_relation(model, data, q, item, main):
    """Observe each map's within-grid distances, mask reach and top-five reference-neighbor continuity."""
    coverage = torch.tensor(item["coverage"], dtype=torch.float32).flatten() if item["coverage"] is not None else None
    previous = None
    output = []
    for block, arm in zip(LAYERS, MAIN[model]):
        index = TAPS.index(block)
        dev = data["dev"][index].float()
        selected = torch.argsort(dev, descending=True, stable=True)[:72]
        matching, near5 = data["match_cell"][index], data["top5_pos"][index]
        nearest_cells, nearest_cos = near5 // 4, data["top5_cos"][index].float()
        spatial = torch.arange(matching.numel())
        displacement = ((matching // 24 - spatial // 24).abs() + (matching % 24 - spatial % 24).abs()).float()
        first = main.get(("q16-global", q["question_id"]))
        second = main.get((arm, q["question_id"]))
        entry = dict(model=model, block=block, arm=arm, pair_id=q["pair_id"], view_id=q["view_id"],
                     question_id=q["question_id"], kind=q["kind"], product=q["product"], camera=q["camera"],
                     role=q["role"], defect_code=q["defect_code"], transition=transition(first, second, q),
                     reference_answer=(score(first, q) or {}).get("parsed"), answer=(score(second, q) or {}).get("parsed"),
                     dev_median=float(dev.median()), top72_dev_mean=float(dev[selected].mean()),
                     top72_nearest_cos=float(nearest_cos[selected, 0].mean()),
                     top72_match_l1=float(displacement[selected].mean()),
                     top72_shared_neighbor_pos=None, top72_shared_neighbor_cell=None,
                     annotated_cells=int((coverage > 0).sum()) if coverage is not None else None,
                     mask_area_retained=float(coverage[selected].sum() / coverage.sum()) if coverage is not None else None,
                     mask_mean_dev=float((coverage * dev).sum() / coverage.sum()) if coverage is not None else None,
                     supporting_main_record=second["source"] if second else None)
        if previous is not None:
            entry["top72_shared_neighbor_pos"] = float((near5[:, :, None] == previous[:, None, :])
                                                        .any(-1).sum(-1)[selected].float().mean())
            entry["top72_shared_neighbor_cell"] = float((nearest_cells[:, :, None] == (previous // 4)[:, None, :])
                                                         .any(-1).sum(-1)[selected].float().mean())
        previous = near5
        output.append(entry)
    return output


def summary_stats(rows, field):
    values = [row[field] for row in rows if row.get(field) is not None]
    return dict(n=len(values), median=median(values) if values else None)


def group(rows, by, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in by)].append(row)
    output = []
    for key, bucket in sorted(groups.items()):
        entry = dict(zip(by, key))
        entry.update(n=len(bucket), **{name: summary_stats(bucket, name) for name in fields})
        if "transition" in bucket[0]:
            entry["transitions"] = dict(Counter(row["transition"] for row in bucket))
        output.append(entry)
    return output


def paired_propagation(rows):
    """Compare the same direction on the fixed Global and random cells within each pair."""
    indexed = {(row["batch"], row["model"], row["block"], row["pair_id"], row["role"], row["control"]): row
               for row in rows}
    contrasts = []
    for key, top in indexed.items():
        if key[-1] != "global_top" or (*key[:-1], "random") not in indexed:
            continue
        control = indexed[(*key[:-1], "random")]
        outside_delta = top["outside_mean"] - control["outside_mean"]
        contrasts.append(dict(
            batch=top["batch"], model=top["model"], block=top["block"], role=top["role"], pair_id=top["pair_id"],
            outside_delta=outside_delta, input_delta=top["input_change"] - control["input_change"],
            outside_global_greater=int(outside_delta > 0),
            above_1e3_delta=top["outside_above_1e3"] - control["outside_above_1e3"]))
    return contrasts


def factorial(rows):
    """Same-question contrast of two candidate effects, also expressed as binary answer transitions."""
    by_arm = {(row["question_id"], row["kind"], row["arm"]): row for row in rows}
    designs = {"d7-swap": ("U+V", "A+V", "U+B", "A+B"),
               "deep-d7-normal-donor": ("own-own", "r2-own", "own-r2", "r2-r2")}
    effects = []
    for row in rows:
        kind, qid = row["kind"], row["question_id"]
        names = designs[kind]
        if row["arm"] != names[-1]:
            continue
        four = [by_arm.get((qid, kind, name)) for name in names]
        if any(arm is None or arm["margin"] is None for arm in four):
            continue
        neither, first, second, both = four
        m0, m1, m2, m12 = [arm["margin"] for arm in four]
        effects.append(dict(batch=row["batch"], kind=kind, question_id=qid, role=row["role"],
                            pair_id=row["pair_id"], product=row["product"], first_without_second=m1 - m0,
                            first_with_second=m12 - m2, second_without_first=m2 - m0,
                            second_with_first=m12 - m1, interaction=m12 - m1 - m2 + m0,
                            first_changes_without_second=int(first["answer"] != neither["answer"]),
                            first_changes_with_second=int(both["answer"] != second["answer"]),
                            second_changes_without_first=int(second["answer"] != neither["answer"]),
                            second_changes_with_first=int(both["answer"] != first["answer"])))
    return effects


def aggregate(run, workers, output):
    sample = Sample(run)
    batches = sample.manifest["cohorts"]
    pairs = {pair_id: name for name in ("deep_1", "deep_2") for pair_id in batches[name]}
    if len(pairs) != sum(len(batches[name]) for name in ("deep_1", "deep_2")):
        raise ValueError("deep batches overlap")
    if not pairs or not pairs.keys() <= {pair["pair_id"] for pair in sample.pairs}:
        raise ValueError("deep cohorts do not match the frozen pair manifest")
    support_of_pair = {pair["pair_id"]: pair["support"]["R1"] for pair in sample.pairs}
    queries = {qid: question for qid, question in sample.by_question.items() if question["pair_id"] in pairs}
    main = records(workers, Path("answers/main.jsonl"), lambda row: (row["arm"], row["question_id"]))
    deep = {model: records(workers, Path(f"answers/deep-vit-{model}.jsonl"), lambda row: tuple(row["key"]))
            for model in MODELS}
    feature_roots = [Features(folder) for folder in workers]
    d1, d2, d3_rank, d3, d7, d7_rank = [], [], [], [], [], []
    missing = defaultdict(list)
    seen_d3 = set()
    for qid, question in queries.items():
        view, pair_id = question["view_id"], question["pair_id"]
        item, batch = sample.items[view], pairs[pair_id]
        base = main.get(("q16-global", qid))
        if base is None:
            missing["d1-main-reference"].append(qid)
        for model in MODELS:
            for arm in MAIN[model]:
                if (arm, qid) not in main:
                    missing["d1-main-arm"].append([arm, qid])
            if question["kind"] == "binary":
                if (row := deep[model].get(("d7-gradxact", "own-top", qid))) is None:
                    missing["d7-gradxact"].append([model, qid])
                else:
                    for name, stats in row["comparisons"].items():
                        d7_rank.append(dict(model=model, batch=batch, question_id=qid, pair_id=pair_id,
                                            role=item["role"], comparison=name, spearman=stats["spearman"],
                                            target_replayed=row["target_matches_answer"], overlap4=stats["overlap"]["4"],
                                            overlap72=stats["overlap"]["72"], source=row["source"]))
            if (model, view) not in seen_d3:
                seen_d3.add((model, view))
                roots = [root for root in feature_roots if view in root.by_view[model]]
                if len(roots) > 1:
                    raise ValueError(f"more than one feature root has {model} {view}")
                if (signal := deep[model].get(("deep-d3-signal", model, view))) is None:
                    missing["d3-signal"].append([model, view])
                else:
                    coverage = torch.tensor(item["coverage"], dtype=torch.float32).flatten() if item["coverage"] is not None else None
                    for left, right in combinations(("sub_max", "concat", "merger"), 2):
                        chosen = [signal["selections"][name]["cells"] for name in (left, right)]
                        reached = ([float(coverage[cells].sum() / coverage.sum()) for cells in chosen]
                                   if coverage is not None else [None, None])
                        d3_rank.append(dict(model=model, view_id=view, batch=batch, role=item["role"], left=left, right=right,
                                            product=item["product"], defect_code=item["defect_code"], area_bin=item["area_bin"],
                                            overlap=len(set(chosen[0]) & set(chosen[1])), source=signal["source"],
                                            left_mask_retained=reached[0], right_mask_retained=reached[1],
                                            mask_retention_delta=reached[1] - reached[0] if coverage is not None else None))
            roots = [root for root in feature_roots if view in root.by_view[model]]
            if len(roots) != 1:
                if question["kind"] == "binary":
                    missing["d1-feature"].append([model, view])
            else:
                feat = roots[0].get(model, view)
                if feat["support_view_id"] != support_of_pair[pair_id]:
                    raise ValueError("D1 feature support is inconsistent with the frozen pair")
                for record in feature_relation(model, feat, question, item, main):
                    for stratum in tags(item):
                        d1.append(dict(record, batch=batch, stratum=stratum))
                # Only retain the current image; the main cache also holds the BF16 merger tensor.
                roots[0].cache.clear()
            for name in ("sub_max", "concat", "merger"):
                setting = f"{model}:{name}"
                found = deep["qwen"].get(("deep-d3-read", setting, qid))
                if found is None:
                    missing["d3-read"].append([setting, qid])
                    continue
                old = deep["qwen"].get(("deep-d3-read", f"{model}:sub_max", qid))
                d3.append(dict(batch=batch, question_id=qid, pair_id=pair_id, view_id=view, kind=question["kind"],
                               role=item["role"], product=item["product"], defect_code=item["defect_code"], arm=setting,
                               n_ref=found["input"]["rows_ref"], n_query=found["input"]["rows_query"],
                               transition=transition(base, found, question), versus_sub_max=transition(old, found, question),
                               answer=score(found, question)["parsed"], source=found["source"]))
        if question["kind"] != "binary":
            continue
        for test, settings, ref in (
                ("d7-swap", ("A+V", "U+B", "A+B", "U+V"), "U+V"),
                ("deep-d7-normal-donor", ("own-own", "r2-own", "own-r2", "r2-r2"), "own-own")):
            if test == "deep-d7-normal-donor" and item["role"] != "normal":
                continue
            baseline = deep["qwen"].get((test, ref, qid))
            for setting in settings:
                row = deep["qwen"].get((test, setting, qid))
                if row is None:
                    missing[test].append([setting, qid])
                    continue
                current = score(row, question)
                d7.append(dict(batch=batch, kind=test, role=item["role"], product=item["product"],
                               question_id=qid, pair_id=pair_id, view_id=view, arm=setting,
                               transition=transition(baseline, row, question), answer=current["parsed"] if current else None,
                               margin=row.get("margin"), missing=row.get("missing"), source=row["source"]))
    for pair_id, batch in pairs.items():
        for model in MODELS:
            for block in LAYERS:
                for control in ("identity", "global_top", "random"):
                    setting = f"L{block}:{control}"
                    found = deep[model].get(("deep-d2", setting, pair_id))
                    if found is None:
                        missing["d2"].append([model, setting, pair_id])
                        continue
                    for role in ("normal", "visible"):
                        d2.append(dict(batch=batch, model=model, block=block, control=control, role=role,
                                       pair_id=pair_id, product=found["product"], view_id=found[f"{role}_view"],
                                       cell=found["cell"], input_change=found["input_change"], full_attention=found["full_attention"],
                                       replay_exact=found["replay_exact"], source=found["source"], **found[role]))
    d2_paired = paired_propagation(d2)
    d7_effect = factorial(d7)
    paths = dict(d1=d1, d2=d2, d2_paired=d2_paired, d3_rank=d3_rank, d3=d3, d7=d7, d7_rank=d7_rank, d7_effect=d7_effect)
    for name, rows in paths.items():
        write_csv(output / f"{name}.csv", rows)
    report = dict(
        source_manifest=sample.manifest_sha256, batches={name: len(batches[name]) for name in ("deep_1", "deep_2")},
        counts={name: len(rows) for name, rows in paths.items()}, missing=dict(missing),
        d1=group(d1, ("batch", "model", "block", "kind", "stratum"),
                 ("dev_median", "top72_nearest_cos", "top72_shared_neighbor_pos", "mask_area_retained")),
        d2=group(d2, ("batch", "model", "block", "control", "role"),
                 ("swapped", "inside_mean", "outside_mean", "outside_above_1e3")),
        d2_paired=group(d2_paired, ("batch", "model", "block", "role"),
                        ("outside_delta", "input_delta", "outside_global_greater", "above_1e3_delta")),
        d3_rank=group(d3_rank, ("batch", "model", "role", "left", "right"), ("overlap", "mask_retention_delta")),
        d3=group(d3, ("batch", "arm", "kind", "role"), ()),
        d7=group(d7, ("batch", "kind", "arm", "role"), ("margin",)),
        d7_effect=group(d7_effect, ("batch", "kind", "role"),
                        ("first_without_second", "first_with_second", "second_without_first", "second_with_first",
                         "interaction", "first_changes_without_second", "first_changes_with_second")),
        d7_rank=group(d7_rank, ("batch", "model", "role", "comparison"), ("spearman", "overlap72")),
        sources={str(path): digest(path) for worker in workers for path in
                 (worker / "answers" / name for name in ("main.jsonl", "deep-vit-qwen.jsonl", "deep-vit-ad.jsonl")) if path.is_file()})
    write_json(output / "deep-vit-summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="master run containing the frozen extension manifest")
    parser.add_argument("--worker", action="append", type=Path, default=[], help="worker containing features and answers (repeatable)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / "summary" / "deep-vit"
    output.mkdir(parents=True, exist_ok=True)
    report = aggregate(args.run, args.worker or [args.run], output)
    print(report["counts"])
    print("missing", {name: len(rows) for name, rows in report["missing"].items()})


if __name__ == "__main__":
    main()
