"""CPU-side analyses around the two diagnostics; writes records/diagnostics-analysis.json.

Usage: diag_analysis.py <CDPruner paired.jsonl> <VisionZip paired.jsonl> <ScienceQA crop paired.jsonl>

1. RefCOCO: the six archived arms on the frozen 128-image / 955-expression sample, scored with the
   padded-box restoration (and, for reference, exactly as the campaign scored them), by stratum, with a
   paired image-level bootstrap of each arm against Vanilla.
2. RefCOCO: every arm by processing position and prompt length, and for VisionZip the distance between
   the RPME positions and the original ones.
3. ScienceQA: the official 2023 parser (``eval_science_qa.py`` at ce1aa08d) on every archived padding
   answer and every crop answer, against the task's scorer.
"""

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import diag_common as common
import diag_accept_refcoco as ref
import diag_accept_scienceqa as sqa

EXP = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP / "audit"))
import common as audit  # noqa: E402

ARMS = ("vanilla", "f144", "tokenpacker", "mqt", "visionzip", "cdpruner")
INTERVENTIONS = (("cdpruner", "cdpruner_sparse"), ("visionzip", "visionzip_rpme"))
LENGTH_BINS = (("< 250", 0, 250), ("250-349", 250, 350), ("350-449", 350, 450), ("450-599", 450, 600), (">= 600", 600, 10**6))
OPTIONS = ["A", "B", "C", "D", "E"]


def official(text, n_choices):
    """eval_science_qa.py@ce1aa08d lines 62-76: the parsed letter, or None when the parser fails."""
    if text in OPTIONS:
        answer = text
    elif len(text) >= 3 and text[0] in OPTIONS and text[1:3] == ". ":
        answer = text[0]
    else:
        found = re.findall(r"The answer is ([A-Z]).", text)
        answer = found[0] if len(found) == 1 else "FAILED"
    return answer if answer in OPTIONS[:n_choices] else None


def count_choices(prompt):
    return len(re.findall(r"^([A-E])\. ", prompt, re.M))


def table(rows):
    if not rows:
        return None
    n = len(rows)
    return dict(expressions=n, correct=sum(r["hit"] for r in rows), acc=100 * sum(r["hit"] for r in rows) / n,
                iou=100 * sum(r["iou"] for r in rows) / n)


def by_stratum(rows):
    return {s: table([r for r in rows if r["stratum"] == s]) for s in common.STRATA}


def paired_bootstrap(rows, draws=10000, seed=20261206):
    """Percentile interval of mean(hit_b - hit_a) over resampled images (an estimate); rows carry both hits."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["image_id"]].append(int(r["b"]) - int(r["a"]))
    images = sorted(groups)
    rng = random.Random(seed)
    out = []
    for _ in range(draws):
        members = [v for _ in images for v in groups[images[rng.randrange(len(images))]]]
        out.append(100 * sum(members) / len(members))
    out.sort()
    return [out[int(0.025 * draws)], out[int(0.975 * draws) - 1]]


def arm_samples(arm, expressions):
    archived = common.archive(arm, {e["chunk"] for e in expressions})
    return {e["subset_id"]: archived[e["chunk"], e["doc_id"]]["sample"] for e in expressions}


def refcoco(expressions, cdp_path, vz_path):
    scorer = common.pinned_scorer()
    samples = {arm: arm_samples(arm, expressions) for arm in ARMS}
    rows = []
    for e in expressions:
        x, y, w, h = e["bbox_raw"]
        width, height = e["width"], e["height"]
        row = dict(subset_id=e["subset_id"], image_id=e["image_id"], stratum=e["stratum"], width=width, height=height)
        for arm in ARMS:
            sample = samples[arm][e["subset_id"]]
            gt = sample["refcoco_IoU"]["bbox"]
            if (sample["refcoco_IoU"]["answer"] != e["expression"]
                    or str(sample["refcoco_IoU"]["ann_id"]) != str(e["ann_id"])
                    or any(abs(a - b) > 1e-6 for a, b in zip(gt, (x / width, y / height, (x + w) / width, (y + h) / height)))):
                raise ValueError(f"Archived truth of {arm} differs for subset doc {e['subset_id']}")
            fresh = ref.restored(scorer, common.answer(sample), gt, width, height)
            raw_hit = bool(scorer.compute_accuracy(gt, sample["refcoco_IoU"]["pred"], 0.5))
            if fresh["pred"] != sample["refcoco_IoU"]["pred"]:
                raise ValueError(f"Archived answer of {arm} does not re-parse for subset doc {e['subset_id']}")
            row[arm] = dict(hit=fresh["hit"], iou=fresh["iou"], raw_hit=raw_hit,
                            unparsable=fresh["pred"] == [0, 0, 0, 0], text=common.answer(sample))
        rows.append(row)
    paired = {name: common.lines(path) for (arm, name), path in zip(INTERVENTIONS, (cdp_path, vz_path))}
    for (arm, name), listed in zip(INTERVENTIONS, (paired["cdpruner_sparse"], paired["visionzip_rpme"])):
        if len(listed) != len(rows):
            raise ValueError(f"{name}: {len(listed)} paired rows for {len(rows)} expressions")
        for r, item in zip(rows, listed):
            if (r["subset_id"] != item["subset_doc"] or r[arm]["text"] != item["control"]["text"]
                    or r[arm]["hit"] != item["control"]["hit"]):
                raise ValueError(f"The paired file of {name} does not carry the archived control")
            r[name] = dict(hit=item["new"]["hit"], iou=item["new"]["iou"], raw_hit=None,
                           unparsable=item["new"]["pred"] == [0, 0, 0, 0], text=item["new"]["text"])
    names = list(ARMS) + [name for _, name in INTERVENTIONS]
    out = dict(arms={})
    for name in names:
        out["arms"][name] = dict(
            restored=table([dict(r[name], stratum=r["stratum"]) for r in rows]),
            restored_by_stratum=by_stratum([dict(r[name], stratum=r["stratum"]) for r in rows]),
            as_scored_in_the_campaign=table([dict(r[name], hit=r[name]["raw_hit"]) for r in rows]) if name in ARMS else None,
            unparsable=sum(r[name]["unparsable"] for r in rows),
            vs_vanilla_pp=100 * (sum(r[name]["hit"] for r in rows) - sum(r["vanilla"]["hit"] for r in rows)) / len(rows),
            vs_vanilla_95=paired_bootstrap([dict(r, a=r["vanilla"]["hit"], b=r[name]["hit"]) for r in rows]))
    return rows, out


def order_and_positions(rows, cdp_dir, vz_dirs):
    """Prompt length and processing position of every expression, and the VisionZip RPME offsets."""

    def rows_of(folders, passes):
        out = {}
        for folder in folders:
            for row in common.lines(Path(folder) / "diag-trace.jsonl"):
                if row["pass_name"] in passes:
                    out.setdefault(int(row.get("origin", row["subset_doc"])), row)
        return out

    traces = {"cdpruner": rows_of([cdp_dir], ("sparse",)),
              "visionzip": rows_of(vz_dirs, ("rpme",))}
    names = ("vanilla", "f144", "cdpruner", "cdpruner_sparse", "visionzip", "visionzip_rpme")
    out = dict(order_is_subset_id_order=[
        [int(row.get("origin", row["subset_doc"])) for row in common.lines(Path(f) / "diag-trace.jsonl")
         if row["pass_name"] == p] == sorted(range(len(rows)))
        for f, p in [(cdp_dir, "sparse")] + [(f, "rpme") for f in vz_dirs]],
        expressions_per_visionzip_attempt=[sum(1 for row in common.lines(Path(f) / "diag-trace.jsonl")
                                              if row["pass_name"] == "rpme") for f in vz_dirs])
    lengths_cdp = {j: r["length"] for j, r in traces["cdpruner"].items()}
    lengths_vz = {j: r["length"] for j, r in traces["visionzip"].items()}
    out["prompt_lengths_differ_between_arms"] = sum(lengths_cdp[j] != lengths_vz.get(j) for j in lengths_cdp)
    for r in rows:
        r["length"] = lengths_cdp[r["subset_id"]]
        r["stratum_or_aspect"] = r["stratum"]
    order = sorted(rows, key=lambda r: -r["length"])
    cut = len(order) // 2
    halves = {}
    for label, part in (("longer half", order[:cut]), ("shorter half", order[cut:])):
        halves[label] = dict(
            expressions=len(part), prompt_length_min=min(r["length"] for r in part), prompt_length_max=max(r["length"] for r in part),
            strata={s: sum(r["stratum"] == s for r in part) for s in common.STRATA},
            images=len({r["image_id"] for r in part}),
            arms={a: table([dict(r[a], stratum=r["stratum"]) for r in part]) for a in names})
    out["by_prompt_length_half"] = halves
    out["by_prompt_length_bin"] = [
        dict(lengths=label, expressions=len(part), **{a: round(100 * sum(r[a]["hit"] for r in part) / len(part), 2)
                                                     for a in names})
        for label, low, high in LENGTH_BINS if (part := [r for r in rows if low <= r["length"] < high])]
    offset, largest = Counter(), Counter()
    for row in traces["visionzip"].values():
        own = [35 + i for i in row["sequence_indices"]]
        offset[max(abs(a - b) for a, b in zip(row["prefill_positions"][35:35 + row["k"]], own))] += 1
        largest[max(row["sequence_indices"])] += 1
    out["visionzip_rpme_minus_own_index_largest_offset_per_expression"] = dict(sorted(offset.items()))
    out["visionzip_largest_selected_index"] = dict(sorted(largest.items()))
    return out


def scienceqa(crop_paired):
    control = audit.Run(sqa.TASK, json.loads((sqa.CONTROL / "done.json").read_text()))
    crop = {r["doc_id"]: r for r in common.lines(crop_paired)}
    if sorted(crop) != list(range(len(control.samples))) or len(control.samples) != 2017:
        raise ValueError("The crop record does not cover the 2,017 questions")
    out = dict(questions=2017, parser_correct=dict(pad=0, crop=0), task_correct=dict(pad=0, crop=0),
               answer_forms=Counter(), disagreements=[])
    for i in range(2017):
        n_choices = count_choices(control.samples[i]["input"])
        target = control.samples[i]["target"]
        for arm, text, native in (("pad", common.answer(control.samples[i]), bool(control.samples[i]["exact_match"])),
                                  ("crop", crop[i]["crop_text"], bool(crop[i]["crop"]))):
            parsed = official(text, n_choices)
            correct = parsed == target
            out["parser_correct"][arm] += correct
            out["task_correct"][arm] += native
            out["answer_forms"][f"{arm}: " + ("single letter A-E" if parsed is not None and len(text) == 1 else "other")] += 1
            if correct != native:
                out["disagreements"].append(dict(doc_id=i, arm=arm, text=text, task=native, parsed=parsed))
    out["parser_correct"] = {k: int(v) for k, v in out["parser_correct"].items()}
    out["task_correct"] = {k: int(v) for k, v in out["task_correct"].items()}
    out["answer_forms"] = dict(out["answer_forms"])
    return out


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    expressions = json.loads((common.RECORDS / "refcoco-sample.json").read_text())["expressions"]
    rows, ref_out = refcoco(expressions, argv[0], argv[1])
    vz_dir = Path(argv[1]).parent
    vz_dirs = [vz_dir] + [Path(a["path"]) for a in json.loads((vz_dir / "acceptance.json").read_text())["attempts"]
                          if Path(a["path"]) != vz_dir]
    ref_out["order_and_positions"] = order_and_positions(rows, Path(argv[0]).parent, vz_dirs)
    out = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), refcoco=ref_out, scienceqa_official_parser=scienceqa(argv[2]))
    (common.RECORDS / "diagnostics-analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    for name, v in ref_out["arms"].items():
        scored = v["as_scored_in_the_campaign"]
        print(f"{name:16s} restored {v['restored']['correct']:4d}/{v['restored']['expressions']} = {v['restored']['acc']:6.2f}% "
              f"iou {v['restored']['iou']:5.2f} | as scored in the campaign "
              f"{scored['acc'] if scored else '-':>6} | vs vanilla {v['vs_vanilla_pp']:+6.2f} "
              f"[{v['vs_vanilla_95'][0]:+.2f}, {v['vs_vanilla_95'][1]:+.2f}] unparsable {v['unparsable']}")
    print(json.dumps(ref_out["order_and_positions"], indent=1, ensure_ascii=False))
    print(json.dumps(out["scienceqa_official_parser"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
