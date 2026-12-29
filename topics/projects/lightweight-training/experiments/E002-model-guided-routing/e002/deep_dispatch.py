"""Materialize disjoint E002 worker inputs and declare resumable job waves."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .cohort import Sample
from .config import digest, run_dir
from .runlog import write_json

PILOT_RUN = "20261228T143034Z-gpu41-bb3525d0db8b4c2d8acac2c1cd2fd5f1"


def write_lines(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")


def prepare_inputs(sample, folder, ids, cohort):
    target = folder / "data"
    pairs = [p for p in sample.pairs if p["pair_id"] in ids]
    views = {item["view_id"] for pair in pairs for _, item in sample.sides(pair)}
    items = [sample.items[view] for view in sorted(views)]
    support_ids = {view for pair in pairs for view in pair["support"].values() if view}
    supports = [sample.support_rows[view] for view in sorted(support_ids)]
    manifest = dict(sample.manifest, cohorts={k: [p for p in v if p in ids]
                                             for k, v in sample.manifest["cohorts"].items()},
                    parent_manifest_sha256=sample.manifest_sha256, worker=folder.name, worker_pairs=sorted(ids),
                    small_batch_pairs=[p["pair_id"] for p in pairs if p["small_batch"]], worker_cohort=cohort)
    if (target / "MANIFEST.sha256").exists():
        if json.loads((target / "manifest.json").read_text()) != manifest:
            raise ValueError(f"Refusing to change an existing worker's sample: {folder}")
        return
    target.mkdir(parents=True, exist_ok=True)
    for path in {row["image"] for row in (*items, *supports)} | {row["mask"] for row in items if row["mask"]}:
        dest = target / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            os.link(sample.data / path, dest)
    write_json(target / "manifest.json", manifest)
    write_lines(target / "pairs.jsonl", pairs)
    write_lines(target / "items.jsonl", items)
    write_lines(target / "supports.jsonl", supports)
    write_lines(target / "questions.jsonl", (q for q in sample.questions if q["pair_id"] in ids))
    write_lines(target / "gaps.jsonl", (q for q in sample.gaps if q["view_id"] in views))
    names = ("manifest.json", "pairs.jsonl", "items.jsonl", "supports.jsonl", "questions.jsonl", "gaps.jsonl")
    text = "".join(f"{digest(target / name)}  {name}\n" for name in names)
    manifest_tmp = target / "MANIFEST.tmp"
    manifest_tmp.write_text(text)
    manifest_tmp.replace(target / "MANIFEST.sha256")


def stage_main(deep=False):
    steps = [
        ["e002.extract", "--model", "qwen"], ["e002.main_table", "--part", "qwen"],
        ["e002.extract", "--model", "ad"], ["e002.main_table", "--part", "ad"],
        ["e002.main_table", "--part", "qwen-ad"],
    ]
    if deep:
        for part, model in (("qwen", "qwen"), ("ad", "ad"), ("qwen-ad", None)):
            if model:
                steps.append(["e002.extract", "--model", model, "--support", "R2"])
            steps.extend([["e002.main_table", "--part", part, "--variant", variant]
                          for variant in ("r2", "shift")])
    return steps


def job(folder, commands):
    return dict(name=folder.name, run=str(folder), commands=commands)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deep-shards", type=int, default=3, help="workers per independent intervention batch")
    parser.add_argument("--main-shards", type=int, default=6, help="workers for added pairs outside the deep batches")
    args = parser.parse_args()
    root = run_dir()
    sample = Sample(root)
    cohorts = sample.manifest["cohorts"]
    pilot = root.parent / PILOT_RUN
    d1, d2 = set(cohorts["deep_1"]), set(cohorts["deep_2"])
    added = set(cohorts["added"])
    pilot_ids = set(cohorts["pilot"])
    if d1 & d2 or not (d1 | d2) <= added or added & pilot_ids:
        raise ValueError("Intervention batches must partition distinct added pairs")
    if pilot_ids | added != {p["pair_id"] for p in sample.pairs}:
        raise ValueError("The declared cohorts do not reconcile with pairs.jsonl")
    waves = {name: [] for name in ("main", "deep", "reference")}
    inputs = [(f"deep_{batch}", cohorts[f"deep_{batch}"], args.deep_shards) for batch in (1, 2)]
    inputs.append(("added", [p for p in cohorts["added"] if p not in d1 | d2], args.main_shards))
    inputs.append(("pilot", cohorts["pilot"], 3))
    for label, ids, n in inputs:
        names = [f"{label}-{i + 1:02}" for i in range(n)]
        for index, name in enumerate(names):
            chosen = set(ids[index::n])
            if not chosen:
                continue
            folder = root / "workers" / name
            prepare_inputs(sample, folder, chosen, label)
            deep = label.startswith("deep_")
            if label != "pilot":
                waves["main"].append(job(folder, stage_main(deep)))
            reference = ["e002.deep_reference"]
            if label == "pilot":
                reference += ["--source-run", str(pilot)]
            waves["reference"].append(job(folder, [reference]))
            if deep:
                batch = label[-1:]
                waves["deep"].append(job(folder, [
                    ["e002.deep_vit", "--model", "qwen", "--stage", "capture"],
                    ["e002.deep_vit", "--model", "ad", "--stage", "capture"],
                    ["e002.deep_vit", "--model", "qwen", "--stage", "readout"],
                    ["e002.deep_vit", "--model", "qwen", "--stage", "importance"],
                    ["e002.deep_vit", "--model", "ad", "--stage", "importance"],
                    ["e002.deep_llm", "--model", "ad", "--task", "d4", "d6", "--batch", batch],
                    ["e002.deep_llm", "--model", "qwen", "--task", "d5", "d6", "--batch", batch],
                ]))
    for name, jobs in waves.items():
        write_json(root / "provenance" / f"wave-{name}.json", dict(stage=name, jobs=jobs))
    for name, jobs in waves.items():
        print(name, len(jobs), flush=True)


if __name__ == "__main__":
    main()
