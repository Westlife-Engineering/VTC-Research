"""Publish compact E002 discovery results and a run record from verified local evidence."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

from .config import EXP, digest, load_pilot, run_dir
from .deep_dispatch import PILOT_RUN
from .runlog import now, write_json


SUMMARIES = (
    "summary/main_table.csv", "summary/same_question.csv", "summary/choice_transitions.csv",
    "summary/both_correct.csv", "summary/selection_exchange.csv", "summary/defect_reach.csv",
    "summary/variants.csv", "summary/pilot_comparisons.csv", "summary/reference_cross.csv",
    "summary/deep-acceptance.json", "summary/deep_timing.json",
    "summary/deep-vit/deep-vit-summary.json", "summary/deep-llm/conditions.csv",
    "summary/deep-llm/d4-matched-controls.json", "summary/deep-llm/verification.json",
    "summary/deep-llm/same-image-question-overlap-summary.csv",
    "acceptance/data-freeze-audit.json", "logs/gpu-restore-audit.json",
)

EVIDENCE = (
    "data/MANIFEST.sha256", "data/manifest.json", "answers/main.jsonl", "answers/reference.jsonl",
    "answers/deep-vit-qwen.jsonl", "answers/deep-vit-ad.jsonl", "logs/gpu-dispatch.jsonl",
    "summary/deep_dispatch.csv", "summary/reference_cases.csv", "provenance/pip.freeze",
    "provenance/before-main.tar.gz", "provenance/before-deep-reference.tar.gz",
    "provenance/before-mechanism-retry.tar.gz", "provenance/before-conditional.tar.gz",
    "provenance/before-iterate-01.tar.gz", "provenance/before-iterate-02.tar.gz", "provenance/closeout.tar.gz",
    "provenance/d6-paired-score.py", "provenance/score-iterate.py", "provenance/summarize-conditional.py",
)


def evidence(path):
    return dict(uri=f"ssh://gpu41{path.resolve()}", retention="key", state="available",
                sha256=digest(path), size_bytes=path.stat().st_size, verified_at=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", nargs="*", default=[], help="additional compact summary filenames relative to the run")
    args = parser.parse_args()
    r = run_dir()
    target = EXP / "results" / "deep"
    target.mkdir(parents=True, exist_ok=True)
    accepted = json.loads((r / "summary/deep-acceptance.json").read_text())
    vit = json.loads((r / "summary/deep-vit/deep-vit-summary.json").read_text())
    llm = json.loads((r / "summary/deep-llm/verification.json").read_text())
    restores = json.loads((r / "logs/gpu-restore-audit.json").read_text())
    assert not vit["missing"] and llm["status"] == "passed"
    assert restores["cards"] and all(row["verified"] for row in restores["cards"].values())
    identity = json.loads((r / "provenance/run-id.json").read_bytes())["run_id"]
    root = Path(subprocess.check_output(["git", "-C", str(EXP), "rev-parse", "--show-toplevel"], text=True).strip())
    provenance = json.loads((r / "provenance/closeout.json").read_text())
    timing = json.loads((r / "summary/deep_timing.json").read_text())
    pilot = load_pilot()
    compact = []
    for name in (*SUMMARIES, *args.extra):
        path = r / name
        if not path.is_relative_to(r) or not path.resolve().is_relative_to(r):
            parser.error(f"not a run path: {name}")
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
        assert digest(dest) == digest(path)
        compact.append(dest.relative_to(root).as_posix())
    critical = [r / name for name in EVIDENCE]
    critical += sorted((r / "provenance").glob("wave-*.json"))
    critical += sorted((r / "answers" / "deep-llm").glob("**/*.jsonl"))
    critical += sorted((r / "answers").glob("deep-vit-followup-*.jsonl"))
    critical += sorted((r / "workers").glob("*/answers/reference_followup.jsonl"))
    critical += sorted((r / "workers").glob("*/answers/evidence_expression.jsonl"))
    critical += sorted((r / "workers").glob("*/answers/brainstorm-fixed-query.jsonl"))
    metrics = [
        dict(name="gpu_hours", task="resources", split="discovery", arm="all", value=timing["gpu_hours"],
             unit="GPU·h", source=(target / "summary/deep_timing.json").relative_to(root).as_posix()),
        dict(name="elapsed", task="resources", split="discovery", arm="all", value=timing["elapsed_s"],
             unit="s", source=(target / "summary/deep_timing.json").relative_to(root).as_posix()),
    ]
    for row in csv.DictReader((r / "summary/pilot_comparisons.csv").open()):
        for metric in ("fp", "hit", "type_visible", "loc_visible", "joint_visible", "normal_choices"):
            metrics.append(dict(name=metric, task="industrial-qa", split="discovery", arm=row["arm"],
                                value=int(row[metric]), unit="questions" if metric != "joint_visible" else "workpieces",
                                source=(target / "summary/pilot_comparisons.csv").relative_to(root).as_posix()))
    record = dict(
        run_id=identity, experiment_id="E002", parent_run_ids=[PILOT_RUN], kind="evaluation", status="passed",
        artifact_uri=f"ssh://gpu41{r}", source_records=compact,
        git_commit=provenance["git_head"], branch=provenance["git_branch"],
        working_tree_hash=provenance["working_tree_hash"], snapshot_uri=provenance["snapshot_uri"],
        config_hash=digest(r / "data/MANIFEST.sha256"), pilot_config_hash=provenance["config_hash"],
        command=[
            ["python", "-B", "-u", "-m", "e002.deep_gpu", str(path)]
            for path in (r / "provenance" / name for name in
                         ("wave-main.json", "wave-deep-reference.json", "wave-mechanism-retry.json",
                          "wave-conditional.json", "wave-iterate-01.json", "wave-iterate-02.json"))
        ],
        model_revision={key: pilot["revisions"][key] for key in ("qwen", "ad_copilot")},
        dataset_revision=dict(revision=pilot["revisions"]["real_iad"], split="Real-IAD train discovery",
                              manifest_sha256=digest(r / "data/MANIFEST.sha256")),
        evaluator_revision=dict(scoring_sha256=digest(EXP / "e002/scoring.py"), primary="first-token",
                                choice="strict", parse_rule_sha256=digest(r / "acceptance/parse-rule.json")),
        hardware=dict(host="gpu41", cards=restores["cards"], gpu_model="GeForce RTX 3090"),
        environment=provenance["environment"], gpu_hours=timing["gpu_hours"],
        evidence=[evidence(path) for path in critical if path.exists()],
        acceptance=dict(main=accepted["counts"], stock_bitwise=accepted["stock_bitwise"], reference=accepted["reference"],
                        vision=vit["counts"], language=sum(row["passed"] for row in llm["coverage"]),
                        GPU_holds_verified=list(restores["cards"])),
        metrics=metrics,
    )
    write_json(EXP / "results" / "runs" / f"{identity}.json", record)
    print(identity)


if __name__ == "__main__":
    main()
