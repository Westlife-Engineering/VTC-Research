"""Closeout: copy the compact tables into the experiment's results/ and write the Run record for tools/register_run.py.

Per-question records, feature files and logs stay in the run directory on gpu41; the Run record lists them
with their SHA-256. Figures are copied only when named, as half-size JPEG. Nothing here talks to a model or to Git.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import socket

from PIL import Image

from .cohort import Sample
from .config import EXP, digest, load_pilot
from .runlog import progress, write_json

TABLES = ("main_table.csv", "same_question.csv", "choice_transitions.csv", "both_correct.csv", "selection_overlap.csv",
          "selection_exchange.csv", "defect_reach.csv", "defect_reach_and_answer.json", "merger_distances.csv",
          "attention.csv", "truth_rank.csv", "variants.csv", "timing_stages.csv", "timing_overview.json",
          "digest.txt", "dispatch.csv", "completeness.json", "pilot_comparisons.csv", "paired_checks.csv", "pair_geometry.csv", "diagnostics.json")
NESTED = ("d2-swap_qwen.csv", "d2-swap_ad.csv", "d4-replace_ad.csv", "d6-block_qwen.csv", "d6-block_ad.csv",
          "d7-gradxact_qwen.csv", "d7-gradxact_ad.csv", "d7-swap_qwen.csv")
SPLIT = "e002-pilot"
PREFIX = "topics/projects/lightweight-training/experiments/E002-model-guided-routing/results/"


def metrics(summary: Path, reading: str) -> list[dict]:
    """Accuracy and denominator per arm and role-kind group, binary read with the accepted rule."""
    with open(summary / "main_table.csv", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("role") in ("normal", "visible")]
    out = []
    for row in rows:
        plan = row["kind"] != "binary"
        if row["reading"] != ("plan" if plan else reading):
            continue
        out.append(dict(name="accuracy", task=row["kind"], split=SPLIT + "-" + row["role"], arm=row["arm"], unit="fraction",
                        source="local-measurement", value=round(int(row["correct"]) / int(row["n"]), 4)))
        out.append(dict(name="n", task=row["kind"], split=SPLIT + "-" + row["role"], arm=row["arm"], unit="questions",
                        source="local-measurement", value=int(row["n"])))
    return out


def record(sample: Sample, results: Path) -> dict:
    summary = sample.run / "summary"
    source = json.loads((sample.run / "provenance" / "closeout.json").read_text())
    timing = json.loads((summary / "timing_overview.json").read_text())
    rule = json.loads((sample.run / "acceptance" / "parse-rule.json").read_text())
    audit = json.loads((summary / "completeness.json").read_text())
    assert audit["passed"] and audit["records"]["base"] == 3834
    checks = {model: json.loads((sample.run / "acceptance" / f"{model}.json").read_text())
              for model in ("qwen", "ad") if (sample.run / "acceptance" / f"{model}.json").exists()}
    pilot = load_pilot()
    uri = lambda path: f"ssh://{socket.gethostname()}{path}"
    evidence = []
    for relative in ("data/MANIFEST.sha256", "answers/main.jsonl", "answers/nested-qwen.jsonl", "answers/nested-ad.jsonl",
                     "logs/timing.jsonl", "logs/gpu-samples.jsonl", "acceptance/parse-rule.json", "acceptance/qwen.json",
                     "acceptance/ad.json", "provenance/source.tar.gz", "provenance/source.sha256", "provenance/pip.freeze",
                     "provenance/closeout.tar.gz", "provenance/closeout.sha256", "provenance/before-67.tgz",
                     "logs/units-corrected.log", "logs/score-01/stages.log", "summary/case_locator.csv", "summary/cases.json", "summary/overlays.sha256", "provenance/tensors.sha256", "provenance/check1.tar.gz", "provenance/check2.tar.gz", "summary/selection_cells_per_item.json",
                     *(str(p.relative_to(sample.run)) for p in sorted((sample.run / "logs").glob("pilot67-*/*")) if p.is_file()),
                     *(f"summary/{name}" for name in (*TABLES, *NESTED))):
        path = sample.run / relative
        if path.is_file():
            evidence.append(dict(retention="key" if relative.startswith(("data/", "answers/", "acceptance/", "provenance/"))
                                 else "reproducible", state="available", uri=uri(path), sha256=digest(path),
                                 size_bytes=path.stat().st_size))
    passed = len(checks) == 2 and all(check.get("passed") for check in checks.values())
    return dict(
        run_id=sample.run.name, experiment_id="E002", parent_run_ids=[], kind="evaluation",
        status="passed" if passed else "incomplete",
        artifact_uri=uri(sample.run), git_commit=source["git_head"], working_tree_hash=source["working_tree_hash"],
        snapshot_uri=source["snapshot_uri"], config_hash=source["config_hash"],
        command=(f"cd {EXP} && export E002_RUN={sample.run} && source env.sh && "
                 "bash $E002_RUN/provenance/dispatch67.sh pilot67-03 check "
                 "# resumes pilot67-01 all and pilot67-02 check, see RUNBOOK.md and logs/pilot67-*/control.log"),
        model_revision=(f"Qwen/Qwen2.5-VL-7B-Instruct {pilot['revisions']['qwen']}; jiang-cc/AD-Copilot "
                        f"{pilot['revisions']['ad_copilot']} (modeling_ad_copilot.py sha256 "
                        f"{source['models']['ad_copilot']['modeling_sha256']})"),
        dataset_revision=f"Real-IAD {pilot['revisions']['real_iad']}; E002 pilot MANIFEST.sha256 {sample.manifest_sha256}",
        evaluator_revision=f"e002/scoring.py sha256:{digest(EXP / 'e002' / 'scoring.py')} (binary reading: {rule['primary']})",
        hardware=f"{socket.gethostname()}, RTX 3090 24 GiB each, GPUs 6 and 7, one stage per GPU. Includes small-batch features cached from earlier preparation.",
        environment=source["environment"]["pip_freeze_uri"],
        gpu_hours=round(audit["dispatch"]["total_gpu_s"] / 3600, 4),
        source_records=sorted(f"{PREFIX}{name}" for name in (*TABLES, *NESTED) if (results / name).is_file()),
        metrics=metrics(summary, rule["primary"]),
        acceptance=dict(completeness=audit, binary_reading=rule["primary"], worst_strict_invalid_rate=rule["worst_strict_invalid_rate"],
                        checks={model: dict(passed=check["passed"], answers=check["answers"], nested=check.get("nested"),
                                            tower=check.get("tower"), pooled=check.get("pooled"))
                                for model, check in checks.items()},
                        failed_or_interrupted_stages=timing["failed_or_interrupted"]),
        compact_sha256={f"{PREFIX}{name}":digest(results / name) for name in (*TABLES,*NESTED) if (results/name).is_file()},
        evidence=evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="*", default=[], help="overlay file names (without folder) to keep as half-size JPEG")
    args = parser.parse_args()
    sample = Sample()
    summary, results = sample.run / "summary", EXP / "results"
    results.mkdir(exist_ok=True)
    copied = []
    for name in (*TABLES, *NESTED):
        if (summary / name).is_file():
            if name == "d4-replace_ad.csv":
                with (summary/name).open() as src, (results/name).open("w",newline="") as dst:
                    raw = csv.DictReader(src)
                    writer = csv.DictWriter(dst, fieldnames=[k for k in raw.fieldnames if k!="answer"], extrasaction="ignore")
                    writer.writeheader()
                    writer.writerows(raw)
            else:
                shutil.copy2(summary / name, results / name)
            copied.append(name)
    figures = 0
    if args.figures:
        (results / "figures").mkdir(exist_ok=True)
    for name in args.figures:
        with Image.open(summary / "overlays" / name) as image:
            image = image.convert("RGB")
            image = image.resize((image.width // 2, image.height // 2), Image.Resampling.LANCZOS)
            image.save(results / "figures" / f"{Path(name).stem}.jpg", quality=88)
        figures += 1
    write_json(summary / "run-record.json", record(sample, results))
    progress(f"closeout: {len(copied)} tables and {figures} figures copied to results/")


if __name__ == "__main__":
    main()
