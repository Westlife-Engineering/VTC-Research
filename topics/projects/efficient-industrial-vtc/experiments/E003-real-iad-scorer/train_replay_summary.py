"""Verify S0 replay provenance and score the training cache at fixed checkpoints."""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory

import numpy as np
import torch

import curve_metrics as cm
from curve_metrics import check
from s0.records import canonical, is_digest, read_json, read_locked, sha_file
import s0_registry as reg
from seedcheck_summary import verify_launcher, last_line
import train_replay as replay


JOBS = "a7f7377bb0ccb7e2876ab1037215b3468e3a3575f50be11f83cac80fad60bca5"
CURVES = "546e27ad846d17dbce95c5f953c3804fbf04b9a45f237b015ce7605495468192"
COUNT = len(replay.HEADS) * len(replay.OBSERVED_EPOCHS)


def score(logits, target, visibility):
    check(target.dtype == np.bool_ and target.ndim == 2 and target.shape == logits.shape
          and np.isfinite(logits).all() and visibility.shape == (len(logits),)
          and set(visibility) == set(replay.SPLIT) and np.array_equal(target.any(1), visibility == "visible"),
          "inconsistent visibility, mask or scores")
    for label, use in (("train", np.ones(len(logits), bool)), ("normal_visible", visibility != "invisible")):
        x, y = logits[use], target[use]
        row = {"population": label}
        for prefix, s, t in (("grid", x, y), ("max", x.max(1), y.any(1))):
            row.update({prefix + "_" + k: v for k, v in cm.metrics(s, t).items()})
        row.update(cm.decompose(x, y, 20))
        row["replay_bce"] = row["positive_bce_contribution"] + row["negative_bce_contribution"]
        yield row


def verified(home, job, pin):
    check(reg.RUN_ID.fullmatch(job) and is_digest(pin), "invalid launcher input")
    root = home / replay.REPLAY
    folder = root / "launcher" / "jobs" / job
    req = read_json(folder / "request.json")
    status, snapshot, digest = verify_launcher(folder, req, pin)
    check(not status["conflict"] and status["rc"] == 0 and req["stage"] == "train_replay"
          and req["cmd"][-3:] == ["-m", "train_replay", job] and req["cwd"] == str(reg.HERE),
          "unsuccessful or unrelated replay launch")
    for name in ("gpu_run.py", "train_replay.py", "curve_metrics.py", "analysis4096/sources.py"):
        rel = (reg.EXPERIMENT / name).as_posix()
        check(sha_file(folder / "code" / rel) == snapshot[rel] == sha_file(reg.HERE / name),
              "replay source changed")
    last = last_line(folder)
    path = folder / "scores" / "receipt.json"
    receipt = read_json(path, last["receipt_sha256"])
    check(last["count"] == COUNT == len(receipt["records"]) and receipt["schema"] == replay.REPLAY
          and receipt["job"] == job
          and receipt["data"] == replay.DATA and receipt["final"] == replay.FINAL
          and receipt["gpu"] == req["device"] and receipt["source"] == sha_file(Path(replay.__file__)),
          "unexpected replay source or measured epochs")
    return folder, req, status, digest, path, receipt


def calculate(train, chain, scores, records):
    path = reg.HERE / "results"
    jobs = path / "s0-registry/jobs.csv"
    curves = read_json(path / "curves/evidence.json", CURVES)
    table = path / "curves/measured.csv"
    check(sha_file(jobs) == JOBS and sha_file(table) == curves["table"]
          and sha_file(Path(cm.__file__)) == curves["code"], "published training evidence changed")
    reference = cm.index(table, "head", "epoch")
    check(len(reference) == COUNT, "wrong number of validation checkpoints")
    with jobs.open(encoding="utf-8", newline="") as stream:
        parents = [row for row in csv.DictReader(stream) if row["fit_run_sha256"] and row["status"] == "passed"]
    target = train.coverage.numpy() > 0
    vis = np.asarray(train.visibility)
    result, links = [], []
    for (head, block, item), record in zip(replay.checkpoints(train, chain), records, strict=True):
        origin = replay.identity(head, block, item)
        d = record["train_logits_sha256"]
        check(is_digest(d) and record == dict(origin, train_logits_sha256=d), "checkpoint provenance mismatch")
        epoch = origin["epoch"]
        dev = reference[head, str(epoch)]
        check(dev["logits_sha256"] == origin["design_logits_sha256"]
              and dev["summary_sha256"] == origin["summary_sha256"]
              and float(dev["train_bce"]) == item["train_loss"]
              and float(dev["validation_bce"]) == item["validation"]["loss"], "validation or loss mismatch")
        matches = [row["run_id"] for row in parents if row["fit_run_sha256"] == origin["run_sha256"]
                   and row["product_sha256"] == origin["summary_sha256"] and row["arm"] == head]
        check(len(matches) == 1, "missing or ambiguous parent training job")
        if matches[0] not in links:
            links.append(matches[0])
        name = f"{head}-{epoch:03d}-{d}.f32le"
        data = np.frombuffer(read_locked(scores / name, d), dtype="<f4").reshape(target.shape)
        for metrics in score(data, target, vis):
            result.append(dict(head=head, epoch=epoch, parent=matches[0], train_logits_sha256=d,
                               design_logits_sha256=dev["logits_sha256"], online_train_bce=item["train_loss"],
                               validation_bce=item["validation"]["loss"], **metrics))
        print(head, epoch, flush=True)
    check(len(links) == 39 and len(result) == COUNT * 2, "incomplete training ancestry")
    return result, links


def run_record(folder, req, status, receipt_path, parents, proof):
    uid = req["device"]
    command = shlex.join(["env", f"S0_RUNS={folder.parent.parent}", f"CUDA_VISIBLE_DEVICES={uid}",
                          f"IVT_GPU={uid}", *req["cmd"]])
    module = (reg.EXPERIMENT / "train_replay.py").as_posix()
    files = [folder / "exit.json", receipt_path]
    record = dict(
        run_id=folder.name, experiment_id="E003", kind="evaluation", status="passed", git_commit=req["git"],
        working_tree_hash=req["source"], snapshot_uri=reg.uri(folder / "snapshot.json"),
        config_hash=sha_file(folder / "request.json"), command=f"cd {shlex.quote(req['cwd'])} && {command}",
        artifact_uri=reg.uri(folder), model_revision=proof["model_revision"],
        dataset_revision=proof["dataset_revision"],
        evaluator_revision=f"{module} sha256:{sha_file(Path(replay.__file__))}",
        hardware=f"gpu41 RTX 3090 index {req['index']} ({uid})",
        environment=reg.uri(folder / "pip.freeze"), wall_seconds=status["seconds"],
        gpu_hours=status["seconds"] / 3600, source_records=[(reg.EXPERIMENT / "TRAIN-REPLAY.md").as_posix()],
        parent_run_ids=parents, evidence=[reg.proof(p, p.read_bytes()) for p in files], metrics=[],
        acceptance=dict(stage="train-replay", arm="seed-42", exit_code=0, device_conflict=False,
                        outcome="complete", execution_milestone="small-scale-eval-done",
                        evidence_scope="local-measurement: all saved checkpoints, no model updates",
                        exact_validation_logits=COUNT, training_inputs=4096),
    )
    reg.verify_run(Path(folder.name + ".json"), record, "E003", reg.ROOT)
    return record


def summarize(home, job, pin, out):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not out.exists() and not out.is_relative_to(home)
          and not out.is_relative_to(reg.ROOT), "new external CPU staging directory required")
    torch.set_num_threads(2)
    folder, req, status, digest, receipt_path, receipt = verified(home, job, pin)
    train, _, chain, proof = replay.inputs(home)
    check(receipt["train"] == proof["training_cache_sha256"] and receipt["design"] == proof["design_cache_sha256"]
          and all(receipt["runtime"] == b.run["runtime"] for _, heads in chain for b in heads.values()),
          "replay cache or runtime changed")
    rows, links = calculate(train, chain, receipt_path.parent, receipt["records"])
    record = run_record(folder, req, status, receipt_path, links, proof)
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "train"
        stage.mkdir()
        table = stage / "metrics.csv"
        with table.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        (stage / (job + ".json")).write_bytes(canonical(record))
        evidence = dict(schema=replay.REPLAY, provenance="local-measurement", run=job, exit_sha256=digest,
                        logit_receipt=reg.uri(receipt_path), receipt_sha256=sha_file(receipt_path), count=COUNT,
                        train_cache=receipt["train"], design_cache=receipt["design"],
                        final=replay.FINAL, data=replay.DATA, epochs=list(replay.OBSERVED_EPOCHS),
                        curves_sha256=CURVES, jobs_sha256=JOBS, code_sha256=sha_file(Path(__file__)),
                        metrics_code_sha256=sha_file(Path(cm.__file__)), table_sha256=sha_file(table),
                        replay_sha256=receipt["source"], runtime=receipt["runtime"], gpu=req["device"],
                        hardware=record["hardware"], seconds=status["seconds"], peak_bytes=status["peak_bytes"],
                        numpy=np.__version__, torch=torch.__version__, training_split=replay.SPLIT,
                        zero_cut="logit > 0", validation_exact=COUNT, weight=20, seed=42)
        (stage / "evidence.json").write_bytes(canonical(evidence))
        stage.rename(out)
    print(sha_file(out / "evidence.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--exit-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(Path(os.environ["S0_RUNS"]).resolve(), args.job, args.exit_sha256, args.out.resolve())
