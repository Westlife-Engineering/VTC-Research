"""Export completed S0 launcher receipts for the repository's Run registry."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from graphlib import TopologicalSorter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
EXPERIMENT = HERE.relative_to(ROOT)
sys.path.insert(0, str(ROOT / "tools"))
from repository import RUN_ID, SHA256, run_records, verify_run

HOST = "gpu41"
HEADS = ("pointwise", "local", "global")
ROLES = ("smoke", "train", "design")
VALIDATION_SCHEMA = "real-iad-s0-validation-v2"
REPLAY_SCHEMA = "real-iad-s0-validation-replay-v2"
LAUNCH_FILES = ("request.json", "snapshot.json", "output.log", "monitor.csv", "pip.freeze", "tracked.diff")
EXCLUDED_PATH = re.compile(r"held[-_]?out|hold[-_]?out|calibration|sealed", re.I)
CHUNK = re.compile(r"^chunk (\d+) \S+ ([0-9a-f]{64}) ", re.M)
SUPPLY = re.compile(r"^supplied (\d+) ([0-9a-f]{64}) ", re.M)

JOB_COLUMNS = (
    "run_id", "stage", "arm", "status", "exit_code", "outcome", "device_conflict",
    "gpu_index", "wall_seconds", "peak_device_bytes", "parent_run_ids", "job_uri", "request_sha256",
    "log_sha256", "product_uri", "product_sha256", "fit_run_sha256", "state_sha256",
    "source_sha256", "split_sha256", "host_sha256", "smoke_index_sha256", "train_index_sha256",
    "design_index_sha256", "schedule_sha256",
    "cache_rows", "last_cache_prefix_rows", "reused_cache_rows", "cache_partitions_published",
    "train_views", "design_views", "parameters", "start_step", "last_step", "last_epoch",
    "first_batch_loss", "last_batch_loss", "max_preclip_gradient_norm", "last_epoch_train_loss",
    "selection_score", "recall_72", "recall_192", "cell_auroc", "cell_ap",
    "endpoint_model_sha256", "endpoint_logits_sha256", "primary_best_epoch",
    "best_epoch", "best_selection_score", "best_model_sha256", "best_model_uri",
    "replay_epoch", "legacy_decision_sha256",
)
DECISION_COLUMNS = (
    "epoch", "extend", "next_epoch", "relative_threshold", "arm", "run_id",
    "loss_before", "loss_after", "relative_drop", "trigger", "decision_uri", "decision_sha256",
    "control_audit_uri", "control_audit_sha256", "expanded_trigger", "reduced_lr_trigger",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def uri(path):
    return f"ssh://{HOST}{path.as_posix()}"


def proof(path, payload):
    return dict(uri=uri(path), sha256=digest(payload), size_bytes=len(payload),
                retention="key", state="available")


def require(condition, detail):
    if not condition:
        raise ValueError(str(detail))


def json_object(payload, path):
    value = json.loads(payload)
    require(isinstance(value, dict), f"{path}: expected JSON object")
    return value


def read_locked(path, expected):
    require(not path.is_symlink(), f"{path}: unexpected artifact symlink")
    payload = path.read_bytes()
    item = proof(path, payload)
    require(item["sha256"] == expected, f"{path}: SHA-256 differs from recorded receipt")
    return json_object(payload, path), item


def bounded(home, argument):
    path = Path(argument)
    require(path.is_absolute() and not EXCLUDED_PATH.search(path.relative_to(home).as_posix()),
            f"not an S0 artifact path: {path}")
    resolved = path.resolve()
    require(resolved == path and resolved.is_relative_to(home), f"not an S0 artifact path: {path}")
    return path


def parse_options(stage, command):
    options = argparse.ArgumentParser(add_help=False, exit_on_error=False, allow_abbrev=False)
    require(stage in {"fit4096", "extract4096", "supply", "validation"} and "-m" in command,
            f"unrecognized S0 launcher stage: {stage}")
    module = command.index("-m") + 1
    expected = {"supply": "supply", "validation": "valgate"}.get(stage, f"s0.{stage}")
    require(module < len(command) and command[module] == expected, f"unexpected launcher module: {command}")
    arguments = command[module + 1:]
    if stage == "validation":
        require(arguments[:1] == ["replay"], f"unexpected validation command: {command}")
        options.add_argument("--end", required=True, type=int)
        options.add_argument("--decision-sha256", required=True)
        values, unknown = options.parse_known_args(arguments[1:])
        require(not unknown and values.end >= 20 and values.end % 10 == 0
                and SHA256.fullmatch(values.decision_sha256), f"invalid validation command: {command}")
        return values

    options.add_argument("--cache", required=True, type=Path)
    options.add_argument("--resume", action="store_true")
    if stage == "fit4096":
        options.add_argument("--out", required=True, type=Path)
        options.add_argument("--kind", choices=HEADS, required=True)
        options.add_argument("--train-sha256", required=True)
        options.add_argument("--design-sha256")
        options.add_argument("--extend-from", type=Path)
        options.add_argument("--parent-summary-sha256")
        options.add_argument("--smoke", action="store_true")
        options.add_argument("--expanded", action="store_true")
        options.add_argument("--batch-size", type=int, default=16)
        options.add_argument("--peak-lr", type=float, default=5e-4)
        options.add_argument("--adjustment-reason")
        options.add_argument("--stop-at", type=int)
    else:
        options.add_argument("--source-sha256", required=True)
        options.add_argument("--split-sha256", required=True)
        options.add_argument("--smoke-sha256")
        if stage == "extract4096":
            options.add_argument("--role", choices=ROLES, required=True)
        else:
            options.add_argument("--left", type=int, required=True)
            options.add_argument("--right", type=int, required=True)

    values, unknown = options.parse_known_args(arguments)
    require(not unknown, f"unknown {stage} options: {unknown}")
    for key, value in vars(values).items():
        if key.endswith("_sha256") and value is not None:
            require(SHA256.fullmatch(value), f"{stage}: invalid {key}")
    return values


def copied_revision(job, snapshot, name, symbol):
    rel = (EXPERIMENT / "s0" / name).as_posix()
    path = job / "code" / rel
    data = path.read_bytes()
    require(digest(data) == snapshot[rel], f"{path}: captured source hash mismatch")
    match = re.search(rf'^\s*{symbol}\s*=\s*"([a-f0-9]{{40}})"\s*$', data.decode(), re.M)
    require(match, f"{path}: missing {symbol}")
    return match[1]


@dataclass
class Job:
    record: dict
    row: dict
    predecessor: tuple[Path, str | None] | None
    resume_target: Path | None
    cache_target: Path | None
    parts: dict[int, str]
    train_losses: list[float]
    schedule: str | None = None
    fit_code: str | None = None
    validation_receipt: dict | None = None


def fit_result(home, opts, receipt, row, evidence, model, dataset):
    folder = bounded(home, opts.out)
    run_path = folder / "run.json"
    plan, run_proof = read_locked(run_path, receipt["run_sha256"])
    train, design = plan["train"], plan["design"]
    require(
        (plan["head"], plan["model_revision"], plan["dataset_revision"]) == (opts.kind, model, dataset)
        and train["sha256"] == opts.train_sha256 and (design and design["sha256"]) == opts.design_sha256
        and bool(plan["parent"]) == bool(opts.parent_summary_sha256)
        and (not plan["parent"] or (plan["parent"]["directory"], plan["parent"]["summary_sha256"])
             == (str(opts.extend_from), opts.parent_summary_sha256)),
        f"{run_path}: resolved fit differs from launch",
    )
    row.update(product_uri=run_proof["uri"], product_sha256=run_proof["sha256"],
               fit_run_sha256=receipt["run_sha256"], state_sha256=receipt["state_sha256"],
               source_sha256=train["source_sha256"], split_sha256=train["split_sha256"],
               host_sha256=train["host_sha256"], schedule_sha256=plan["schedule_sha256"],
               train_views=plan["training_census"]["views"], parameters=plan["parameters"],
               start_step=plan["start_step"])
    if design is not None:
        row["design_views"] = plan["recipe"]["design_views"]
    if receipt["outcome"] == "paused":
        require(receipt["step"] == opts.stop_at and receipt["step"] < plan["final_step"], folder)
        row["last_step"] = receipt["step"]
        evidence.append(run_proof)
        return [], plan
    path = folder / "summary.json"
    summary_sha = receipt["summary_sha256"]
    summary, item = read_locked(path, summary_sha)
    require((summary | {"summary_sha256": summary_sha}) == receipt
            and summary["final_step"] == plan["final_step"]
            and summary["schedule_sha256"] == plan["schedule_sha256"], f"{path}: fit summary differs")
    evidence.append(item)
    row.update(product_uri=item["uri"], product_sha256=summary_sha, last_step=summary["final_step"],
               first_batch_loss=summary["first_loss"], last_batch_loss=summary["last_loss"],
               max_preclip_gradient_norm=summary["max_preclip_gradient_norm"])
    if design is None:
        require(opts.smoke and not summary["epochs"], f"{path}: invalid smoke fit")
        return [], plan

    end = summary["epochs"][-1]
    validation = end["validation"]
    values = validation["metrics"]
    epoch = end["epoch"]
    require(epoch == summary["last"] and summary["replayed_epochs"][str(epoch)] == validation["logits_sha256"],
            f"{path}: endpoint replay missing or inconsistent")
    if "extended_best" in summary:
        best = summary["extended_best"]
        primary_epoch = summary["primary_best"]["epoch"]
        best_folder = bounded(home, best["directory"])
    else:
        primary_epoch = summary["best"]
        selected = next(item for item in summary["epochs"] if item["epoch"] == primary_epoch)
        best = dict(epoch=primary_epoch, model=selected["model"],
                    selection_score=selected["validation"]["metrics"]["selection_score"])
        best_folder = folder
    best_path = bounded(home, best_folder / best["model"]["file"])
    row.update(last_epoch=epoch, last_epoch_train_loss=end["train_loss"],
               selection_score=values["selection_score"], cell_auroc=values["cell"]["auroc"],
               cell_ap=values["cell"]["average_precision"],
               recall_72=values["retention"]["72"]["macro_defect_cell_recall"],
               recall_192=values["retention"]["192"]["macro_defect_cell_recall"],
               endpoint_model_sha256=end["model"]["sha256"], endpoint_logits_sha256=validation["logits_sha256"],
               primary_best_epoch=primary_epoch, best_epoch=best["epoch"],
               best_selection_score=best["selection_score"], best_model_sha256=best["model"]["sha256"],
               best_model_uri=uri(best_path))
    return [item["train_loss"] for item in summary["train_epochs"][-10:]], plan


def launcher(home, folder, exit_payload):
    exit_path = folder / "exit.json"
    result = json_object(exit_payload, exit_path)
    payloads = {name: (folder / name).read_bytes() for name in LAUNCH_FILES}
    for name, payload in payloads.items():
        require(result["files"][name] == [len(payload), digest(payload)], f"{folder / name}: exit digest mismatch")
    request = json_object(payloads["request.json"], folder / "request.json")
    snapshot = json_object(payloads["snapshot.json"], folder / "snapshot.json")
    encoding = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    run_id = folder.name
    require(request["source"] == digest(encoding) and snapshot["pip.freeze"] == digest(payloads["pip.freeze"])
            and request["run_id"] == result["run_id"] == run_id
            and run_id.split("-")[1] == HOST and type(result["rc"]) is int
            and type(result["conflict"]) is bool, f"{folder}: invalid launcher identity")
    stage = request["stage"]
    opts = parse_options(stage, request["cmd"])
    cache = bounded(home, opts.cache) if stage != "validation" else None
    out = bounded(home, opts.out) if stage == "fit4096" else None
    previous = None
    losses, parts, plan, replay = [], {}, {}, None
    device = request["device"]
    model = copied_revision(folder, snapshot, "geometry.py", "MODEL_REVISION")
    dataset = copied_revision(folder, snapshot, "manifest.py", "DATASET_REVISION")
    exit_code = result["rc"]
    log = payloads["output.log"].decode(errors="replace")
    receipt = json_object(log.splitlines()[-1], folder / "output.log") if exit_code == 0 else {}
    status = "passed" if exit_code == 0 else "failed"
    outcome = "complete" if exit_code == 0 else ("device-conflict" if result["conflict"] else "nonzero-exit")
    evidence = [proof(exit_path, exit_payload)]
    row = dict(run_id=run_id, status=status, exit_code=exit_code, outcome=outcome,
               device_conflict=result["conflict"], gpu_index=request["index"], wall_seconds=result["seconds"],
               peak_device_bytes=result["peak_bytes"], job_uri=uri(folder),
               request_sha256=digest(payloads["request.json"]), log_sha256=digest(payloads["output.log"]))
    if stage == "validation":
        target, evaluator = None, "valgate.py"
        row.update(stage="validation-replay", arm="all", replay_epoch=opts.end,
                   legacy_decision_sha256=opts.decision_sha256)
        if exit_code == 0:
            require(receipt.get("schema") == REPLAY_SCHEMA and receipt.get("epoch") == opts.end
                    and receipt.get("legacy_sha256") == opts.decision_sha256
                    and isinstance(receipt.get("heads"), dict) and set(receipt["heads"]) == set(HEADS),
                    f"{folder}: validation replay receipt differs from launch")
            replay = receipt
            item = proof(folder / "output.log", payloads["output.log"])
            evidence.append(item)
            row.update(product_uri=item["uri"], product_sha256=item["sha256"])
    elif stage == "fit4096":
        phase = ("smoke-fit" if opts.smoke else "extension-fit" if opts.extend_from else
                 "control-fit" if opts.adjustment_reason else "main-fit")
        row.update(stage=phase, arm=opts.kind, train_index_sha256=opts.train_sha256,
                   design_index_sha256=opts.design_sha256)
        if opts.extend_from:
            previous = bounded(home, opts.extend_from), opts.parent_summary_sha256
        if receipt:
            require(receipt["outcome"] in {"passed", "paused"}, f"{folder}: unexpected fit outcome")
            losses, plan = fit_result(home, opts, receipt, row, evidence, model, dataset)
            if receipt["outcome"] == "paused":
                status = row["status"] = "incomplete"
                row["outcome"] = "planned-pause"
        target = out
        evaluator = "s0/fit4096.py" if opts.smoke else "s0/metrics4096.py"
    else:
        row.update(source_sha256=opts.source_sha256, split_sha256=opts.split_sha256,
                   smoke_index_sha256=opts.smoke_sha256)
        if stage == "extract4096":
            target = bounded(home, cache / opts.role)
            row.update(stage=f"{opts.role}-cache", arm=opts.role)
            evaluator = "s0/extract4096.py"
            chunks = [(int(offset), sha) for offset, sha in CHUNK.findall(log)]
            if chunks:
                row["last_cache_prefix_rows"] = chunks[-1][0]
            if receipt:
                path = target / "index.json"
                index, item = read_locked(path, receipt["sha256"])
                meta = index["metadata"]
                require((meta["role"], meta["model"], meta["dataset"], meta["source_sha256"], meta["split_sha256"])
                        == (opts.role, model, dataset, opts.source_sha256, opts.split_sha256)
                        and meta["host_sha256"] == receipt["host_sha256"] and receipt["role"] == opts.role,
                        f"{path}: cache identity differs")
                evidence.append(item)
                parts = {part["start"]: part["sha256"] for part in index["parts"]}
                row.update(cache_rows=len(meta["ids"]), reused_cache_rows=receipt["restored"],
                           host_sha256=meta["host_sha256"],
                           product_uri=item["uri"], product_sha256=item["sha256"])
        else:
            target = bounded(home, cache / "train")
            row.update(stage="supply-cache", arm=f"{opts.left}:{opts.right}")
            evaluator = "supply.py"
            parts = {int(offset): sha for offset, sha in SUPPLY.findall(log)}
            if receipt:
                require(list(parts) == receipt["published"], f"{folder}: supply receipts differ")
                row["host_sha256"] = receipt["host_sha256"]
            row["cache_partitions_published"] = len(parts)

    milestone = None
    if status == "passed" and row["stage"] == "smoke-fit":
        milestone = "smoke-passed"
    if status == "passed" and row.get("last_epoch") is not None:
        milestone = "small-scale-eval-done"
    evaluator_path = (EXPERIMENT / evaluator).as_posix()
    code_digest = snapshot[evaluator_path]
    require(code_digest == digest((folder / "code" / evaluator_path).read_bytes()),
            f"{folder}: captured evaluator hash mismatch")
    cmd = shlex.join(["env", f"CUDA_VISIBLE_DEVICES={device}", f"IVT_GPU={device}", *request["cmd"]])
    record = dict(
        run_id=run_id, experiment_id="E003", status=status,
        kind={"fit4096": "evaluation", "validation": "replay"}.get(stage, "inference"),
        git_commit=request["git"], working_tree_hash=request["source"],
        snapshot_uri=uri(folder / "snapshot.json"), config_hash=row["request_sha256"],
        command=f"cd {shlex.quote(request['cwd'])} && {cmd}", artifact_uri=uri(folder),
        model_revision=model, dataset_revision=dataset,
        evaluator_revision=f"{evaluator_path} sha256:{code_digest}",
        hardware=f"{HOST} RTX 3090 index {request['index']} ({device})", environment=uri(folder / "pip.freeze"),
        wall_seconds=result["seconds"], gpu_hours=result["seconds"] / 3600,
        source_records=[(EXPERIMENT / "S0-LOCK.md").as_posix()], evidence=evidence, metrics=[],
        acceptance=dict(stage=row["stage"], arm=row["arm"], exit_code=exit_code, outcome=row["outcome"],
                        device_conflict=result["conflict"], evidence_scope="local-measurement: S0 learning/development",
                        execution_milestone=milestone),
    )
    for name, split, unit in (
        ("cache_rows", row["arm"], "count"), ("last_step", "smoke", "count"),
        ("selection_score", "design", "fraction"),
    ):
        if name in row and (name != "last_step" or row["stage"] == "smoke-fit"):
            record["metrics"].append(dict(task="real-iad-s0", arm=row["arm"], split=split, name=name,
                                          value=row[name], unit=unit,
                                          source=uri(folder / "output.log")))
    resume_target = target if getattr(opts, "resume", False) else None
    return Job(record, row, previous, resume_target, target, parts, losses,
               plan.get("schedule_sha256"), plan.get("code_sha256"), replay)


def scan(home):
    jobs, pending = [], []
    directory = bounded(home, home / "jobs")
    for folder in sorted(directory.iterdir()):
        if not RUN_ID.fullmatch(folder.name) or not folder.is_dir():
            continue
        path = bounded(home, folder) / "exit.json"
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            pending.append(folder.name)
            continue
        # The GPU launcher writes exit.json directly and closes it after its final newline.
        if not payload.endswith(b"\n"):
            pending.append(folder.name)
            continue
        jobs.append(launcher(home, folder, payload))
    return jobs, pending


def link(jobs):
    by_fit, by_cache, prior = {}, {}, {}
    for item in jobs:
        row = item.row
        if row["status"] != "passed":
            continue
        sha = row.get("product_sha256")
        if row.get("cache_rows") is not None:
            by_cache.setdefault(sha, item)
        if row.get("fit_run_sha256"):
            by_fit.setdefault((item.cache_target, sha), item)
    supplies = [item for item in jobs if item.row["stage"] == "supply-cache" and item.parts]
    for job in jobs:
        row = job.row
        parents = []
        for key in ("smoke_index_sha256", "train_index_sha256", "design_index_sha256"):
            if row.get(key) in by_cache:
                parents.append(by_cache[row[key]].row["run_id"])
        if job.predecessor is not None:
            earlier = by_fit.get(job.predecessor)
            if earlier is not None:
                parents.append(earlier.row["run_id"])
            elif row["status"] == "passed":
                raise ValueError(f"{row['run_id']}: completed predecessor was not found")
        if job.resume_target is not None and job.resume_target in prior:
            parents.append(prior[job.resume_target].row["run_id"])
        if row.get("cache_rows") and row["stage"] == "train-cache":
            for item in supplies:
                if item.cache_target == job.cache_target and item.parts.items() <= job.parts.items():
                    parents.append(item.row["run_id"])
        if job.cache_target is not None and row["stage"] != "supply-cache":
            prior[job.cache_target] = job
        job.record["parent_run_ids"] = list(dict.fromkeys(parents))
        row["parent_run_ids"] = " ".join(job.record["parent_run_ids"])


def decisions(home, jobs):
    candidates = {}
    for item in jobs:
        if item.row.get("last_epoch") is not None:
            candidates.setdefault((item.row["product_uri"], item.row["product_sha256"]), item)
    rows, verified = [], {}
    paths = (home / "formal").glob("decision-*.json")
    for path in sorted(paths, key=lambda file: int(file.stem.removeprefix("decision-"))):
        payload = path.read_bytes()
        decision = json_object(payload, path)
        epoch = decision["epoch"]
        require(path.name == f"decision-{epoch:03d}.json" and set(decision["heads"]) == set(HEADS), path)
        block, protocols = [], set()
        for head in HEADS:
            entry = decision["heads"][head]
            folder = bounded(home, entry["directory"])
            item = candidates.get((uri(folder / "summary.json"), entry["summary_sha256"]))
            if item is None:
                break  # A new decision may land immediately after this export's launcher scan.
            row = item.row
            losses = item.train_losses
            require((row["arm"], row["last_epoch"], row["fit_run_sha256"]) == (head, epoch, entry["run_sha256"])
                    and item.schedule == decision["schedule_sha256"]
                    and item.fit_code == decision["source_sha256"] and len(losses) == 10
                    and row["stage"] == ("main-fit" if epoch == 20 else "extension-fit"), path)
            protocols.add(tuple(row[key] for key in ("train_index_sha256", "design_index_sha256",
                                                     "source_sha256", "split_sha256", "host_sha256")))
            before = math.fsum(losses[:5]) / 5
            after = math.fsum(losses[5:]) / 5
            threshold = decision["relative_threshold"]
            drop = (before - after) / before if before else None
            trigger = before > 0 and after <= before * (1 - threshold)
            require((entry["before"], entry["after"], entry["relative_drop"], entry["trigger"])
                    == (before, after, drop, trigger) and threshold == 0.005, path)
            block.append(dict(epoch=epoch, extend=decision["extend"], next_epoch=decision["next_epoch"],
                              relative_threshold=threshold, arm=head, run_id=row["run_id"], loss_before=before,
                              loss_after=after, relative_drop=drop, trigger=trigger,
                              decision_uri=uri(path), decision_sha256=digest(payload)))
        if len(block) != len(HEADS):
            break
        extend = any(row["trigger"] for row in block)
        require(len(protocols) == 1 and decision["extend"] == extend
                and decision["next_epoch"] == (epoch + 10 if extend else None),
                path)
        require(epoch == (rows[-1]["next_epoch"] if rows else 20), f"{path}: decision sequence has a gap")
        audit_path = home / "controls" / f"through-{epoch}.json"
        verified[str(epoch)] = block[0]["decision_sha256"]
        if audit_path.is_file():
            audit_data = audit_path.read_bytes()
            audit = json_object(audit_data, audit_path)
            require(audit["schema"] == "real-iad-s0-control-triggers-v1" and audit["through_epoch"] == epoch
                    and audit["decisions"] == verified and audit["still_training"] == extend, audit_path)
            for key in ("expanded", "reduced_lr"):
                require(audit[key] == any(result[key] for result in audit["heads"].values()), audit_path)
            for row in block:
                result = audit["heads"][row["arm"]]
                row.update(control_audit_uri=uri(audit_path), control_audit_sha256=digest(audit_data),
                           expanded_trigger=result["expanded"], reduced_lr_trigger=result["reduced_lr"])
        rows.extend(block)
    return rows


def link_replays(jobs, controls):
    parents = {}
    for row in controls:
        key = row["epoch"], row["decision_sha256"]
        parents.setdefault(key, []).append(row["run_id"])
    for job in jobs:
        row = job.row
        if row["stage"] != "validation-replay":
            continue
        runs = parents.get((row["replay_epoch"], row["legacy_decision_sha256"]), [])
        require(runs or row["status"] == "failed", f"{row['run_id']}: replay lacks completed endpoint parents")
        job.record["parent_run_ids"] = runs
        row["parent_run_ids"] = " ".join(runs)


def final_projection(home, jobs, controls):
    formal = bounded(home, home / "formal")
    final_path = bounded(home, formal / "final.json")
    if not final_path.is_file():
        return None
    final_payload = final_path.read_bytes()
    final = json_object(final_payload, final_path)
    if "schema" not in final and "relative_threshold" in final:
        # Legacy blocks.py final.json was a copy of its own stop decision.
        return None

    require(final.get("schema") == VALIDATION_SCHEMA and final.get("extend") is False
            and "next_epoch" in final and final["next_epoch"] is None
            and controls and final.get("epoch") == controls[-1]["epoch"]
            and final.get("legacy_sha256") == controls[-1]["decision_sha256"],
            f"{final_path}: validation final differs from the last verified decision")
    epoch = final["epoch"]
    legacy_path = bounded(home, formal / f"decision-{epoch:03d}.json")
    legacy, legacy_proof = read_locked(legacy_path, final["legacy_sha256"])
    require(legacy["extend"] is True, f"{legacy_path}: expected a superseded continuation decision")

    replay = final["replay"]
    replay_job = next((job for job in jobs if job.row["run_id"] == replay["job"]), None)
    require(replay_job is not None and replay_job.validation_receipt is not None
            and not replay_job.row["device_conflict"] and replay_job.row["exit_code"] == 0
            and replay_job.record["evidence"][0]["sha256"] == replay["exit_sha256"]
            and replay_job.row["replay_epoch"] == epoch
            and replay_job.row["legacy_decision_sha256"] == legacy_proof["sha256"],
            f"{final_path}: missing or inconsistent validation replay job")
    require(isinstance(final.get("heads"), dict) and set(final["heads"]) == set(HEADS),
            f"{final_path}: expected three validation selections")
    for head in HEADS:
        require(replay_job.validation_receipt["heads"][head] == final["heads"][head]["validation_best"],
                f"{final_path}: {head} checkpoint differs from validation replay")

    from valgate import verify_final

    verify_final(formal, final, legacy)
    completed = {
        (job.row["arm"], job.row["product_uri"], job.row["product_sha256"]): job.row["run_id"]
        for job in jobs if job.row.get("last_epoch") is not None
    }
    heads = {}
    for head in HEADS:
        selected = final["heads"][head]["validation_best"]
        directory = bounded(home, selected["directory"])
        summary_path = bounded(home, directory / "summary.json")
        summary, fit_summary = read_locked(summary_path, selected["summary_sha256"])
        run_id = completed.get((head, fit_summary["uri"], fit_summary["sha256"]))
        row = next((row for row in summary["epochs"] if row["epoch"] == selected["epoch"]), None)
        require(run_id is not None and row is not None and row["model"]["sha256"] == selected["model_sha256"]
                and row["validation"]["logits_sha256"] == selected["logits_sha256"],
                f"{summary_path}: selected checkpoint lacks a matching fit receipt")
        model_path = bounded(home, directory / row["model"]["file"])
        logits_path = bounded(home, directory / row["validation"]["logits_file"])
        heads[head] = dict(
            epoch=selected["epoch"], loss=selected["loss"], fit_run_id=run_id, fit_summary=fit_summary,
            model_uri=uri(model_path), model_sha256=selected["model_sha256"],
            logits_uri=uri(logits_path), logits_sha256=selected["logits_sha256"],
        )

    projected = dict(
        schema="real-iad-s0-registry-final-v2", epoch=epoch, extend=False, next_epoch=None,
        criterion="validation-loss", source=proof(final_path, final_payload), heads=heads,
        legacy_decision=legacy_proof | dict(extend=True, next_epoch=legacy["next_epoch"],
                                           disposition="superseded"),
        replay=dict(run_id=replay["job"], exit=replay_job.record["evidence"][0],
                    output=replay_job.record["evidence"][1]),
    )
    halt_path = bounded(home, home / "logs" / f"validation-halt-{epoch}.json")
    if halt_path.is_file():
        halt_payload = halt_path.read_bytes()
        halt = json_object(halt_payload, halt_path)
        require(halt.get("event") == "pause-scheduling-only-for-val-loss-revision"
                and halt.get("endpoint") == epoch and halt.get("job") in replay_job.record["parent_run_ids"],
                f"{halt_path}: controller halt differs from verified endpoint")
        projected["controller_halt"] = proof(halt_path, halt_payload)
    return projected


def summary_md(jobs, rows, pending, known, final=None):
    counts = Counter((job.row["stage"], job.row["status"]) for job in jobs)
    stages = sorted({stage for stage, _ in counts})
    passed_smoke = {job.row["arm"] for job in jobs if job.row["stage"] == "smoke-fit" and
                    job.row["status"] == "passed"}
    milestone = ("small-scale-eval-done" if rows else
                 "smoke-passed" if passed_smoke == set(HEADS) else "not-run")
    seconds = math.fsum(job.row["wall_seconds"] for job in jobs)
    lines = [
        "# E003 · Real-IAD S0 作业证据",
        "",
        "以下为 gpu41 的 \x60local-measurement\x60。各行按 launcher 作业登记。缓存与冒烟只支持特征、"
        "形状及数值检查。主训练与续训的任务指标来自 512 张冻结设计图，范围限于训练品类。",
        "",
        f"本次读取 {len(jobs)} 条完整退出凭据，{len(known)} 条已有同 ID 登记，"
        f"{len(pending)} 个作业目录缺少完整退出凭据。"
        f"按每作业单卡墙钟折算共 {seconds / 3600:.3f} GPU·h。",
        "",
        f"共同验证里程碑为 \x60{milestone}\x60。",
        "",
        "| 阶段 | 完成 | 失败 | 部分完成 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for stage in stages:
        values = [counts[stage, status] for status in ("passed", "failed", "incomplete")]
        lines.append(f"| {stage} | {values[0]} | {values[1]} | {values[2]} |")
    lines.extend(["", "## 已核对的共同轮末决策", ""])
    if rows:
        last = rows[-1]["epoch"]
        block = [row for row in rows if row["epoch"] == last]
        if final:
            lines.append(f"按原规则复算第 {last} 轮，原判定会追加至第 {block[0]['next_epoch']} 轮。"
                         "下方保留该续训决策及原对照触发审查。")
        else:
            lines.append(f"最新共同决策在第 {last} 轮。"
                         + (f"控制器要求追加至第 {block[0]['next_epoch']} 轮。"
                            if block[0]["extend"] else "控制器记录了共同停止条件。"))
        lines.extend(["", "| 打分头 | 后五轮训练损失相对降幅 | 触发续训 |", "| --- | ---: | --- |"])
        for row in block:
            relative = row["relative_drop"]
            drop = "—" if relative is None else f"{100 * relative:.3f}%"
            triggered = "是" if row["trigger"] else "否"
            lines.append(f"| {row['arm']} | {drop} | {triggered} |")
        audited = [row for row in rows if row.get("control_audit_uri")]
        if audited:
            through = audited[-1]["epoch"]
            last_audit = [row for row in audited if row["epoch"] == through]
            expanded = "是" if any(row["expanded_trigger"] for row in last_audit) else "否"
            reduced = "是" if any(row["reduced_lr_trigger"] for row in last_audit) else "否"
            lines.extend(["", f"原控制审查覆盖至第 {through} 轮。8,192 图扩样触发为{expanded}，"
                          f"低学习率触发为{reduced}。"])
    else:
        lines.append("当前快照没有与三条已完成训练记录匹配的共同决策。")
    if final:
        lines.extend([
            "",
            "## 验证损失终止决策",
            "",
            f"三头在第 {final['epoch']} 轮均以退出码 0 完成训练，原控制器按新指令手动停止调度。"
            "两个连续验证损失窗口确认趋势后停止，训练损失仅用于判断 10／5 轮间隔。",
            "",
            "| 打分头 | 选用轮次 | 验证损失 |",
            "| --- | ---: | ---: |",
        ])
        for head in HEADS:
            row = final["heads"][head]
            lines.append(f"| {head} | {row['epoch']} | {row['loss']:.9g} |")
        lines.extend(["", "三头的重放 Run、来源训练 Run、检查点和 logits 的位置及摘要见"
                      "[终止与选模凭据](final.json)。"])
    lines.extend([
        "",
        "完整定位、摘要、各头轮末指标与历史检查点见 [作业表](jobs.csv) 和 [共同决策表](decisions.csv)。",
    ])
    if not final:
        lines.append("共同停止和 E002 交付条件见 [S0 执行约定](../../S0-LOCK.md)。")
    if pending:
        lines.extend(["", "以下作业尚无完整退出凭据", ""])
        lines.extend(f"- \x60{run_id}\x60" for run_id in pending)
    return "\n".join(lines) + "\n"


def csv_write(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export(home, staging):
    home, staging = home.resolve(), staging.resolve()
    require(not staging.is_relative_to(home) and not staging.is_relative_to(ROOT),
            "staging must be outside the checkout and source run directory")
    require(not staging.exists(), f"{staging}: staging must be new")
    jobs, pending = scan(home)
    link(jobs)
    controls = decisions(home, jobs)
    link_replays(jobs, controls)
    final = final_projection(home, jobs, controls)
    existing = {record["run_id"]: record for _, record in run_records(ROOT, HERE, "E003")}
    known, new = [], {}
    for job in jobs:
        record = job.record
        run_id = record["run_id"]
        verify_run(Path(run_id + ".json"), record, "E003", ROOT)
        if run_id in existing:
            require(record == existing[run_id], f"{run_id}: existing canonical record differs")
            known.append(run_id)
        else:
            new[run_id] = record

    graph = {run_id: record["parent_run_ids"] for run_id, record in new.items()}
    install_order = [item for item in TopologicalSorter(graph).static_order() if item in new]
    staging.mkdir()
    try:
        runs = staging / "results" / "runs"
        ledger = staging / "results" / "s0-registry"
        runs.mkdir(parents=True)
        ledger.mkdir()
        for run_id in install_order:
            path = runs / f"{run_id}.json"
            path.write_text(json.dumps(new[run_id], ensure_ascii=False, sort_keys=True, indent=2,
                                       allow_nan=False) + "\n", encoding="utf-8")
        csv_write(ledger / "jobs.csv", JOB_COLUMNS, [item.row for item in jobs])
        csv_write(ledger / "decisions.csv", DECISION_COLUMNS, controls)
        (ledger / "README.md").write_text(summary_md(jobs, controls, pending, known, final), encoding="utf-8")
        if final:
            (ledger / "final.json").write_text(json.dumps(final, ensure_ascii=False, sort_keys=True, indent=2,
                                                        allow_nan=False) + "\n", encoding="utf-8")
        (staging / "install-runs.txt").write_text(
            "".join(f"results/runs/{item}.json\n" for item in install_order), encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(staging)
        raise
    return len(new), len(known), len(pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=os.environ.get("S0_RUNS"),
                        help="gpu41 Real-IAD S0 run root (defaults to S0_RUNS)")
    parser.add_argument("--staging", type=Path, required=True, help="new directory outside the checkout and source")
    args = parser.parse_args()
    if args.source is None:
        parser.error("set S0_RUNS or pass --source")
    try:
        new, existing, pending = export(args.source, args.staging)
    except (OSError, ValueError, KeyError, argparse.ArgumentError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.staging}: {new} new, {existing} already registered, {pending} without an exit receipt")


if __name__ == "__main__":
    main()
