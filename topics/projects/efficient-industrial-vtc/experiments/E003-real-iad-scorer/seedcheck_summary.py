"""Verify E003 seed-check evidence and export the fixed-window curves and Run records on CPU."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex

import adaptive
import s0_registry as reg
import seedcheck as seed
from s0.fit4096 import PROVENANCE
from s0.geometry import MODEL_REVISION
from s0.manifest import DATASET_REVISION
from s0.metrics4096 import BUDGETS
from s0.recipe4096 import Recipe4096
from s0.records import canonical, code_fingerprint, read_json, read_locked, sha_bytes, sha_file

REFERENCE_SHA256 = "62690f5297cad24d56cd5217ebd933329ccf164fb6a1fa0f326fd623f92a475d"
SOURCE = (reg.EXPERIMENT / "SEED-CHECK.md").as_posix()
SEEDS = (42, *seed.SEEDS)
COMMON_RUN = ("train", "design", "runtime", "training_census", "positive_weight",
              "optimization", "model_revision", "dataset_revision", "grid")


@dataclass(frozen=True)
class Arm:
    block: adaptive.Block
    gpu: str
    run_id: str
    exit_sha256: str
    replay: dict
    pip_sha256: str


def verify_launcher(folder, request, expected_exit=None):
    path = folder / "exit.json"
    raw = path.read_bytes() if expected_exit is None else read_locked(path, expected_exit)
    result = json.loads(raw)
    snapshot = read_json(folder / "snapshot.json")
    reg.require(reg.RUN_ID.fullmatch(folder.name) and folder.name.split("-")[1] == reg.HOST
                and request["run_id"] == result["run_id"] == folder.name
                and type(result["rc"]) is int and type(result["conflict"]) is bool,
                f"invalid launcher identity: {folder}")
    for name in reg.LAUNCH_FILES:
        item = folder / name
        reg.require(result["files"][name] == [item.stat().st_size, sha_file(item)],
                    f"launcher digest mismatch: {item}")
    reg.require(request == read_json(folder / "request.json")
                and request["source"] == reg.digest(json.dumps(
                    snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
                and snapshot["pip.freeze"] == result["files"]["pip.freeze"][1],
                f"launcher request or snapshot changed: {folder}")
    return result, snapshot, sha_bytes(raw)


def last_line(folder):
    return json.loads((folder / "output.log").read_bytes().splitlines()[-1])


def reference(root):
    path = root / "adaptive-replication"
    final = read_json(path / "final.json", REFERENCE_SHA256)
    reg.require(final["schema"] == adaptive.SCHEMA and final["epoch"] == seed.EPOCHS
                and final["gate"]["stop"] and final["next_epoch"] is None
                and set(final["heads"]) == set(seed.HEADS), "expected the locked seed-42 repeat")
    arms = {}
    for head in seed.HEADS:
        info = final["heads"][head]
        directory = path / "fit" / "epoch-020" / head
        block = adaptive.collect(directory, seed.EPOCHS, None, recipe=Recipe4096(),
                                 code=code_fingerprint(), pinned_summary=info["summary_sha256"])
        row = seed.winner(block)
        fit = final["receipts"][head]
        fit_job = path / "launcher" / "jobs" / fit["run_id"]
        request = read_json(fit_job / "request.json")
        exit_info, snapshot, digest = verify_launcher(fit_job, request, fit["exit_sha256"])
        expected = dict(read_json(directory / "summary.json", block.summary_sha256),
                        summary_sha256=block.summary_sha256)
        selected = final["selected"][head]
        expected_selected = adaptive.selection(block, directory, row)
        reg.require(info == block.lineage | {"evidence_sha256": block.evidence_sha256}
                    and selected == expected_selected | {k: selected[k] for k in
                                                         ("replay", "replay_sha256", "replay_receipt")}
                    and request["stage"] == "fit4096" and exit_info["rc"] == 0 and not exit_info["conflict"]
                    and last_line(fit_job) == expected, f"seed-42 fit or selection mismatch: {head}")
        replay = selected["replay_receipt"]
        sidecar = path / "selected-replays" / head / "replay.json"
        check = read_json(sidecar, selected["replay_sha256"])
        replay_job = path / "launcher" / "jobs" / replay["run_id"]
        replay_request = read_json(replay_job / "request.json")
        status, _, _ = verify_launcher(replay_job, replay_request, replay["exit_sha256"])
        reg.require(selected["replay"] == str(sidecar) and check["gpu_uuid"] == replay_request["device"]
                    == request["device"] and status["rc"] == 0 and not status["conflict"]
                    and replay_request["stage"] == "adaptive"
                    and last_line(replay_job) == {"sha256": selected["replay_sha256"]}
                    and all(check[k] == selected[k] for k in
                            ("epoch", "summary_sha256", "run_sha256", "model", "loss", "logits_sha256")),
                    f"seed-42 replay mismatch: {head}")
        arms[head] = Arm(block, request["device"], fit_job.name, digest, replay, snapshot["pip.freeze"])
    reg.require(judgment(arms) == final["gate"], "locked seed-42 stopping decision differs from raw curves")
    return arms


def comparison_inputs(cache, seeds):
    indices = {role: read_json(cache / role / "index.json", digest)["metadata"]
               for role, digest in seed.CACHE_DIGESTS.items()}
    identity = {role: {k: meta[k] for k in PROVENANCE if k != "sha256"}
                | {"sha256": seed.CACHE_DIGESTS[role]} for role, meta in indices.items()}
    ids = indices["train"]["ids"]
    schedules = {}
    for number in seeds:
        batches = Recipe4096(seed=number).batches(tuple(ids), smoke=False)
        schedules[number] = sha_bytes(canonical([[ids[i] for i in batch] for batch in batches]))
    reg.require(len(set(schedules.values())) == len(seeds), "seeds must produce different aligned batch orders")
    return identity, schedules, sha_bytes(canonical(indices["design"]["ids"]))


def verify_arm(arm, reference_arm, identity, schedule, design_order):
    run = arm.block.run
    recipe = Recipe4096(seed=run["recipe"]["seed"])
    reg.require(all(run[k] == reference_arm.block.run[k] for k in COMMON_RUN)
                and arm.pip_sha256 == reference_arm.pip_sha256
                and (run["train"], run["design"]) == (identity["train"], identity["design"])
                and run["schedule_sha256"] == schedule and run["runtime"]["device_type"] == "cuda"
                and sha_file(arm.block.directory / "design-order.json") == design_order
                and all(row["learning_rate"] == recipe.learning_rate(row["step"])
                        for row in arm.block.train),
                f"arm differs from the locked recipe or cohorts: {arm.block.directory}")


def judgment(arms):
    if set(arms) != set(seed.HEADS):
        return None
    adaptive.verify_group({head: arm.block for head, arm in arms.items()}, None, seed.CACHE_DIGESTS)
    history = {
        head: {"train": [row["train_loss"] for row in arm.block.train],
               "valid": {row["epoch"]: row["validation"]["loss"] for _, row in arm.block.validations}}
        for head, arm in arms.items()
    }
    gate = adaptive.training_interval(history)
    for head, arm in arms.items():
        chosen = seed.winner(arm.block)
        reg.require(gate["heads"][head]["epoch"] == chosen["epoch"]
                    and gate["heads"][head]["loss"] == chosen["validation"]["loss"],
                    f"validation BCE gate and selected evidence disagree: {head}")
    return gate


def metrics(row):
    values = row["validation"]["metrics"]
    return {"train_bce": row["train_loss"], "design_bce": row["validation"]["loss"],
            "cell_auroc": values["cell"]["auroc"], "cell_ap": values["cell"]["average_precision"],
            **{f"{name}_{k}": values["retention"][str(k)][field]
               for k in BUDGETS for name, field in (
                   ("recall", "macro_defect_cell_recall"), ("hit", "macro_hit_rate"),
                   ("visible_n", "visible_n"), ("categories", "effective_categories"),
               )}}


def rows_for_arm(number, head, arm, baseline, gate):
    chosen = seed.winner(arm.block)
    end = arm.block.validations[-1][1]
    values = metrics(chosen)
    prior = metrics(seed.winner(baseline.block))
    section = {
        "seed": number, "head": head, "run_id": arm.run_id, "gpu_uuid": arm.gpu,
        "matches_reference_gpu": arm.gpu == baseline.gpu, "selected_epoch": chosen["epoch"],
        "selected_epoch_delta_vs_seed42": chosen["epoch"] - seed.winner(baseline.block)["epoch"],
        **{f"selected_{k}": v for k, v in values.items()},
        **{f"epoch20_{k}": v for k, v in metrics(end).items()},
        **{f"selected_{k}_delta_vs_seed42": values[k] - prior[k]
           for k in ("design_bce", "recall_72", "recall_192")},
        "epoch20_stop": gate["stop"] if gate else None,
        "head_confirmed": gate["heads"][head]["confirmed"] if gate else None,
        "head_reason": gate["heads"][head]["reason"] if gate else None,
        "checks_since_minimum": gate["heads"][head]["stale"] if gate else None,
        "historical_median": gate["heads"][head]["historical_median"] if gate else None,
        "epoch11_to15_median": gate["heads"][head]["previous_median"] if gate else None,
        "epoch16_to20_median": gate["heads"][head]["latest_median"] if gate else None,
        "epoch16_to20_train_drop": gate["heads"][head]["relative_drop"] if gate else None,
        "interval_if_continued": gate["interval"] if gate and not gate["stop"] else None,
    }
    curve = [
        {"seed": number, "head": head, "run_id": arm.run_id, "epoch": row["epoch"], "step": row["step"],
         "learning_rate": row["learning_rate"], "selected": row["epoch"] == chosen["epoch"], **metrics(row),
         "checkpoint_sha256": row["model"]["sha256"], "logits_sha256": row["validation"]["logits_sha256"]}
        for _, row in arm.block.validations
    ]
    return section, curve


def verified_result(root, folder, args, request, snapshot, digest):
    directory = seed.arm_directory(root, args.seed, args.kind)
    item = last_line(folder)
    result = read_json(directory / "seed-receipt.json", item["receipt_sha256"])
    block = adaptive.collect(directory, seed.EPOCHS, None, recipe=Recipe4096(seed=args.seed),
                             code=code_fingerprint(), pinned_summary=result["selected"]["summary_sha256"])
    identity = read_json(root / "inputs" / f"seed-{args.seed}-{args.kind}.json")
    reg.require(item == {"seed": args.seed, "head": args.kind, "receipt_sha256": item["receipt_sha256"]}
                and result == seed.receipt(block, args.seed, request["device"]) and args.kind == block.run["head"]
                and identity["schema"] == seed.SCHEMA and identity["gpu_uuid"] == request["device"]
                and identity["cache"] == str(args.cache) and identity["cache_digests"] == seed.CACHE_DIGESTS
                and (identity["seed"], identity["head"]) == (args.seed, args.kind)
                and identity["fit_sha256"] == block.run["code_sha256"],
                f"fit, seed selection, or same-device replay mismatch: {directory}")
    captured = folder / "code" / reg.EXPERIMENT / "s0"
    fit_code = sha_bytes(canonical({path.name: sha_file(path) for path in sorted(captured.glob("*.py"))}))
    reg.require(fit_code == block.run["code_sha256"], f"captured training source differs: {directory}")
    for name, key in (("seedcheck.py", "worker_sha256"), ("adaptive.py", "adaptive_sha256"),
                      ("valgate.py", "gate_sha256")):
        rel = (reg.EXPERIMENT / name).as_posix()
        reg.require(snapshot[rel] == identity[key] == sha_file(folder / "code" / rel)
                    == sha_file(seed.HERE / name), f"source snapshot differs: {name}")
    replay = {"uri": reg.uri(directory / "seed-receipt.json"), **item}
    return Arm(block, request["device"], folder.name, digest, replay, snapshot["pip.freeze"])


def run_record(folder, args, request, status, snapshot, parents, arm):
    arm_name = f"seed-{args.seed}-{args.kind}"
    files = [folder / "exit.json"]
    observations = []
    if arm:
        files += [arm.block.directory / name for name in ("summary.json", "seed-receipt.json")]
        for prefix, row in (("selected", seed.winner(arm.block)), ("epoch20", arm.block.validations[-1][1])):
            for key, val in metrics(row).items():
                observations.append({"task": "real-iad-s0-seed-sensitivity", "arm": arm_name,
                                     "split": "train" if key == "train_bce" else "design",
                                     "name": f"{prefix}_{key}", "value": val,
                                     "unit": "count" if key.startswith(("visible_n", "categories")) else
                                             "loss" if key.endswith("_bce") else "fraction",
                                     "source": reg.uri(arm.block.directory / "summary.json")})
    uuid = request["device"]
    evaluator = (reg.EXPERIMENT / "s0/metrics4096.py").as_posix()
    reg.require(sha_file(folder / "code" / evaluator) == snapshot[evaluator], "captured metrics source changed")
    reg.require(reg.copied_revision(folder, snapshot, "geometry.py", "MODEL_REVISION") == MODEL_REVISION
                and reg.copied_revision(folder, snapshot, "manifest.py", "DATASET_REVISION") == DATASET_REVISION,
                "captured model or dataset revision changed")
    command = shlex.join(["env", f"S0_RUNS={folder.parent.parent}", f"CUDA_VISIBLE_DEVICES={uuid}",
                         f"IVT_GPU={uuid}", *request["cmd"]])
    record = {
        "run_id": folder.name, "experiment_id": "E003", "kind": "evaluation",
        "status": "passed" if arm else "failed", "git_commit": request["git"],
        "working_tree_hash": request["source"], "snapshot_uri": reg.uri(folder / "snapshot.json"),
        "config_hash": sha_file(folder / "request.json"),
        "command": f"cd {shlex.quote(request['cwd'])} && {command}", "artifact_uri": reg.uri(folder),
        "model_revision": MODEL_REVISION, "dataset_revision": DATASET_REVISION,
        "evaluator_revision": f"{evaluator} sha256:{snapshot[evaluator]}",
        "hardware": f"gpu41 RTX 3090 index {request['index']} ({uuid})",
        "environment": reg.uri(folder / "pip.freeze"), "wall_seconds": status["seconds"],
        "gpu_hours": status["seconds"] / 3600, "source_records": [SOURCE], "parent_run_ids": parents,
        "evidence": [reg.proof(path, path.read_bytes()) for path in files], "metrics": observations,
        "acceptance": {"stage": "seed-sensitivity", "arm": arm_name, "seed": args.seed, "head": args.kind,
                       "exit_code": status["rc"], "device_conflict": status["conflict"],
                       "outcome": "complete" if arm else "device-conflict" if status["conflict"] else "nonzero-exit",
                       "execution_milestone": "small-scale-eval-done" if arm else None,
                       "evidence_scope": "local-measurement: 20-epoch Real-IAD design seed sensitivity"},
    }
    reg.verify_run(Path(folder.name + ".json"), record, "E003", reg.ROOT)
    return record


def scan(root):
    paths = root / "launcher" / "jobs"
    with (seed.HERE / "results/s0-registry/jobs.csv").open() as stream:
        by_digest = {r["product_sha256"]: r["run_id"] for r in csv.DictReader(stream)
                     if r["status"] == "passed" and r["stage"] in {"train-cache", "design-cache"}}
    cache_parents = [by_digest[seed.CACHE_DIGESTS[role]] for role in ("train", "design")]
    parser = seed.options(argparse.ArgumentParser(allow_abbrev=False))
    attempts, records, arms, previous = [], [], {number: {} for number in seed.SEEDS}, {}
    requests = [(path.parent, read_json(path)) for path in paths.glob("*/request.json")]
    for folder, request in sorted(requests, key=lambda pair: (pair[1]["start"], pair[0].name)):
        command = request["cmd"]
        index = command.index("-m") + 1
        reg.require(request["stage"] == "seedcheck" and command[index] == "seedcheck"
                    and request["run_id"] == folder.name and request["cwd"] == str(seed.HERE),
                    f"unexpected seed-check launcher: {folder}")
        args = parser.parse_args(command[index + 1:])
        seed.check_layout(paths.parent, args.cache, args.train_sha256, args.design_sha256)
        attempt = {"seed": args.seed, "head": args.kind, "run_id": folder.name,
                   "gpu_uuid": request["device"], "launcher": reg.uri(folder), "status": "incomplete"}
        attempts.append(attempt)
        exit_path = folder / "exit.json"
        if not exit_path.is_file() or not exit_path.read_bytes().endswith(b"\n"):
            continue
        status, snapshot, digest = verify_launcher(folder, request)
        arm = None
        if status["rc"] == 0 and not status["conflict"]:
            arm = verified_result(root, folder, args, request, snapshot, digest)
            former = arms[args.seed].get(args.kind)
            reg.require(former is None or former.replay == arm.replay, "conflicting successful attempts")
            arms[args.seed][args.kind] = arm
        key = (args.seed, args.kind)
        parents = [*cache_parents]
        if args.resume and key in previous:
            parents.append(previous[key])
        record = run_record(folder, args, request, status, snapshot, parents, arm)
        previous[key] = folder.name
        records.append(record)
        attempt.update(status=record["status"], exit_sha256=digest, rc=status["rc"], conflict=status["conflict"])
    return arms, attempts, records


def summarize(root, out):
    refs = reference(root.parent)
    arms, attempts, records = scan(root)
    arms[42] = refs
    identity, schedules, design_order = comparison_inputs(root.parent / "cache", SEEDS)
    gates, heads, epochs, evidence = {}, [], [], {}
    for number in SEEDS:
        gate = gates[str(number)] = judgment(arms[number])
        for head in seed.HEADS:
            if head not in arms[number]:
                continue
            arm = arms[number][head]
            verify_arm(arm, refs[head], identity, schedules[number], design_order)
            row, curve = rows_for_arm(number, head, arm, refs[head], gate)
            heads.append(row)
            epochs.extend(curve)
            evidence[f"{number}/{head}"] = {
                "fit": {**arm.block.lineage, "schedule_sha256": schedules[number]},
                "gpu_uuid": arm.gpu, "run_id": arm.run_id, "exit_sha256": arm.exit_sha256,
                "pip_sha256": arm.pip_sha256, "replay": arm.replay,
            }
    devices = sorted({arm.gpu for number in seed.SEEDS for arm in arms[number].values()})
    reference_devices = sorted({arm.gpu for arm in refs.values()})
    dest = out / "results/seed-sensitivity"
    dest.mkdir(parents=True)
    reg.csv_write(dest / "heads.csv", heads[0].keys(), heads)
    reg.csv_write(dest / "epochs.csv", epochs[0].keys(), epochs)
    summary = {
        "schema": seed.SCHEMA, "epoch": seed.EPOCHS, "scope": "local-measurement: frozen train and design",
        "complete": all(gate is not None for gate in gates.values()), "gates": gates,
        "attempts": attempts, "arms": evidence, "reference_final_sha256": REFERENCE_SHA256,
        "cache": identity, "design_order_sha256": design_order, "runtime": refs[seed.HEADS[0]].block.run["runtime"],
        "worker_sha256": sha_file(seed.HERE / "seedcheck.py"), "summary_sha256": sha_file(Path(__file__)),
        "adaptive_sha256": sha_file(seed.HERE / "adaptive.py"), "gate_sha256": sha_file(seed.HERE / "valgate.py"),
        "heads_sha256": sha_file(dest / "heads.csv"), "epochs_sha256": sha_file(dest / "epochs.csv"),
        "supplemental_gpu_uuids": devices, "reference_gpu_uuids": reference_devices,
    }
    summary_sha = adaptive.publish(dest / "evidence.json", summary)
    runs = out / "results/runs"
    runs.mkdir()
    paths = []
    for record in records:
        path = runs / (record["run_id"] + ".json")
        adaptive.publish(path, record)
        paths.append(path.relative_to(out).as_posix())
    (out / "install-runs.txt").write_text("".join(path + "\n" for path in paths))
    return {"complete": summary["complete"], "epochs": len(epochs), "evidence_sha256": summary_sha,
            "epoch20_stop": {number: gate["stop"] if gate else None for number, gate in gates.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    home = Path(os.environ["S0_RUNS"]).resolve()
    root = home / seed.DIRECTORY
    seed.check_layout(root / "launcher", home / "cache", seed.CACHE_DIGESTS["train"], seed.CACHE_DIGESTS["design"])
    out = args.out.resolve()
    reg.require(not out.exists() and not out.is_relative_to(home) and not out.is_relative_to(reg.ROOT),
                "choose a new external staging path")
    print(canonical(summarize(root, out)).decode(), end="")


if __name__ == "__main__":
    main()
