"""Compare the full first 20 epochs of an independent S0 rerun with the locked long run."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shlex

import torch

import adaptive as a
import s0_registry as reg
from s0.checkpoint import read_state
from s0.records import canonical, code_fingerprint, read_json, sha_file, sha_bytes
import valgate as v


def same_state(left, right):
    """Compare numerical state on CPU, excluding timings only at the call site."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_state(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same_state(x, y) for x, y in zip(left, right))
    return left == right


def paired_epoch(head, x, y):
    for key in ("epoch", "step", "learning_rate"):
        reg.require(x[key] == y[key], f"mismatched {key} in {head}")
    u, w = x["validation"], y["validation"]
    return dict(head=head, epoch=x["epoch"], step=x["step"], learning_rate=x["learning_rate"],
                initial_train=x["train_loss"], repeat_train=y["train_loss"],
                initial_val=u["loss"], repeat_val=w["loss"],
                train_equal=x["train_loss"] == y["train_loss"], val_equal=u["loss"] == w["loss"],
                metrics_equal=u["metrics"] == w["metrics"], logits_equal=u["logits_sha256"] == w["logits_sha256"],
                checkpoint_equal=x["model"]["sha256"] == y["model"]["sha256"],
                original_logits_sha256=u["logits_sha256"], repeat_logits_sha256=w["logits_sha256"],
                original_model_sha256=x["model"]["sha256"], repeat_model_sha256=y["model"]["sha256"])


def replay_record(folder, receipt, replay, parent, protocol):
    run_id = folder.name
    request = read_json(folder / "request.json")
    snapshot = read_json(folder / "snapshot.json")
    status = read_json(folder / "exit.json", receipt["exit_sha256"])
    key = (reg.EXPERIMENT / "adaptive.py").as_posix()
    code = snapshot[key]
    device = request["device"]
    encoded = json.dumps(snapshot, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    reg.require(request["source"] == sha_bytes(encoded) and code == protocol["controller_sha256"]
                and code == sha_file(folder / "code" / key)
                and snapshot["pip.freeze"] == sha_file(folder / "pip.freeze")
                and request["stage"] == "adaptive" and read_json(replay)["gpu_uuid"] == device,
                "replay launcher or source identity changed")
    cmd = shlex.join(["env", f"CUDA_VISIBLE_DEVICES={device}", f"IVT_GPU={device}", *request["cmd"]])
    return dict(run_id=run_id, experiment_id="E003", status="passed", kind="replay",
                git_commit=request["git"], working_tree_hash=request["source"],
                snapshot_uri=reg.uri(folder / "snapshot.json"), config_hash=sha_file(folder / "request.json"),
                command=f"cd {shlex.quote(request['cwd'])} && {cmd}", artifact_uri=reg.uri(folder),
                model_revision=parent["model_revision"], dataset_revision=parent["dataset_revision"],
                evaluator_revision=f"{key} sha256:{code}", parent_run_ids=[parent["run_id"]],
                hardware=f"gpu41 RTX 3090 index {request['index']} ({device})",
                environment=reg.uri(folder / "pip.freeze"), wall_seconds=status["seconds"],
                gpu_hours=status["seconds"] / 3600, source_records=parent["source_records"],
                evidence=[reg.proof(p, p.read_bytes()) for p in (folder / "exit.json", replay)], metrics=[],
                acceptance=dict(stage="adaptive-replay", arm=parent["acceptance"]["arm"], exit_code=0,
                                outcome="complete", device_conflict=False, execution_milestone=None,
                                evidence_scope="local-measurement: same-seed replication"))


def compare(home, root, original_sha, repeat_sha):
    formal = home / "formal"
    original = read_json(formal / "final.json", original_sha)
    v.verify_final(formal, original, read_json(formal / "decision-140.json", original["legacy_sha256"]))
    first = read_json(formal / "decision-020.json", original["decisions"]["20"])
    repeat = read_json(root / "final.json", repeat_sha)
    protocol = read_json(root / "protocol.json")
    reg.require(repeat["schema"] == protocol["schema"] == a.SCHEMA and repeat["epoch"] == 20
                and repeat["next_epoch"] is None and repeat["previous_decision_sha256"] is None
                and not protocol["primary"] and protocol["code_sha256"] == code_fingerprint()
                and protocol["controller_sha256"] == sha_file(Path(a.__file__))
                and protocol["gate_sha256"] == sha_file(Path(v.__file__))
                and protocol["cache"] == str(home / "cache")
                and {p.name for p in root.glob("decision-*.json")} == {"decision-020.json"}
                and {p.name for p in (root / "fit").iterdir()} == {"epoch-020"},
                "expected first-stop independent rerun from scratch")
    decision = read_json(root / "decision-020.json")
    reg.require(all(decision[k] == repeat[k] for k in repeat if k != "selected"),
                "replication decision changed")
    with (reg.HERE / "results/s0-registry/jobs.csv").open() as stream:
        cache = {r["product_sha256"]: r["run_id"] for r in csv.DictReader(stream)
                 if r["stage"] in ("train-cache", "design-cache") and r["status"] == "passed"}
    parents = [cache[protocol[role]] for role in ("train", "design")]
    worker = a.GpuWorker(0, protocol, root / "launcher")
    history, rows, evidence, records, blocks = {}, [], {}, [], {}
    for head in a.HEADS:
        old, new = first["heads"][head], repeat["heads"][head]
        pair = []
        states = []
        for path, info in ((formal / "epoch-020" / head, old), (root / "fit/epoch-020" / head, new)):
            block = a.collect(path, 20, None, recipe=a.Recipe4096(), code=protocol["code_sha256"],
                              pinned_summary=info["summary_sha256"])
            reg.require(block.run_sha256 == info["run_sha256"] and Path(info["directory"]) == path,
                        "fit does not match pinned decision")
            state, digest = read_state(path, block.run_sha256)
            reg.require(digest == block.state_sha256, "mismatched final state")
            states.append(state)
            pair.append(block)
        before, after = pair
        reg.require(before.run == after.run and after.run["head"] == head and new == dict(
            after.lineage, evidence_sha256=after.evidence_sha256), "training inputs or batch order changed")
        blocks[head] = after
        winner = repeat["selected"][head]
        e = winner["epoch"]
        reg.require(e == repeat["gate"]["heads"][head]["epoch"] and 1 <= e <= 20,
                    "replayed checkpoint was not selected by the stopping rule")
        row = after.validations[e - 1][1]
        base = a.selection(after, after.directory, row)
        reg.require(base == decision["selected"][head] and all(winner[k] == base[k] for k in base),
                    "winning checkpoint differs from selection")
        fit = worker.verify_observation(after, None, 5120, None)
        reg.require(fit == repeat["receipts"][head], "fit launch mismatch")
        directory = worker.jobs / fit["run_id"]
        record = reg.launcher(home, directory, (directory / "exit.json").read_bytes()).record
        record["parent_run_ids"] = parents
        record["acceptance"]["stage"] = "adaptive-fit"
        record["source_records"] = [(reg.EXPERIMENT / "ADAPTIVE.md").as_posix()]
        records.append(record)
        replay = root / "selected-replays" / head / "replay.json"
        check = read_json(replay, winner["replay_sha256"])
        reg.require(str(replay) == winner["replay"] and all(check[key] == winner[key] for key in
                    ("epoch", "summary_sha256", "model", "logits_sha256", "loss", "run_sha256")),
                    "winning checkpoint replay mismatch")
        proof = worker.certify("adaptive", replay.parent, dict(sha256=winner["replay_sha256"]))
        reg.require(proof == winner["replay_receipt"], "replay launch mismatch")
        records.append(replay_record(worker.jobs / proof["run_id"], proof, replay, record, protocol))
        observations = [r for _, r in after.validations]
        history[head] = dict(train=[r["train_loss"] for r in after.train],
                             valid={r["epoch"]: r["validation"]["loss"] for r in observations})
        for (_, left), right in zip(before.validations, observations, strict=True):
            rows.append(paired_epoch(head, left, right))
        x, y = states
        reg.require(len(x["losses"]) == len(y["losses"]) == 5120, "truncated update history")
        evidence[head] = dict(fit=fit, replay=proof, run_sha256=before.run_sha256,
                              train_summary_sha256=before.summary_sha256,
                              repeat_summary_sha256=after.summary_sha256,
                              same_step_losses=sum(a1 == b1 for a1, b1 in zip(x["losses"], y["losses"])),
                              max_abs_step_delta=max(abs(a1-b1) for a1, b1 in zip(x["losses"], y["losses"])),
                              equal_state={k: same_state(x[k], y[k]) for k in
                                           ("head", "optimizer", "scheduler", "rng", "gradient_norms")},
                              selected=e, original_selected=original["heads"][head]["validation_best"]["epoch"],
                              same_selection=e == original["heads"][head]["validation_best"]["epoch"])
    a.verify_group(blocks, None, protocol)
    reg.require(repeat["gate"] == a.training_interval(history) and repeat["gate"]["stop"],
                "replication stopping decision differs from raw history")
    ids = {p.parent.name for p in worker.jobs.glob("*/request.json")}
    reg.require(len(ids) == 6 and ids == {record["run_id"] for record in records}, "unexpected launcher cohort")
    for record in records:
        reg.verify_run(Path(record["run_id"] + ".json"), record, "E003", reg.ROOT)
    return rows, evidence, records

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=os.environ.get("S0_RUNS"))
    p.add_argument("--replication", type=Path, required=True)
    p.add_argument("--original-sha256", required=True)
    p.add_argument("--repeat-sha256", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root, home, out = args.replication.resolve(), args.home.resolve(), args.out.resolve()
    reg.require(root.parent == home and root != home / "formal" and not out.exists()
                and not out.is_relative_to(home) and not out.is_relative_to(reg.ROOT), "use new external staging")
    rows, evidence, records = compare(home, root, args.original_sha256, args.repeat_sha256)
    dest = out / "results/replication"
    dest.mkdir(parents=True)
    table = dest / "epochs.csv"
    reg.csv_write(table, rows[0].keys(), rows)
    summary = dict(schema="s0-repeat-20-v1", original=reg.uri(home / "formal"), replication=reg.uri(root),
                   original_sha256=args.original_sha256, repeat_sha256=args.repeat_sha256,
                   protocol_sha256=sha_file(root / "protocol.json"),
                   decision_sha256=sha_file(root / "decision-020.json"), epochs_sha256=sha_file(table),
                   script_sha256=sha_file(Path(__file__)), heads=evidence, rows=len(rows),
                   matches={k: sum(row[k] for row in rows) for k in rows[0] if k.endswith("_equal")})
    (dest / "evidence.json").write_bytes(canonical(summary))
    runs = out / "results/runs"
    runs.mkdir()
    paths = []
    for rec in records:
        path = runs / (rec["run_id"] + ".json")
        path.write_text(json.dumps(rec, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
        paths.append(str(path.relative_to(out)))
    (out / "install-runs.txt").write_text("".join(path + "\n" for path in paths))
    print(json.dumps(summary["matches"]), sha_file(dest / "evidence.json"))


if __name__ == "__main__":
    main()
