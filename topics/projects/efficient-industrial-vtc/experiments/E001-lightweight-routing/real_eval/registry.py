"""Stage compact Run records from explicit Real-IAD jobs and closed timing waves."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
from pathlib import Path
import shlex
import sys

from ivt.spec import BANKS, BASELINE, E1, ROOT, RUNS, digest, sha, put

from .registry_receipts import (
    AUX_NAMESPACES, DATASET, DESIGN_SHA, EPOCH_CHECKPOINTS, EXPERIMENTS, JOB_NAMESPACES,
    MODULES, REPO_URL, RESIDUAL, RESIDUAL_DESIGN, RESIDUAL_REPLAY, RUN_ID, S0_FINAL, disposition, load_job,
    option, path_below, proof, read_object, require, uri,
)
from .timewave import ROLES, SCHEMA, retained_units


sys.path.insert(0, str(ROOT))
from tools.repository import experiments, run_records, verify_run, write_new


CSV_LIMIT = 900_000
ARM_FIELDS = (
    "unit", "scope", "edge", "shard", "candidate", "projection", "suite", "lengths",
    "unit_status", "attempt", "direction", "pair_status", "prior_attempt", "role",
    "run_id", "prior_run_id", "tag", "gpu_index", "gpu_uuid", "runner_status",
    "rc", "conflict", "start_unix", "end_unix", "seconds", "peak_bytes", "git_commit", "snapshot_sha256",
    "request_sha256", "exit_sha256", "protocol_sha256", "summary_sha256",
    "rejected_lengths", "launcher_argv", "launcher_log", "launcher_log_sha256", "reason",
)
WAVE_FIELDS = ("scope", "edge", "shard", "candidate", "projection", "suite", "lengths")
UNIT_STATES = {"complete", "failed", "oom", "paused", "pending"}
ATTEMPT_STATES = {"accepted", "failed", "oom", "deadline"}


def run_list(root, descriptor):
    """Each line is a Run ID, path, or either followed by explicit parent IDs."""
    namespace, sep, filename = descriptor.partition("=")
    require(sep and namespace in JOB_NAMESPACES, f"expected Real-IAD launcher namespace=<file>, got {descriptor}")
    listing = Path(filename).expanduser().resolve()
    jobs = {root / namespace / "real-jobs": namespace}
    if namespace == "E002":
        jobs.update({root / name / "real-jobs": name for name in AUX_NAMESPACES.values()})
    entries = {}
    for line in listing.read_text(encoding="utf-8").splitlines():
        parts = shlex.split(line, comments=True)
        if not parts:
            continue
        value, *parents = parts
        path = Path(value).expanduser()
        if len(path.parts) == 1 and RUN_ID.fullmatch(value):
            folder = root / namespace / "real-jobs" / value
        else:
            folder = (listing.parent / path).resolve()
            if folder.name == "output":
                folder = folder.parent
        require(folder.parent in jobs and RUN_ID.fullmatch(folder.name),
                f"{listing}: Run outside the explicit Real-IAD namespace: {value}")
        require(all(RUN_ID.fullmatch(p) for p in parents) and len(set(parents)) == len(parents)
                and folder.name not in parents, f"{listing}: invalid parent IDs for {folder.name}")
        key = jobs[folder.parent], folder.name
        prior = tuple(sorted(parents))
        require(entries.setdefault(key, prior) == prior, f"{listing}: conflicting parent IDs for {folder.name}")
    return entries


@dataclass
class Wave:
    path: Path
    plan: dict
    stamp: datetime
    states: dict
    proofs: dict
    parent: Wave | None

    @property
    def run_id(self):
        return self.stamp.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-gpu41-" + self.plan["id"]


def check_state(wave, unit, state):
    require((state["plan_id"], state["unit"]) == (wave["id"], unit) and state["status"] in UNIT_STATES,
            f"unit {unit['id']} is active or belongs to a different plan")
    accepted = {}
    for i, attempt in enumerate(state["attempts"], 1):
        direction, status = attempt["direction"], attempt["status"]
        require(attempt["number"] == i and direction in ROLES and direction not in accepted
                and status in ATTEMPT_STATES and attempt.get("finished_at"),
                f"unclosed or inconsistent attempt {i} for unit {unit['id']}")
        roles = tuple(a["role"] for a in attempt["arms"])
        require(roles == ROLES[direction][:len(roles)]
                and (status != "accepted" or roles == ROLES[direction]), "wrong timing arm order")
        if status == "accepted":
            accepted[direction] = i
    require({d: p["attempt"] for d, p in state["accepted"].items()} == accepted
            and (state["status"] == "complete") == (accepted.keys() == ROLES.keys()),
            f"inconsistent timing acceptance for unit {unit['id']}")


def load_wave(path, root, loaded, ancestry=frozenset()):
    path = path.expanduser().resolve()
    require(root / "E001" in path.parents and path not in ancestry, f"invalid timing namespace {path}")
    if path in loaded:
        return loaded[path]
    plan_file = path / "plan.json"
    plan = read_object(plan_file)
    require(plan["schema"] == SCHEMA and Path(plan["run_root"]) == root
            and isinstance(plan["id"], str) and len(plan["id"]) == 32
            and all(c in "0123456789abcdef" for c in plan["id"]), f"invalid timewave identity at {path}")
    stamp = datetime.fromisoformat(plan["created_at"])
    require(stamp.utcoffset() is not None, f"missing timestamp offset at {path}")
    states, proofs = {}, {}
    for unit in plan["units"]:
        key = unit["id"]
        require(key.isdigit() and key not in states, f"invalid or duplicate unit at {path}: {key}")
        state_path = path_below(path, f"units/{key}.json")
        if state_path.is_file():
            proofs[key] = sha(state_path)
            state = read_object(state_path)
        else:
            state = dict(plan_id=plan["id"], unit=unit, status="pending", attempts=[], accepted={})
        check_state(plan, unit, state)
        states[key] = state
    parent = None
    if "parent" in plan:
        binding = plan["parent"]
        parent = load_wave(Path(binding["path"]), root, loaded, ancestry | {path})
        require((binding["plan_id"], binding["sha256"], binding["state_sha256"])
                == (parent.plan["id"], sha(parent.path / "plan.json"), parent.proofs)
                and plan["units"] == retained_units(parent.plan, parent.states, binding.get("replaced_shards", ()))
                and plan["bank_root"] == parent.plan["bank_root"]
                and plan["retries"] == parent.plan["retries"] + binding["extra_attempts"],
                f"timing repair parent or protocol differs at {path}")
        if "unstarted_units" in binding or (parent.path / "continued.json").exists():
            marker = read_object(parent.path / "continued.json")
            untouched = sorted(k for k, s in parent.states.items()
                               if s["status"] == "pending" and not s["attempts"] and not s["accepted"])
            require(untouched and binding.get("unstarted_units") == untouched and
                    all((u["scope"], u["suite"]) == ("main", "wall") for u in plan["units"]) and
                    marker == dict(path=str(path), id=plan["id"], sha256=sha(plan_file)),
                    f"inconsistent wall timing continuation at {path}")
        for key, state in states.items():
            old = parent.states[key]
            require(state["attempts"][:len(old["attempts"])] == old["attempts"]
                    and all(state["accepted"].get(k) == v for k, v in old["accepted"].items()),
                    f"repair changed historical attempts for unit {key}")
    wave = Wave(path, plan, stamp, states, proofs, parent)
    require(not any(old.run_id == wave.run_id for old in loaded.values()), f"duplicate wave Run ID {wave.run_id}")
    loaded[path] = wave
    return wave


def launcher_pointer(wave, arm):
    log = Path(arm["log"])
    require(log == path_below(wave.path, f"units/{arm['tag']}.log"),
            f"launcher log outside timing unit namespace: {log}")
    observed = set()
    if log.is_file():
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            row = line.split(maxsplit=4)
            if len(row) >= 4 and row[0] == "START":
                require(row[2] == arm["tag"] and RUN_ID.fullmatch(row[1]), f"mismatched launcher log {log}")
                observed.add(row[1])
    if arm.get("run_id"):
        require(RUN_ID.fullmatch(arm["run_id"]), f"invalid timing arm Run ID in {log}")
        observed.add(arm["run_id"])
    require(len(observed) <= 1, f"duplicate launcher Run ID in {log}")
    return next(iter(observed), None), log


def timing_arm(root, wave, state, attempt, arm, prior, prior_id):
    unit = state["unit"]
    direction, role = attempt["direction"], arm["role"]
    tag = f"tw-{wave.plan['id']}-{unit['id']}-{attempt['number']}-{direction[0]}{role[0]}"
    require(arm["tag"] == tag, f"timing arm tag differs from plan: {arm['tag']}")
    run_id, log = launcher_pointer(wave, arm)
    row = {k: unit[k] for k in WAVE_FIELDS}
    row.update(unit=unit["id"], unit_status=state["status"], attempt=attempt["number"], direction=direction,
               pair_status=attempt["status"], lengths="|".join(map(str, unit["lengths"])),
               prior_attempt=prior, role=role, run_id=run_id, prior_run_id=prior_id, tag=tag,
               gpu_index=unit["gpu"], launcher_log=uri(log), launcher_log_sha256=sha(log) if log.is_file() else "",
               reason=attempt.get("error") or arm.get("error") or "")
    if run_id is None:
        require(attempt["status"] != "accepted" and not arm.get("launcher_exit"),
                "accepted timing arm lacks a launcher Run ID")
        return dict(row, runner_status="not-launched"), None
    folder = path_below(root, f"E001/real-jobs/{run_id}")
    require("directory" not in arm or Path(arm["directory"]) == folder / "output",
            f"timing output location differs from launcher Run ID: {run_id}")
    if not (folder / "exit.json").is_file():
        require(attempt["status"] != "accepted" and not arm.get("launcher_exit")
                and (arm.get("returncode") not in (None, 0) or arm.get("error")),
                f"timing arm has no evidence of launcher closure: {run_id}")
        req = read_object(folder / "request.json")
        require((req["run_id"], req["experiment"], req["module"], req["tag"], req["index"])
                == (run_id, "E001", "real_eval.timing", tag, unit["gpu"]), "wrong interrupted launcher request")
        return dict(row, runner_status="incomplete", gpu_uuid=req["device"], git_commit=req["git"],
                    request_sha256=sha(folder / "request.json")), None
    job = load_job(root, "E001", run_id)
    q, x = job.request, job.exit
    require((job.module, q["tag"], q["index"]) == ("real_eval.timing", tag, unit["gpu"])
            and arm.get("launcher_exit", x) == x, f"wrong launcher receipt for {run_id}")
    status, reason = disposition(job, root)
    if status == "passed":
        got = job.context
        require(all(got[k] == unit[k] for k in WAVE_FIELDS)
                and got["setup_full_requests"] == unit.get("setup_full_requests", 0)
                and (got["direction"], got["role"]) == (direction, role),
                f"timing arm differs from frozen unit: {run_id}")
    rejected = sorted(k for k, clean in job.context.get("clean", {}).items() if not clean)
    if attempt["status"] == "accepted":
        require(status == "passed" and not rejected and arm.get("returncode") in (None, 0),
                f"accepted timing arm did not pass launcher and health checks: {run_id}")
    for name in ("request", "exit", "protocol", "summary"):
        key = f"output/{name}.json" if name in {"summary", "protocol"} else f"{name}.json"
        item = job.evidence.get(key)
        row[f"{name}_sha256"] = item["sha256"] if item is not None else ""
    row.update(runner_status=status, gpu_uuid=q["device"], rc=x["rc"], conflict=x["conflict"],
               start_unix=q["start"], end_unix=x["end"], seconds=x["seconds"], peak_bytes=x["peak"],
               git_commit=q["git"], snapshot_sha256=q["source"], launcher_argv=shlex.join(q["cmd"]),
               rejected_lengths="|".join(rejected), reason=row["reason"] or reason)
    return row, job


def csv_chunks(rows):
    def encode(row):
        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, ARM_FIELDS, lineterminator="\n")
        if row is None:
            writer.writeheader()
        else:
            writer.writerow(row)
        return stream.getvalue()

    header = encode(None)
    baseline = len(header.encode("utf-8"))
    chunk, size = [header], baseline
    for row in rows:
        line = encode(row)
        n = len(line.encode("utf-8"))
        require(baseline + n <= CSV_LIMIT, "individual timing ledger row exceeds shard byte limit")
        if size + n > CSV_LIMIT:
            yield "".join(chunk)
            chunk, size = [header], baseline
        chunk.append(line)
        size += n
    if len(chunk) > 1:
        yield "".join(chunk)


def source_for(experiment, name):
    return str((EXPERIMENTS[experiment] / name).relative_to(ROOT))


def gpu_seconds(jobs):
    return sum(j.exit["seconds"] for j in jobs)


def wave_record(root, wave, seen):
    rows, jobs = [], []
    directions = Counter()
    attempts = Counter()
    for key, state in wave.states.items():
        previous = wave.parent.states[key]["attempts"] if wave.parent else []
        adjacent = {}
        devices = set()
        for attempt in previous:
            roles = {a["role"]: a.get("run_id") for a in attempt["arms"]}
            adjacent[attempt["direction"]] = attempt["number"], roles
        for attempt in state["attempts"][len(previous):]:
            d = attempt["direction"]
            a = attempt["number"]
            attempts[attempt["status"]] += 1
            prior, ids = adjacent.get(d, (None, {}))
            added, paired_jobs = [], []
            for arm in attempt["arms"]:
                role = arm["role"]
                row, job = timing_arm(root, wave, state, attempt, arm, prior, ids.get(role))
                if row["run_id"]:
                    require(row["run_id"] not in seen, f"duplicate timing arm {row['run_id']}")
                    seen.add(row["run_id"])
                if job is not None:
                    jobs.append(job)
                    paired_jobs.append(job)
                added.append(row)
            if attempt["status"] == "accepted":
                paired = state["accepted"][d]
                locations = [str(root / "E001" / "real-jobs" / r["run_id"] / "output") for r in added]
                device = paired["device"]
                require(paired["paths"] == locations and len(device) == 2 and device[0] == "gpu41"
                        and all(r["gpu_uuid"] == device[1] for r in added)
                        and len(paired_jobs) == 2
                        and paired_jobs[0].context["affinity"] == paired_jobs[1].context["affinity"],
                        "accepted timing pair binding or CPU affinity differs")
                directions[d] += 1
                devices.add(tuple(device))
            if not added:
                added.append(dict(unit=key, attempt=a, direction=d, pair_status=attempt["status"],
                                  unit_status=state["status"], prior_attempt=prior, reason="no arm dispatched"))
            rows.extend(added)
            adjacent[d] = a, {r.get("role"): r.get("run_id") for r in added}
        devices.update(tuple(p["device"]) for p in state["accepted"].values())
        require(len(devices) <= 1, f"timing directions used different physical GPUs for {key}")
    require(rows, f"no scheduler attempts in {wave.path}")
    closed = all(sha(path_below(wave.path, f"units/{key}.json")) == fp for key, fp in wave.proofs.items())
    untouched = all(not path_below(wave.path, f"units/{key}.json").exists()
                    for key in wave.states.keys() - wave.proofs.keys())
    require(closed and untouched and read_object(wave.path / "plan.json") == wave.plan,
            f"timing wave changed while exporting {wave.path}")
    states = Counter(s["status"] for s in wave.states.values())
    status = "incomplete"
    if states["complete"] == len(wave.states):
        status = "passed"
    elif states["failed"] or states["oom"]:
        status = "failed"
    require(jobs, f"no closed launcher receipts in {wave.path}")
    first = min(jobs, key=lambda j: j.request["start"])
    frame = [min(j.request["start"] for j in jobs), max(j.exit["end"] for j in jobs)]
    tables = {}
    for i, part in enumerate(csv_chunks(rows), 1):
        name = f"results/real-registry/timing-{wave.plan['id']}-{i:03d}.csv"
        tables[source_for("E001", name)] = part
    sources = [source_for("E001", "TIMEWAVE.md"), *tables]
    locks = sorted({j.pins["pip.freeze"]["sha256"] for j in jobs})
    require(len(locks) == 1, f"environment changed within timing wave {wave.path}")
    plan_file = wave.path / "plan.json"
    plan_proof = proof(plan_file)
    command = "real_eval.timewave run --root " + shlex.quote(str(wave.path))
    vectors = {j.run_id: j.request["source"] for j in jobs}
    exits = {j.run_id: j.evidence["exit.json"]["sha256"] for j in jobs}
    generator = first.source
    timing_digests = sorted({j.snapshot[generator] for j in jobs})
    record = dict(
        run_id=wave.run_id, experiment_id="E001", kind="evaluation", status=status, command=command,
        parent_run_ids=[wave.parent.run_id] if wave.parent else [], config_hash=plan_proof["sha256"],
        git_commit=first.request["git"], git_commits=sorted({j.request["git"] for j in jobs}),
        code_repository=REPO_URL, working_tree_hash=digest(vectors),
        snapshot_uri=uri(root / "E001/real-jobs") + "/{run_id}/snapshot.json",
        model_revision=BASELINE, dataset_revision=DATASET + " design " + DESIGN_SHA,
        evaluator_revision=generator,
        evaluator_sha256=timing_digests,
        precision="bfloat16", hardware="gpu41 RTX 3090, per-arm GPU UUID and placement in timing ledger",
        environment=first.pins["pip.freeze"]["uri"], environment_sha256=locks[0],
        gpu_hours=round(gpu_seconds(jobs) / 3600, 9), wall_seconds=round(frame[1] - frame[0], 6),
        disk_bytes=sum(v[0] for j in jobs for v in j.files.values()), artifact_uri=uri(wave.path),
        source_records=sources, timing_arm_records=list(tables),
        timing_arm_sha256={name: sha256(contents.encode("utf-8")).hexdigest() for name, contents in tables.items()},
        evidence=[plan_proof, first.pins["pip.freeze"]],
        unit_state_sha256=wave.proofs, exit_map_sha256=digest(exits),
        acceptance=dict(verification_scope="timing pairs", unit_status=dict(states), new_pair_status=dict(attempts),
                        new_accepted_directions=dict(directions), arm_rows=len(rows), closed_launchers=len(jobs),
                        bounded_to_current_plan=True),
    )
    return record, tables


def standalone(root, job, parents):
    q, x = job.request, job.exit
    experiment, kind, source = MODULES[job.module]
    status, reason = disposition(job, root)
    if job.module == "real_eval.timing" and status == "passed":
        if all(job.context["clean"].values()):
            status, reason = "incomplete", "no qualified pair receipt"
        else:
            status, reason = "failed", "timing arm rejected on health"
    context = job.context
    dataset = DATASET
    cohort = context.get("cohort_sha256") or context.get("panel_sha256")
    if cohort is not None:
        dataset += " cohort " + cohort
    elif "source_lock_sha256" in context:
        dataset += " normal-bank source lock " + context["source_lock_sha256"]
    elif job.module != "realbank.build":
        dataset += " intended design " + DESIGN_SHA
    core_files = {"request.json", "exit.json", "snapshot.json", "tracked.diff", "output.log", "monitor.csv",
                  "output/summary.json", "output/protocol.json", "output/oom.json",
                  "output/deadline.json", "output/mismatch.json", "output/answers.jsonl.gz"}
    if job.module == RESIDUAL_REPLAY:
        core_files.update(("output/requests.json", "output/replays.json.gz"))
    evidence = [item for name, item in job.evidence.items() if name in core_files or name.startswith("bank/")]
    pins = {}
    for key, item in job.pins.items():
        pins[key] = item["sha256"]
        evidence.append(item)
    launch = (E1 / "real_eval/job.py").relative_to(ROOT).as_posix()
    job_source = job.source
    if job.module == "diagnostics.runner" and context.get("scope") != "quick":
        source = "REVIEW.md" if context.get("sealed") else "EDITS.md"
    return dict(run_id=job.run_id, experiment_id=experiment, kind=kind, status=status,
                parent_run_ids=sorted(set(parents)), command=job.command, argv=q["cmd"],
                config_hash=job.evidence["request.json"]["sha256"], git_commit=q["git"],
                code_repository=REPO_URL, working_tree_hash=q["source"], snapshot_uri=uri(job.folder / "snapshot.json"),
                model_revision=BASELINE, dataset_revision=dataset,
                evaluator_revision=f"{job_source}@sha256:{job.snapshot[job_source]}",
                launcher_revision=f"{launch}@sha256:{job.snapshot[launch]}", precision="bfloat16",
                hardware=f"gpu41 RTX 3090 GPU {q['index']} {q['device']}", environment=job.pins["pip.freeze"]["uri"],
                environment_sha256=pins["pip.freeze"], launcher_pins_sha256=pins,
                gpu_hours=round(x["seconds"] / 3600, 9), wall_seconds=round(x["seconds"], 6),
                disk_bytes=sum(v[0] for v in job.files.values()), artifact_uri=uri(job.folder),
                source_records=[source_for(experiment, source)], evidence=evidence,
                acceptance=dict(verification_scope="launcher and artifact completion", reason=reason, tag=q["tag"], rc=x["rc"],
                                conflict=x["conflict"], peak_gpu_bytes=x["peak"], **context))


def hash_in(record, name):
    return next((item["sha256"] for item in record.get("evidence", []) if item["uri"].endswith("/" + name)), None)


def bind_auxiliary_s0(root, job, record, known, parents):
    """Check the original decisions and bind the registered fit and replay Run receipts."""
    context = record["acceptance"]
    formal = root / "E003/real-s0/formal"

    def source(relative, expected):
        path = path_below(formal, relative)
        record["evidence"].append(proof(path, expected))
        return read_object(path)

    final = source("final.json", S0_FINAL)
    require((final["schema"], final["epoch"], final["extend"], final["next_epoch"])
            == ("real-iad-s0-validation-v2", 140, False, None), "unrecognized S0 final decision")
    replay = final["replay"]
    prior = known.get(replay["job"])
    require(prior is not None and (prior["experiment_id"], prior["status"], prior["kind"]) == ("E003", "passed", "replay")
            and hash_in(prior, "exit.json") == replay["exit_sha256"], "S0 has no registered exact GPU replay")
    parents.add(replay["job"])

    def fit(head, end, artifact):
        relative = f"epoch-{end:03d}/{head}/summary.json"
        expected = artifact["summary_sha256"]
        path = formal / relative
        require(str(path.parent) == artifact["directory"], f"unexpected S0 fit source for {head}/{end}")
        matches = [prior_id for prior_id, prior in known.items()
                   if prior["experiment_id"] == "E003" and prior["status"] == "passed"
                   and any(item["uri"] == uri(path) and item["sha256"] == expected
                           for item in prior.get("evidence", []))]
        require(len(matches) == 1, f"S0 has no unique registered fit receipt for {head}/{end}")
        parents.add(matches[0])
        summary = source(relative, expected)
        require((summary["last"], summary["outcome"], summary["run_sha256"])
                == (end, "passed", artifact["run_sha256"]), f"unexpected S0 fit summary for {head}/{end}")
        return summary

    if job.module in (RESIDUAL, RESIDUAL_DESIGN, "diagnostics.runner"):
        if job.module in (RESIDUAL, RESIDUAL_DESIGN):
            head, actual = context["head"], context["checkpoint"]
        else:
            head, actual = "pointwise", context["s0"]
            require(context["final_sha256"] == actual["final_sha256"] == S0_FINAL and
                    (actual["head"], actual["epoch"], actual["choice"], actual["end"]) ==
                    (head, 4, "validation_best", 140), "unexpected primary S0 winner")
        winner = final["heads"][head]["validation_best"]
        require(all(actual[key] == winner[key] for key in ("epoch", "loss", "model_sha256", "summary_sha256"))
                and actual["replay"] == replay, f"checkpoint differs from the frozen {head} winner")
        fit(head, 20, winner)
        return

    decisions = {end: source(f"decision-{end:03d}.json", final["decisions"][str(end)]) for end in (20, 140)}
    summaries = {}
    for key, (head, epoch, choice, end) in EPOCH_CHECKPOINTS.items():
        decision, actual = decisions[end], context["checkpoints"][key]
        entry = decision["heads"][head]
        if (head, end) not in summaries:
            summaries[head, end] = fit(head, end, entry)
        summary = summaries[head, end]
        rows = [row for row in summary["epochs"] if row["epoch"] == epoch]
        require(len(rows) == 1, f"S0 fit does not contain a unique checkpoint for {key}")
        row = rows[0]
        validation = row["validation"]
        expected_replay = replay if epoch == 4 else {"logits_sha256": summary["replayed_epochs"][str(epoch)]}
        require(actual == dict(head=head, epoch=epoch, choice=choice, end=end, final_sha256=S0_FINAL,
                               decision_sha256=final["decisions"][str(end)], summary_sha256=entry["summary_sha256"],
                               run_sha256=entry["run_sha256"], schedule_sha256=decision["schedule_sha256"],
                               step=row["step"], model_sha256=row["model"]["sha256"],
                               logits_sha256=validation["logits_sha256"], loss=validation["loss"], replay=expected_replay),
                f"checkpoint receipt differs from its pinned S0 fit for {key}")


def bind_inputs(root, jobs, known):
    for job, record in jobs:
        parents = set(record["parent_run_ids"])
        context = record["acceptance"]
        calibration = context.get("calibration_sha256")
        path = root / "E002/calibration.json"
        auxiliary = job.module in AUX_NAMESPACES and record["status"] == "passed"
        if job.module == "diagnostics.runner" and record["status"] == "passed":
            has_s0 = "s0" in context["selectors"]
            require(has_s0 == bool(context["s0"]) == ("final_sha256" in context),
                    "primary S0 selection and evidence disagree")
            if has_s0:
                bind_auxiliary_s0(root, job, record, known, parents)
        if auxiliary:
            calibration_record = read_object(path_below(root, "E002/calibration.json"))
            require(sha(path) == calibration, "E002 design used another calibration")
            if job.module != RESIDUAL_REPLAY:
                require((calibration_record["threshold"], calibration_record["noise_band"])
                        == (context["threshold"], context["band"]), "E002 design used another calibration")
                bind_auxiliary_s0(root, job, record, known, parents)
        if calibration and path.is_file() and sha(path) == calibration:
            record["evidence"].append(proof(path, calibration))
            for ref in read_object(path)["sources"]:
                parent = known.get(ref["run_id"])
                if parent is not None:
                    require(hash_in(parent, "exit.json") == ref["exit_sha256"]
                            and hash_in(parent, "output/summary.json") == ref["summary_sha256"],
                            "calibration was derived from a different Run receipt")
                    parents.add(ref["run_id"])
        if "pilot_run" in context:
            pilot = context["pilot_run"]
            parents.add(pilot)
            parent = known.get(pilot)
            if record["status"] == "passed":
                require(parent is not None and parent["status"] == "passed"
                        and hash_in(parent, "exit.json") == context["pilot_exit_sha256"]
                        and hash_in(parent, "output/summary.json") == context["pilot_summary_sha256"],
                        "B1 verifier pilot does not match the registered pilot receipt")
        if "graph_proof" in context:
            graph = context["graph_proof"]
            prior = known.get(graph["job"])
            require(prior is not None and prior["status"] == "passed"
                    and prior["acceptance"]["mode"] == "graph"
                    and hash_in(prior, "exit.json") == graph["exit_sha256"]
                    and hash_in(prior, "output/summary.json") == graph["validation_sha256"],
                    "B1 replay has no registered exact validation")
            if auxiliary:
                engine = source_for("E002", "diagnostics/graph_b1.py") + "@sha256:" + graph["engine_sha256"]
                require(prior["experiment_id"] == "E002"
                        and prior["evaluator_revision"] == engine
                        and prior["acceptance"]["host_sha256"] == context["host_sha256"]
                        and prior["acceptance"]["calibration_sha256"] == calibration,
                        "B1 validation used another engine, host or calibration")
            parents.add(graph["job"])
        bank = option(job.request["cmd"], "--bank") or option(job.request["cmd"], "--bank-root")
        if bank:
            bank_uri = uri((Path(job.request["cwd"]) / bank).resolve())
            keys = [key for key, r in known.items()
                    if r.get("acceptance", {}).get("output") == bank_uri
                    and r["status"] == "passed"]
            require(len(keys) <= 1 or set(keys).intersection(parents), "ambiguous bank parent; set it in the run list")
            if len(keys) == 1:
                parents.update(keys)
        record["parent_run_ids"] = sorted(parents)


def inventory(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [row["run_id"] for row in csv.DictReader(stream) if row["run_id"]]


def verify_parentage(records, new):
    checked = set()

    def visit(run_id, path):
        require(run_id not in path, f"cyclic Run parentage for {run_id}")
        if run_id in checked or run_id not in records:
            return
        for key in records[run_id]["parent_run_ids"]:
            visit(key, path | {run_id})
        checked.add(run_id)

    for run_id in new:
        visit(run_id, set())


def preserve(root, out, specified, waves):
    known, preserved = {}, {}
    for experiment, (directory, _) in experiments(E1.parents[1]).items():
        for path, record in run_records(ROOT, directory, experiment):
            run_id = record["run_id"]
            require(run_id not in known, f"already duplicated Run ID {run_id}")
            known[run_id] = record
            if experiment in EXPERIMENTS:
                preserved[str(path.relative_to(ROOT))] = path
            for source in record.get("timing_arm_records", []):
                preserved[source] = path_below(ROOT, source)
    seen, tables, added, job_records = set(), {}, {}, []
    for wave in waves.values():
        record, files = wave_record(root, wave, seen)
        added[record["run_id"]] = record
        tables.update(files)
    for key, parents in sorted(specified.items()):
        if key[0] == "E001" and key[1] in seen:
            require(not parents, f"timing wave owns parentage for {key[1]}")
            continue
        job = load_job(root, *key)
        record = standalone(root, job, parents)
        require(record["run_id"] not in added, f"duplicate launcher Run ID {record['run_id']}")
        added[record["run_id"]] = record
        job_records.append((job, record))
    require(added, "the selected sources contain no launched Real-IAD records")
    bind_inputs(root, job_records, {**known, **added})
    for wave in waves.values():
        # A timing ledger may also contain non-bank units. Only link a bank actually used.
        if not any(s["attempts"] and s["unit"]["candidate"].rsplit("-", 1)[0] in BANKS
                   for s in wave.states.values()):
            continue
        target = uri(Path(wave.plan["bank_root"]).resolve())
        bank_ids = [k for k, r in {**known, **added}.items() if r["experiment_id"] == "E001"
                    and r["status"] == "passed" and r.get("acceptance", {}).get("output") == target]
        require(len(bank_ids) == 1, f"no unique registered timing bank {target}")
        record = added[wave.run_id]
        record["parent_run_ids"] = sorted(set(record["parent_run_ids"] + bank_ids))
    verify_parentage({**known, **added}, added)
    for record in added.values():
        run_id = record["run_id"]
        require(run_id not in known or record == known[run_id], f"review conflicting existing Run {run_id}")
        require(set(record["parent_run_ids"]) <= known.keys() | added.keys(),
                f"unregistered parent of {run_id}: {record['parent_run_ids']}")
        path = Path(source_for(record["experiment_id"], f"results/runs/{run_id}.json"))
        verify_run(path, dict(record, source_records=[]), record["experiment_id"], ROOT)
        require(all(source in tables or path_below(ROOT, source).is_file() for source in record["source_records"]),
                f"missing repository source for {run_id}")
    owners = {}
    for run_id, record in {**known, **added}.items():
        for src in record.get("timing_arm_records", []):
            if src in tables and src in preserved:
                require(tables[src] == preserved[src].read_text(encoding="utf-8"),
                        f"review conflicting existing arm ledger {src}")
            if src in tables:
                ids = [row["run_id"] for row in csv.DictReader(StringIO(tables[src])) if row["run_id"]]
            else:
                path = preserved[src]
                expected = record.get("timing_arm_sha256", {}).get(src)
                require(expected is None or sha(path) == expected, f"existing arm ledger changed: {src}")
                ids = inventory(path)
            for child in ids:
                require(child not in owners and child not in known and child not in added,
                        f"duplicate timing arm {child}")
                owners[child] = run_id
    out.mkdir(parents=True, exist_ok=False)
    for name, source in sorted(preserved.items()):
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as sink:
            sink.write(source.read_bytes())
    for name, contents in sorted(tables.items()):
        target = out / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            write_new(target, contents)
    for run_id, record in sorted(added.items()):
        if run_id not in known:
            put(out / source_for(record["experiment_id"], f"results/runs/{run_id}.json"), record)
    return len(set(added) - known.keys()), len(seen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new staging tree outside checkout and run storage")
    parser.add_argument("--run-root", type=Path, default=RUNS)
    parser.add_argument("--runs", action="append", default=[], metavar="NAMESPACE=LIST",
                        help="explicit launcher IDs or paths in E001, E002, E002/residual-design or E002/epoch-design")
    parser.add_argument("--closed-wave", action="append", type=Path, default=[],
                        help="explicit stopped E001 timing namespace, following its repair parents")
    args = parser.parse_args(argv)
    out, root = args.out.expanduser().resolve(), args.run_root.expanduser().resolve()
    try:
        require(not out.exists() and not out.is_relative_to(root) and not out.is_relative_to(ROOT),
                "staging directory must be new and outside the checkout and run storage")
        specified, waves = {}, {}
        for listing in args.runs:
            for key, parents in run_list(root, listing).items():
                require(specified.setdefault(key, parents) == parents, f"conflicting parent IDs for {key[1]}")
        for path in args.closed_wave:
            load_wave(path, root, waves)
        records, arms = preserve(root, out, specified, waves)
        print(f"Staged {records} new Run records and {arms} timing arms at {out}")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
