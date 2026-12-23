"""Run the E003 4,096-view three-head validation-BCE schedule."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from s0 import fit4096
from s0.checkpoint import read_state
from s0.manifest import is_digest
from s0.recipe4096 import Recipe4096
from s0.records import atomic_bytes, canonical, code_fingerprint, read_json, read_locked, sha_file


HERE = Path(__file__).resolve().parent
HEADS = fit4096.HEADS
SCHEMA = "e003-s0-adaptive-v1"


def training_interval(history, previous_five=False):
    """Reassess the shared interval at every complete block, independently of the validation trend."""
    from valgate import FAST, cadence

    choice = cadence(history, previous_five=previous_five)
    end = len(history[HEADS[0]]["train"])
    # A paused fit can only finish the 5 remaining epochs of its locked ten-epoch schedule.
    full_block = end % 10 == 0
    fast = all(item["relative_drop"] >= FAST for item in choice["heads"].values())
    choice["interval"] = 10 if full_block and fast else 5
    choice["interval_reason"] = ("finish-current-ten" if not full_block else
                                 "fast-training-trend" if fast else "slow-training-trend")
    return choice


@dataclass(frozen=True)
class Block:
    directory: Path
    run_sha256: str
    run: dict
    train: list
    validations: list
    state_sha256: str
    evidence_sha256: str
    summary_sha256: str | None

    @property
    def lineage(self):
        return dict(directory=str(self.directory), summary_sha256=self.summary_sha256,
                    run_sha256=self.run_sha256, state_sha256=self.state_sha256)


def publish(path, value):
    payload = canonical(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"frozen adaptive record differs: {path}")
    else:
        atomic_bytes(path, payload)
    return sha_file(path)


def check_file(directory, name, digest):
    if Path(name).name != name or not is_digest(digest) or sha_file(directory / name) != digest:
        raise ValueError(f"invalid digest-bound artifact: {directory}/{name}")


def check_rows(rows, start, end, recipe):
    if [(row["epoch"], row["step"]) for row in rows] != [
        (epoch, epoch * recipe.steps_per_epoch) for epoch in range(start + 1, end + 1)
    ]:
        raise ValueError("missing or unexpected training epochs")
    if any(not math.isfinite(row["train_loss"]) or row["train_loss"] < 0 for row in rows):
        raise ValueError("invalid training BCE")


def read_run(directory, *, recipe, code):
    path = directory / "run.json"
    digest = sha_file(path)
    run = read_json(path, digest)
    start = run["start_epoch"]
    end = start + (recipe.extension_epochs if start else recipe.epochs)
    if (run["schema"] != fit4096.SCHEMA or run["recipe"] != recipe.resolved()
            or run["code_sha256"] != code or run["head"] not in HEADS
            or run["mode"] != ("extension" if start else "train")
            or run["adjustment_reason"] is not None
            or (run["start_step"], run["final_step"]) !=
            (start * recipe.steps_per_epoch, end * recipe.steps_per_epoch)):
        raise ValueError(f"run has a different training recipe: {directory}")
    check_file(directory, "schedule.json", run["schedule_sha256"])
    return digest, run, start, end


def check_validation(directory, row):
    model, valid = row["model"], row["validation"]
    if not math.isfinite(valid["loss"]) or valid["loss"] < 0:
        raise ValueError("invalid validation BCE")
    check_file(directory, model["file"], model["sha256"])
    check_file(directory, valid["logits_file"], valid["logits_sha256"])


def check_state(directory, run_sha, step, digest, *, latest):
    if latest and read_json(directory / "latest.json") != {
        "run_sha256": run_sha, "step": step, "state_sha256": digest,
    }:
        raise ValueError(f"optimizer state does not match the observed endpoint: {directory}")
    check_file(directory, f"step-{step:05d}-{digest}.pt", digest)


def collect(directory, through, sidecar, *, recipe, code, pinned_summary=None):
    run_sha, run, start, end = read_run(directory, recipe=recipe, code=code)
    step = through * recipe.steps_per_epoch
    if through == end:
        path = directory / "summary.json"
        digest = pinned_summary or sha_file(path)
        summary = read_json(path, digest)
        if (summary["run_sha256"] != run_sha or summary["outcome"] != "passed"
                or summary["last"] != end or summary["final_step"] != step
                or summary["start_step"] != run["start_step"]
                or summary["schedule_sha256"] != run["schedule_sha256"]):
            raise ValueError(f"invalid completed fit: {directory}")
        training, rows = summary["train_epochs"], summary["epochs"]
        expected = list(range(1, recipe.epochs + 1)) if start == 0 else [end]
        if ([row["epoch"] for row in rows] != expected
                or summary["replayed_epochs"].get(str(end)) != rows[-1]["validation"]["logits_sha256"]):
            raise ValueError(f"fit lacks the verified validation endpoint: {directory}")
        state_sha = summary["state_sha256"]
        check_state(directory, run_sha, step, state_sha, latest=True)
        check_file(directory, "baselines.json", summary["baselines_sha256"])
        check_rows(training, start, through, recipe)
        for row in rows:
            check_validation(directory, row)
            if any(row[key] != training[row["epoch"] - start - 1][key]
                   for key in ("epoch", "step", "train_loss", "learning_rate")):
                raise ValueError("validation row does not match its training epoch")
        return Block(directory, run_sha, run, training, [(directory, row) for row in rows],
                     state_sha, digest, digest)

    path = sidecar / "midpoint.json"
    digest = sha_file(path)
    record = read_json(path, digest)
    if (
        not start or through != start + recipe.extension_epochs // 2
        or record["run_sha256"] != run_sha or record["step"] != step
        or record["schedule_sha256"] != run["schedule_sha256"]
    ):
        raise ValueError(f"invalid midpoint receipt: {sidecar}")
    training, row, state_sha = record["train_epochs"], record["row"], record["state_sha256"]
    check_state(directory, run_sha, step, state_sha, latest=False)
    check_rows(training, start, through, recipe)
    if (record["replayed_logits_sha256"] != row["validation"]["logits_sha256"]
            or any(row[key] != training[-1][key] for key in ("epoch", "step", "train_loss", "learning_rate"))):
        raise ValueError("midpoint does not match its exact model replay and paused update")
    check_validation(sidecar, row)
    return Block(directory, run_sha, run, training, [(sidecar, row)], state_sha, digest, None)


def verify_replay(run, run_sha, model_directory, row, design, device, evaluate, recipe):
    model = fit4096._restore_epoch(model_directory, run_sha, row, run["head"], device)
    actual, data = fit4096._validation(model, design, run["positive_weight"], recipe.batch_size, device, evaluate)
    original = row["validation"]
    if (any(actual[key] != original[key] for key in ("loss", "logits_sha256", "metrics"))
            or read_locked(model_directory / original["logits_file"], original["logits_sha256"]) != data):
        raise ValueError(f"validation BCE, metrics, or exact logits changed on replay at epoch {row['epoch']}")
    return {key: actual[key] for key in ("logits_sha256", "inference_seconds", "metrics_seconds")}


def midpoint(directory, out, through, design, device, evaluate, *, recipe=Recipe4096()):
    run_sha, run, start, end = read_run(directory, recipe=recipe, code=code_fingerprint())
    step = through * recipe.steps_per_epoch
    if not start or through != start + (end - start) // 2:
        raise ValueError("the pause must be at the midpoint of a full extension schedule")
    state, state_sha = read_state(directory, run_sha)
    if (len(state["losses"]) != step or state["scheduler"]["last_epoch"] != step
            or run["design"] != design.provenance or state["epochs"]):
        raise ValueError("optimizer, scheduler, or design cache does not match the paused midpoint")
    if fit4096._configure(device) != run["runtime"]:
        raise ValueError("midpoint evaluation runtime differs from training")
    training = state["train_epochs"]
    check_rows(training, start, through, recipe)
    check_state(directory, run_sha, step, state_sha, latest=True)
    head = fit4096._new_head(run["head"], recipe.seed).to(device)
    head.load_state_dict(state["head"], strict=True)
    validation, data = fit4096._validation(head, design, run["positive_weight"], recipe.batch_size, device, evaluate)
    logits = f"logits-epoch-{through:02d}-{validation['logits_sha256']}.f32le"
    fit4096._publish(out / logits, data)
    validation["logits_file"] = logits
    row = {**training[-1], "validation": validation, "model": fit4096._model(out, run_sha, step, through, head)}
    replay = verify_replay(run, run_sha, out, row, design, device, evaluate, recipe)
    publish(out / "midpoint.json", {
        "run_sha256": run_sha, "schedule_sha256": run["schedule_sha256"], "step": step,
        "state_sha256": state_sha, "train_epochs": training, "row": row,
        "replayed_logits_sha256": replay["logits_sha256"], "replay": replay,
        "command": [sys.executable, "-B", *sys.argv], "gpu_uuid": os.environ.get("IVT_GPU"),
    })


def summary_row(directory, run_sha, through, digest):
    summary = read_json(directory / "summary.json", digest)
    if summary["run_sha256"] != run_sha:
        raise ValueError("selected summary belongs to another run")
    return next(row for row in summary["epochs"] if row["epoch"] == through)


def replay_primary(directory, out, through, design, device, evaluate, digest, *, recipe=Recipe4096()):
    run_sha, run, start, _ = read_run(directory, recipe=recipe, code=code_fingerprint())
    if start or run["design"] != design.provenance or fit4096._configure(device) != run["runtime"]:
        raise ValueError("replay requires the matched primary run, design cache, and runtime")
    row = summary_row(directory, run_sha, through, digest)
    replay = verify_replay(run, run_sha, directory, row, design, device, evaluate, recipe)
    publish(out / "replay.json", {
        "run_sha256": run_sha, "summary_sha256": digest, "epoch": through, "model": row["model"],
        **replay, "loss": row["validation"]["loss"],
        "command": [sys.executable, "-B", *sys.argv], "gpu_uuid": os.environ.get("IVT_GPU"),
    })


def fit_args(protocol, head, directory, previous, stop_step=None):
    args = [
        "--cache", protocol["cache"], "--train-sha256", protocol["train"], "--design-sha256",
        protocol["design"], "--kind", head, "--out", str(directory),
    ]
    if previous is not None:
        args += ["--extend-from", previous["directory"], "--parent-summary-sha256", previous["summary_sha256"]]
    if (directory / "run.json").exists():
        args += ["--resume"]
    if stop_step is not None:
        args += ["--stop-at", str(stop_step)]
    return args


class GpuWorker:
    def __init__(self, index, protocol, launcher_root):
        self.index, self.protocol = index, protocol
        (launcher_root / "jobs").mkdir(parents=True, exist_ok=True)
        self.jobs = launcher_root / "jobs"
        self.env = dict(os.environ, S0_RUNS=str(launcher_root))

    def certify(self, stage, directory, expected, *, stop_step=None):
        """Reject partial or failed launches, including an interruption after writing an output."""
        for file in sorted(self.jobs.glob("*/request.json"), reverse=True):
            run = file.parent
            req = read_json(file)
            cmd = req["cmd"]
            if (req["stage"] != stage or cmd[cmd.index("--out")+1] != str(directory)
                    or ("--stop-at" in cmd) != (stop_step is not None)):
                continue
            status = read_json(run / "exit.json")
            if (req["run_id"] != run.name or status["run_id"] != run.name or status["rc"] != 0
                    or status["conflict"] or stop_step is not None and cmd[cmd.index("--stop-at")+1] != str(stop_step)):
                raise ValueError(f"Failed or mismatched launcher at {run}")
            for name in ("request.json", "snapshot.json", "output.log", "tracked.diff", "monitor.csv", "pip.freeze"):
                item = run / name
                if status["files"][name] != [item.stat().st_size, sha_file(item)]:
                    raise ValueError(f"Launcher artifact changed: {item}")
            actual = json.loads((run / "output.log").read_bytes().splitlines()[-1])
            if actual != expected:
                raise ValueError(f"Launcher output does not bind result at {directory}")
            return dict(run_id=run.name, exit_sha256=sha_file(run / "exit.json"))
        raise ValueError(f"No launcher receipt for {directory}")

    def verify_observation(self, block, sidecar, step, external):
        if block.summary_sha256:
            summary = read_json(block.directory / "summary.json", block.summary_sha256)
            if external:
                import dispatch
                home = Path(os.environ["S0_RUNS"]).resolve()
                name = dispatch.verify_completion(home, block.directory, summary)
                return dict(primary=name, exit_sha256=sha_file(home/"jobs"/name/"exit.json"))
            return self.certify("fit4096", block.directory,
                                dict(summary, summary_sha256=block.summary_sha256))
        paused = dict(outcome="paused", state_sha256=block.state_sha256, step=step, run_sha256=block.run_sha256)
        return dict(pause=self.certify("fit4096", block.directory, paused, stop_step=step),
                    replay=self.certify("adaptive", sidecar, dict(sha256=block.evidence_sha256)))

    def fit(self, head, directory, previous, stop_step):
        subprocess.run([sys.executable, "-B", "gpu_run.py", str(self.index), "fit4096",
                        *fit_args(self.protocol, head, directory, previous, stop_step)],
                       cwd=HERE, env=self.env, check=True)
        time.sleep(2)

    def replay(self, directory, out, through, summary_sha256=None):
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-B", "gpu_run.py", str(self.index), "adaptive",
            "replay", "--cache", self.protocol["cache"], "--design", self.protocol["design"],
            "--directory", str(directory), "--out", str(out), "--epoch", str(through),
        ]
        if summary_sha256 is not None:
            cmd += ["--primary-summary", summary_sha256]
        subprocess.run(cmd, cwd=HERE, env=self.env, check=True)
        time.sleep(2)


def verify_group(observed, previous, protocol):
    keys = ("train", "design", "recipe", "schedule_sha256", "runtime", "training_census", "positive_weight")
    common = None
    for head, block in observed.items():
        run = block.run
        invariants = {key: run[key] for key in keys}
        parent = previous[head] if previous else None
        if (head != run["head"] or run["train"]["sha256"] != protocol["train"]
                or run["design"]["sha256"] != protocol["design"]
                or (common is not None and invariants != common)
                or (parent is None) != (run["parent"] is None)
                or (parent is not None and any(run["parent"][key] != value for key, value in parent.items()))):
            raise ValueError(f"mismatched training arms or predecessor: {block.directory}")
        common = invariants


def selection(block, directory, row):
    evidence = block.directory / "summary.json" if block.summary_sha256 else directory / "midpoint.json"
    return {
        **block.lineage, "model_directory": str(directory), "model": row["model"],
        "epoch": row["epoch"], "step": row["step"], "loss": row["validation"]["loss"],
        "logits_sha256": row["validation"]["logits_sha256"], "evidence": str(evidence),
        "evidence_sha256": block.evidence_sha256,
    }


def finish(root, decision, best, worker):
    selected = dict(best)
    for head, winner in best.items():
        if winner["summary_sha256"] is None or winner["epoch"] >= Recipe4096().epochs:
            continue
        out = root / "selected-replays" / head
        path = out / "replay.json"
        if not path.exists():
            worker.replay(Path(winner["directory"]), out, winner["epoch"], winner["summary_sha256"])
        replay = read_json(path)
        for key in ("run_sha256", "summary_sha256", "epoch", "model", "logits_sha256", "loss"):
            if replay[key] != winner[key]:
                raise ValueError("selected primary checkpoint replay disagrees with the decision")
        selected[head] = winner | {"replay": str(path), "replay_sha256": sha_file(path)}
        if isinstance(worker, GpuWorker):
            selected[head]["replay_receipt"] = worker.certify("adaptive", out, dict(sha256=sha_file(path)))
    result = {**decision, "selected": selected}
    publish(root / "final.json", result)
    return result


def schedule(root, protocol, worker, gate, *, through_epoch=None, recipe=Recipe4096()):
    """Fold immutable evidence, deciding only after all three heads reach a checkpoint."""
    history = {head: {"train": [], "valid": {}} for head in HEADS}
    candidates = {head: {} for head in HEADS}
    start, epoch, previous, five, prior_decision = 0, recipe.epochs, None, False, None
    while through_epoch is None or epoch <= through_epoch:
        if code_fingerprint() != protocol["code_sha256"]:
            raise ValueError("training source changed")
        block_end = start + (recipe.extension_epochs if start else recipe.epochs)
        observed = {}
        receipts = {}
        for head in HEADS:
            external = protocol["primary"].get(head) if not start else None
            directory = Path(external[0]) if external else root / "fit" / f"epoch-{block_end:03}" / head
            sidecar = root / "observations" / f"epoch-{epoch:03}" / head
            parent = previous[head] if previous else None
            if epoch == block_end:
                if external is None and not (directory / "summary.json").exists():
                    worker.fit(head, directory, parent, None)
            elif not (sidecar / "midpoint.json").exists():
                step = epoch * recipe.steps_per_epoch
                pointer = directory / "latest.json"
                if not pointer.exists() or read_json(pointer)["step"] < step:
                    worker.fit(head, directory, parent, step)
                worker.replay(directory, sidecar, epoch)
            observed[head] = collect(directory, epoch, sidecar, recipe=recipe, code=protocol["code_sha256"],
                                     pinned_summary=external[1] if external else None)
            if isinstance(worker, GpuWorker):
                receipts[head] = worker.verify_observation(observed[head], sidecar,
                                                           epoch * recipe.steps_per_epoch, external)
        verify_group(observed, previous, protocol)
        for head, block in observed.items():
            train = history[head]["train"]
            completed = len(train)
            train.extend(row["train_loss"] for row in block.train if row["epoch"] > completed)
            if len(train) != epoch:
                raise ValueError(f"training history failed to reach epoch {epoch}")
            for directory, row in block.validations:
                history[head]["valid"][row["epoch"]] = row["validation"]["loss"]
                candidates[head][row["epoch"]] = selection(block, directory, row)
        judgment = gate(history, previous_five=five)
        five = judgment["interval"] == 5
        best = {head: candidates[head][judgment["heads"][head]["epoch"]] for head in HEADS}
        decision = {
            "schema": SCHEMA, "epoch": epoch, "gate": judgment, "selected": best,
            "previous_decision_sha256": prior_decision,
            "receipts": receipts,
            "next_epoch": None if judgment["stop"] else epoch + judgment["interval"],
            "heads": {head: block.lineage | {"evidence_sha256": block.evidence_sha256}
                      for head, block in observed.items()},
        }
        prior_decision = publish(root / f"decision-{epoch:03}.json", decision)
        if judgment["stop"]:
            return finish(root, decision, best, worker)
        if epoch == block_end:
            previous = {head: block.lineage for head, block in observed.items()}
            start = epoch
        epoch = decision["next_epoch"]
    return {"schema": SCHEMA, "outcome": "budget-paused", "next_epoch": epoch}


def replay_command(opts):
    import torch
    from s0.materialized import load_split
    from s0.metrics4096 import evaluate

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("expose only the leased GPU to the replay worker")
    role = "design"
    design = fit4096.Split.from_cache(load_split(opts.cache, role, opts.design), Recipe4096().design_views)
    args = (opts.directory, opts.out, opts.epoch, design, torch.device("cuda:0"), evaluate)
    if opts.primary_summary:
        replay_primary(*args, opts.primary_summary)
    else:
        midpoint(*args)
    path = opts.out / ("replay.json" if opts.primary_summary else "midpoint.json")
    print(canonical(dict(sha256=sha_file(path))).decode(), end="")


def run_command(opts):
    root = opts.run_root.resolve()
    home = Path(os.environ["S0_RUNS"]).resolve()
    cache = opts.cache.resolve()
    inputs = {}
    for head, directory, digest in opts.primary or ():
        if head not in HEADS or head in inputs or not is_digest(digest):
            raise ValueError("supply exactly one valid pinned primary per head")
        inputs[head] = [str(Path(directory).resolve()), digest]
    if inputs and set(inputs) != set(HEADS):
        raise ValueError("supply all three pinned primary runs")
    protected = [home / name for name in ("formal", "jobs", "logs", "controls", "cache")]
    protected += [cache, *(Path(path) for path, _ in inputs.values()), HERE]
    if any(root == path or root in path.parents or path in root.parents for path in protected):
        raise ValueError("choose a separate output root, disjoint from the source and production run directories")
    if (not all(map(is_digest, (opts.train, opts.design)))
            or opts.through_epoch is not None and opts.through_epoch < Recipe4096().epochs):
        raise ValueError("pin both cache digests and allow all 20 initial epochs")
    protocol = {
        "schema": SCHEMA, "primary": inputs, "cache": str(cache), "train": opts.train, "design": opts.design,
        "code_sha256": code_fingerprint(), "controller_sha256": sha_file(Path(__file__)),
        "gate_sha256": sha_file(HERE / "valgate.py"),
    }
    if not opts.resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if opts.resume and not (root / "protocol.json").is_file():
            raise ValueError("resume requires the original frozen adaptive protocol")
        publish(root / "protocol.json", protocol)
        worker = GpuWorker(opts.gpu, protocol, root / "launcher")
        result = schedule(root, protocol, worker, training_interval, through_epoch=opts.through_epoch)
    print(canonical(result).decode(), end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--gpu", type=int, choices=range(8), required=True)
    run.add_argument("--cache", type=Path, required=True)
    run.add_argument("--run-root", type=Path, required=True)
    run.add_argument("--train", required=True)
    run.add_argument("--design", required=True)
    run.add_argument("--primary", nargs=3, action="append", metavar=("HEAD", "DIRECTORY", "SUMMARY_SHA256"))
    run.add_argument("--through-epoch", type=int)
    run.add_argument("--resume", action="store_true")
    replay = commands.add_parser("replay")
    for name in ("cache", "directory", "out"):
        replay.add_argument(f"--{name}", type=Path, required=True)
    replay.add_argument("--design", required=True)
    replay.add_argument("--epoch", type=int, required=True)
    replay.add_argument("--primary-summary")
    opts = parser.parse_args(argv)
    if opts.command == "run":
        run_command(opts)
    else:
        replay_command(opts)


if __name__ == "__main__":
    main()
