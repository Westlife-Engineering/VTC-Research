"""Schedule independent single-3090 S0 extensions behind the existing common gate."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import time

import blocks
import gpu_run
from analysis4096.triggers import audit
from s0.records import canonical, code_fingerprint, read_json, sha_file


def check_protocol(home, epoch, digest):
    root = home / "formal"
    protocol = read_json(root / "protocol.json")
    if (epoch < 20 or epoch % 10 or (root / "final.json").exists()
            or protocol["minimum_drop"] != blocks.MIN_DROP or protocol["heads"] != list(blocks.HEADS)
            or protocol["controller_sha256"] != sha_file(Path(blocks.__file__))
            or protocol["code_sha256"] != code_fingerprint()):
        raise ValueError("Continuation must match an unfinished original S0 protocol")
    if any(int(path.stem.split("-")[1]) > epoch for path in root.glob("decision-*.json")):
        raise ValueError("Resume from the most recent verified common decision")
    previous = read_json(root / f"decision-{epoch:03d}.json", digest)
    if previous["epoch"] != epoch or previous["next_epoch"] != (epoch+10 if previous["extend"] else None):
        raise ValueError("Invalid continuation decision")
    control = audit(root, epoch, digest)
    parent = read_json(root/f"decision-{epoch-10:03d}.json") if epoch > 20 else None
    for head in blocks.HEADS:
        folder = root / f"epoch-{epoch:03d}" / head
        prior = parent["heads"][head] if parent else None
        item = blocks.collect(folder, protocol["train"], protocol["design"], prior)
        if item[-1] != previous["heads"][head]["summary_sha256"]:
            raise ValueError("Mismatch between previous decision and completed head")
        verify_completion(home, folder, item[2])
    (home / "controls").mkdir(exist_ok=True)
    blocks.save(home / "controls" / f"through-{epoch}.json", control)
    return protocol, previous


def args_for(home, protocol, previous, head):
    end = previous["next_epoch"]
    if (not previous["extend"] or end != previous["epoch"] + 10
            or head not in blocks.HEADS or code_fingerprint() != protocol["code_sha256"]):
        raise ValueError("Extension request does not match the locked training recipe")
    parent = previous["heads"][head]
    out = home / "formal" / f"epoch-{end:03d}" / head
    before = out.parent.parent / f"epoch-{end-10:03d}" / head
    if str(before) != parent["directory"] or sha_file(before/"summary.json") != parent["summary_sha256"]:
        raise ValueError("Predecessor changed")
    args = ["--cache", str(home/"cache"), "--train-sha256", protocol["train"],
            "--design-sha256", protocol["design"], "--kind", head, "--out", str(out),
            "--extend-from", parent["directory"], "--parent-summary-sha256", parent["summary_sha256"]]
    if (out/"run.json").exists():
        args.append("--resume")
    return out, args


def verify_completion(home, out, summary):
    """A summary written just before a launcher failure is not a successful attempt."""
    for req in sorted((home/"jobs").glob("*/request.json"), reverse=True):
        folder = req.parent
        if not (folder/"exit.json").is_file():
            continue
        request = read_json(req)
        cmd = request["cmd"]
        if request["stage"] != "fit4096" or cmd[cmd.index("--out")+1] != str(out):
            continue
        exit_record = read_json(folder/"exit.json")
        if (exit_record["rc"] or exit_record["conflict"]
                or request["run_id"] != folder.name or exit_record["run_id"] != folder.name):
            break
        for name in ("request.json", "output.log", "monitor.csv", "snapshot.json", "pip.freeze", "tracked.diff"):
            file = folder / name
            if exit_record["files"][name] != [file.stat().st_size, sha_file(file)]:
                raise ValueError(f"Launcher file changed: {file}")
        expected = summary | {"summary_sha256": sha_file(out/"summary.json")}
        if json.loads((folder/"output.log").read_bytes().splitlines()[-1]) == expected:
            return folder.name
        break
    raise ValueError(f"Missing a successful launcher receipt for {out}")


def fit(home, protocol, previous, head, gpu):
    out, args = args_for(home, protocol, previous, head)
    if not (out/"summary.json").exists():
        with (gpu_run.RUNS/f"gpu-{gpu}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            rc = gpu_run.launch(gpu, "fit4096", args)
            if rc:
                raise RuntimeError(f"{head} GPU {gpu} S0 exit {rc}")
    item = blocks.collect(out, protocol["train"], protocol["design"], previous["heads"][head])
    job = verify_completion(home, out, item[2])
    print("HEAD", head, previous["next_epoch"], item[-1], job, flush=True)
    return item


def group(home, protocol, previous, devices):
    if (len(devices) != len(blocks.HEADS) or len(set(devices)) != len(devices)
            or any(index not in range(8) for index in devices)):
        raise ValueError("Assign one different physical GPU to each head")
    with ThreadPoolExecutor(max_workers=len(devices)) as workers:
        tasks = {head: workers.submit(fit, home, protocol, previous, head, gpu)
                 for head, gpu in zip(blocks.HEADS, devices, strict=True)}
        observed = {head: task.result() for head, task in tasks.items()}
    return blocks.decision(previous["next_epoch"], observed, protocol["code_sha256"])


def extend(home, epoch, digest, devices):
    protocol, previous = check_protocol(home, epoch, digest)
    root = home/"formal"
    print("SCHEDULE", dict(zip(blocks.HEADS, devices, strict=True)), epoch, digest,
          sha_file(Path(__file__)), sha_file(Path(gpu_run.__file__)), flush=True)
    if not previous["extend"]:
        # The terminal decision was published but its control check or final copy was interrupted.
        blocks.save(root/"final.json", previous)
        return
    while previous["extend"]:
        if code_fingerprint() != protocol["code_sha256"]:
            raise RuntimeError("Training package changed")
        result = group(home, protocol, previous, devices)
        end = result["epoch"]
        decision = root / f"decision-{end:03d}.json"
        blocks.save(decision, result)
        fingerprint = sha_file(decision)
        print("DECISION", canonical(result).decode(), flush=True)
        report = audit(root, end, fingerprint)
        blocks.save(home / "controls" / f"through-{end}.json", report)
        print("CONTROL", end, "expanded", report["expanded"], "reduced_lr", report["reduced_lr"],
              "decision_sha256", fingerprint, flush=True)
        if not result["extend"]:
            blocks.save(root/"final.json", result)
        else:
            time.sleep(2)
        previous = result


def guard_controller():
    """The original driver holds its project lock only while running each child."""
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            if proc.stat().st_uid != os.getuid() or (proc/"cwd").resolve(strict=True) != gpu_run.HERE:
                continue
            argv = (proc/"cmdline").read_bytes().split(b"\0")
        except (OSError, RuntimeError):
            continue
        if any(arg in {b"blocks.py", b"./blocks.py", os.fsencode(gpu_run.HERE/"blocks.py")}
               for arg in argv):
            raise RuntimeError(f"Original training controller is still present: {proc}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epoch", type=int, required=True)
    p.add_argument("--decision-sha256", required=True)
    p.add_argument("--gpus", type=int, nargs=3, required=True)
    args = p.parse_args()
    if not __debug__ or Path.cwd().resolve() != gpu_run.HERE:
        p.error("Execute in the experiment directory with assertions enabled")
    with (gpu_run.HOME/"single-gpu.lock").open("a") as single:
        # Block other single-stage or multi-head controllers across the common gate.
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        guard_controller()
        extend(gpu_run.HOME, args.epoch, args.decision_sha256, args.gpus)


if __name__ == "__main__":
    main()
