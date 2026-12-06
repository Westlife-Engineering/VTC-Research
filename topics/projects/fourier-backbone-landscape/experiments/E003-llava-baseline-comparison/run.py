"""Schedule disjoint 2080 Ti pairs and validate native lmms-eval outputs."""

import argparse
import csv
import getpass
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from assets import ASSETS, LMMS, REFCOCO, checkpoint, ready

HERE = Path(__file__).resolve().parent
LLAVA = HERE.parent / "E002-llava-fourier-budget-sweep"
sys.path.append(str(LLAVA))
from dispatch import reserve_card

ARMS = ("mqt", "tokenpacker", "visionzip", "cdpruner", "vanilla", "f144")
TASKS = {"gqa": 12578, "scienceqa_img": 2017, "ocrbench": 1000, "docvqa_val": 5349}
REC = "refcoco_val_offline_rec"
DEFAULT_OUTPUT = Path.home() / "vtc-runs/other-algorithms-baselines"
# 2026-12-05: the user lowered the output-partition floor from 30 GiB to 5 GiB.
DISK_FLOOR = 5 * 2**30
# The same day the user allowed benchmark units to join cards other users are computing on;
# timing units still need untouched cards. Every unit enforces its own 9,000 MiB floor at load,
# so a card may carry at most one of the other users' ~1 GiB jobs. Telemetry peaks are at most
# 9.3 GiB on the first card and 7.8 GiB on the second, except CDPruner's FP32 CLIP text tower
# (9.5 GiB sampled, 9.7 GiB once by nvidia-smi): its first card keeps 9,900 MiB free, which
# admits one ~1 GiB job of theirs but not the ~1.25 GiB ones.
NEED = (9050, 9050)
NEED_CDP = (9900, 9050)
# A shared card can gain a second foreign job between pairing and loading, which fails the
# unit's own memory check within seconds. Such units get another turn before the run ends.
TRIES = 3


@dataclass(frozen=True)
class Unit:
    arm: str
    kind: str
    counts: dict
    chunk: str = ""
    limit: int = 0

    @property
    def name(self):
        return f"{self.arm}/{self.kind}" + (f"-{self.chunk}" if self.chunk else "")


def next_available_unit(queue, active_arms):
    return next((idx for idx, unit in enumerate(queue) if unit.arm not in active_arms), None)


def gpu_query(field, values):
    lines = subprocess.check_output(
        ["nvidia-smi", f"--query-{field}={values}", "--format=csv,noheader,nounits"], text=True, timeout=10
    )
    return [tuple(x.strip() for x in line) for line in csv.reader(lines.splitlines())]


def card_state(allowed):
    """(index, uuid, free MiB, used by other users) for allowed 2080 Ti cards without our own processes."""
    users = dict(row.split(None, 1) for row in
                 subprocess.check_output(["ps", "-eo", "pid,user"], text=True, timeout=10).splitlines()[1:])
    theirs, ours = set(), set()
    for uuid, pid in gpu_query("compute-apps", "gpu_uuid,pid"):
        (ours if users.get(pid) == getpass.getuser() else theirs).add(uuid)
    cards = []
    for index, uuid, available, name in gpu_query("gpu", "index,uuid,memory.free,name"):
        if int(index) in allowed and uuid not in ours and "2080 Ti" in name:
            cards.append((int(index), uuid, int(available), uuid in theirs))
    return cards


def fits(pair, need):
    return all(free >= want for (_, _, free, _), want in zip(pair, need))


def pair_up(cards, share, need=NEED):
    """Disjoint (index, uuid) pairs, lower PCIe group first, untouched cards ahead of joined ones.
    `share` lets a unit join cards other users are computing on."""
    pairs, spare = [], []
    for group in (range(5), range(5, 10)):
        members = sorted(card for card in cards if card[0] in group)
        alone = [card for card in members if not card[3]]
        joined = [card for card in members if card[3]] if share else []
        while len(alone) >= 2:
            pairs.append((alone.pop(0), alone.pop(0)))
        while alone and joined:
            pairs.append((alone.pop(0), joined.pop(0)))
        while len(joined) >= 2:
            a, b = joined.pop(0), joined.pop(0)
            pairs.append((a, b))
        spare += alone[:1] + joined[:1]
    if len(spare) >= 2:
        pairs.append((spare[0], spare[1]))
    out = []
    for a, b in pairs:
        # An asymmetric need prefers the roomier card first.
        for first, second in ((a, b), (b, a)):
            if fits((first, second), need):
                out.append(((first[0], first[1]), (second[0], second[1])))
                break
    return out


def idle_pairs(allowed, share=False, need=NEED):
    return pair_up(card_state(allowed), share, need)


def command(unit, folder, opts):
    if unit.kind == "profile":
        return [sys.executable, "-B", str(HERE / "profile_baselines.py"), unit.arm, str(folder),
                "--budget", str(opts.budget), "--repeats", str(opts.repeats)]
    budget = 144 if unit.arm in ("tokenpacker", "f144", "vanilla") else opts.budget
    cmd = [sys.executable, "-B", "-u", str(HERE / "baseline_entry.py"),
           "--model", "llava", "--model_args",
           f"arm={unit.arm},budget={budget},conv_template=vicuna_v1,attn_implementation=sdpa,use_cache=true",
           "--tasks", ",".join(unit.counts), "--batch_size", "1", "--log_samples",
           "--output_path", str(folder)]
    if unit.chunk:
        cmd += ["--include_path", str(REFCOCO / "inputs" / unit.chunk)]
    if unit.limit:
        cmd += ["--limit", str(unit.limit)]
    return cmd


def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def validate(unit, folder):
    if unit.kind == "profile":
        outcome = json.loads((folder / "profile.json").read_text())
        assert {r["new_tokens"] for r in outcome["records"] if r["mode"] == "clean"} == {1, 16, 64}
        return outcome
    rows = read_lines(folder / "trace.jsonl")
    indexed = {}
    for row in rows:
        key = (row["task"], row["doc_id"])
        if key in indexed:
            raise ValueError(f"Duplicate trace {key}")
        if unit.limit and row["verified_steps"] < 1:
            raise ValueError(f"No KV verification for {key}")
        indexed[key] = row
    if len(indexed) != sum(unit.counts.values()):
        raise ValueError(f"Expected {sum(unit.counts.values())} traces, got {len(indexed)}")
    result_file, = folder.rglob("*_results.json")
    raw = json.loads(result_file.read_text())["results"]
    scores = {}
    signatures = {}
    for task, n in unit.counts.items():
        path, = folder.rglob(f"*_samples_{task}.jsonl")
        samples = read_lines(path)
        ids = [s["doc_id"] for s in samples]
        if len(samples) != n or len(set(ids)) != n or set(ids) != {i for k, i in indexed if k == task}:
            raise ValueError(f"{task}: bad result/trace coverage")
        columns = {key: val for key, val in raw[task].items() if isinstance(val, (float, int)) and "_stderr" not in key}
        if not columns:
            raise ValueError(f"No scores for {task}")
        scores[task] = {"n": n, "metrics": columns,
                        "empty_answers": sum(not str(r["filtered_resps"][0]).strip() for r in samples)}
        pieces = []
        for sample in sorted(samples, key=lambda r: r["doc_id"]):
            trace = indexed[task, sample["doc_id"]]
            pieces.append([sample["doc_id"], sample["target"], trace["source_rgb"], trace["pixels"],
                           trace["prompt"], trace["mask"], trace["max_new_tokens"]])
        signatures[task] = hashlib.sha256(json.dumps(pieces, sort_keys=True).encode()).hexdigest()
    return {"scores": scores, "paired_inputs": signatures, "observed": len(rows)}


def unit_list(opts):
    if opts.mode in ("smoke", "refcoco"):
        manifest = json.loads((REFCOCO / "inputs/manifest.json").read_text())
        blocks = {x["key"]: x["n"] for x in manifest}
    units = []
    for arm in opts.arms:
        if opts.mode == "smoke":
            cap = opts.samples
            units.append(Unit(arm, "smoke", dict.fromkeys(opts.tasks + [REC], cap), "000", cap))
        elif opts.mode == "quality":
            units.append(Unit(arm, "quality-" + "-".join(opts.tasks), {t: TASKS[t] for t in opts.tasks}))
        elif opts.mode == "refcoco":
            for key in opts.chunks or blocks:
                units.append(Unit(arm, "refcoco", {REC: blocks[key]}, key))
        else:
            units.append(Unit(arm, "profile", {}))
    if opts.mode == "smoke":
        units.extend(Unit(arm, "profile", {}) for arm in opts.arms)
    return units


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def write(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def fingerprints():
    # Units never import the scheduler, so editing it must not retire accepted results.
    paths = sorted(p for p in HERE.glob("*.py") if p.name != "run.py")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def matches(done, signature):
    """Compare resume signatures, ignoring the scheduler hash stored by earlier records."""
    legacy = dict(done, sources={k: v for k, v in done["sources"].items() if k != "run.py"})
    return legacy == signature


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "quality", "refcoco", "profile"))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS[:4]))
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--chunks", nargs="+")
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(10)))
    parser.add_argument("--budget", type=int, default=144)
    parser.add_argument("--samples", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--parallel", type=int, choices=range(1, 6), default=5)
    parser.add_argument("--wait-minutes", type=float, default=20)
    parser.add_argument("--timeout-minutes", type=float, default=60)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    opts = parser.parse_args()
    opts.arms = list(dict.fromkeys(opts.arms))
    opts.tasks = list(dict.fromkeys(opts.tasks))
    if opts.mode == "smoke" and (opts.timeout_minutes > 60 or not 1 <= opts.repeats <= 3):
        parser.error("This short-run plan allows up to 60 minutes and 3 timing repeats")
    opts.gpus = sorted(set(opts.gpus))
    if len(opts.gpus) < 2 or not set(opts.gpus) <= set(range(10)):
        parser.error("--gpus must list at least two gpu39 indices in 0–9")
    if opts.mode == "profile" and opts.repeats > 3 and (len(opts.gpus) != 2 or opts.parallel != 1):
        parser.error("Formal profiles require --gpus with two indices and --parallel 1")
    if opts.timeout_minutes <= 0 or opts.repeats <= 0 or opts.wait_minutes <= 0:
        parser.error("Times and repeats must be positive")
    opts.output = opts.output.expanduser().resolve()
    if not opts.output.is_relative_to(DEFAULT_OUTPUT.resolve()):
        parser.error(f"--output must be under {DEFAULT_OUTPUT}")
    opts.output.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(opts.output).free < DISK_FLOOR:
        raise RuntimeError("Less than 5 GiB free on output partition")
    for arm in opts.arms:
        ready(arm)
    pins = fingerprints()
    queue = unit_list(opts)
    profile_uuids = None
    if len(opts.gpus) == 2 and opts.mode in ("smoke", "profile"):
        visible = {int(index): uuid for index, uuid in gpu_query("gpu", "index,uuid")}
        profile_uuids = [visible[index] for index in opts.gpus]
    results = {}
    active = {}
    tries = {}
    began = time.monotonic()
    last_progress = began
    done_count = len(queue)
    busy_arms = lambda: {unit.arm for _, _, _, unit, _, _ in active.values()}

    def signature_of(unit):
        budget = 144 if unit.arm in ("tokenpacker", "f144", "vanilla") else opts.budget
        signature = {"sources": pins, "weight": str(checkpoint(unit.arm).resolve()),
                     "lmms_eval": LMMS, "counts": unit.counts, "budget": budget,
                     "repeats": opts.repeats if unit.kind == "profile" else None}
        if unit.kind == "profile":
            signature["fixed_gpu_uuids"] = profile_uuids
        return signature

    def next_due():
        """(index, unit) of the first queued unit that is not running under its arm and not accepted."""
        while queue:
            index = next_available_unit(queue, busy_arms())
            if index is None:
                break
            unit = queue[index]
            previous = opts.output / unit.name / "done.json"
            if previous.is_file():
                completed = json.loads(previous.read_text())
                if matches(completed["signature"], signature_of(unit)):
                    results[unit.name] = completed
                    queue.pop(index)
                    continue
            return index, unit
        return None, None

    def launch(index, pair, locks):
        nonlocal last_progress
        unit = queue.pop(index)
        attempt = opts.output / unit.name / str(time.time_ns())
        attempt.mkdir(parents=True)
        env = os.environ.copy()
        pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = os.pathsep.join((str(LLAVA), pythonpath)) if pythonpath else str(LLAVA)
        for name in ("WORLD_SIZE", "LOCAL_RANK", "RANK", "MASTER_PORT", "MASTER_ADDR", "ACCELERATE_USE_CPU"):
            env.pop(name, None)
        env.update(CUDA_VISIBLE_DEVICES=",".join(device for _, device in pair),
                   PYTHONDONTWRITEBYTECODE="1", VTC_TRACE=str(attempt / "trace.jsonl"),
                   VTC_ATTEMPT=str(attempt), OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1",
                   HF_DATASETS_OFFLINE="1", HF_EVALUATE_OFFLINE="1",
                   BASELINE_VERIFY_KV="1" if opts.mode == "smoke" else "0")
        meta = dict(unit=unit.name, arm=unit.arm, chunk=unit.chunk, signature=signature_of(unit),
                    command=command(unit, attempt, opts), cards=[i for i, _ in pair],
                    uuids=[u for _, u in pair], started=time.time())
        write(attempt / "started.json", meta)
        log = (attempt / "run.log").open("wb", buffering=0)
        proc = subprocess.Popen(meta["command"], env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        active[unit.name] = (proc, log, locks, unit, attempt, meta)
        print(f"STARTED {unit.name} pair={meta['cards']} log={attempt / 'run.log'}", flush=True)
        last_progress = time.monotonic()

    # Keep raw output separate even when resuming an identical unit.
    try:
        while queue or active:
            if time.monotonic() - began >= opts.timeout_minutes * 60:
                raise TimeoutError("Execution window expired")
            if shutil.disk_usage(opts.output).free < DISK_FLOOR:
                raise RuntimeError("Output partition crossed its free-space floor")
            for key, (proc, stream, locks, unit, attempt, meta) in list(active.items()):
                if proc.poll() is None:
                    continue
                stream.close()
                del active[key]
                if proc.returncode == 0:
                    try:
                        payload = validate(unit, attempt)
                        outcome = dict(meta, **payload, path=str(attempt), state="passed", ended=time.time())
                        write(attempt.parent / "done.json", outcome)
                    except Exception as err:
                        outcome = dict(meta, state="failed", path=str(attempt), error=str(err))
                else:
                    outcome = dict(meta, state="failed", path=str(attempt), exit_code=proc.returncode)
                results[key] = outcome
                retry = False
                if outcome["state"] == "failed":
                    write(attempt / "failed.json", outcome)
                    tries[unit.name] = tries.get(unit.name, 0) + 1
                    retry = tries[unit.name] < TRIES
                    if retry:
                        queue.append(unit)
                print(f"{outcome['state'].upper()} {key} {attempt}" + (f" requeued, try "
                      f"{tries[unit.name]}/{TRIES}" if retry else ""), flush=True)
                last_progress = time.monotonic()
                # The next unit takes this pair while its locks are still held, so a serial timed
                # queue keeps its card pair from one arm to the next.
                pair = tuple(zip(meta["cards"], meta["uuids"]))
                index, following = next_due()
                if following is not None and pair in idle_pairs(
                        set(opts.gpus), following.kind != "profile",
                        NEED_CDP if following.arm == "cdpruner" else NEED):
                    launch(index, pair, locks)
                    locks = []
                for lock in locks:
                    lock.close()
            while queue and len(active) < opts.parallel:
                index, unit = next_due()
                if unit is None:
                    break
                sharing = unit.kind != "profile"
                need = NEED_CDP if unit.arm == "cdpruner" else NEED
                for pair in idle_pairs(set(opts.gpus), sharing, need):
                    locks = []
                    for _, device in pair:
                        lock = reserve_card(DEFAULT_OUTPUT / ".gpu-locks", device)
                        if lock is None:
                            break
                        locks.append(lock)
                    if len(locks) == 2 and pair in idle_pairs(set(opts.gpus), sharing, need):
                        launch(index, pair, locks)
                        break
                    for lock in locks:
                        lock.close()
                else:
                    break
            if queue and not active and time.monotonic() - last_progress >= opts.wait_minutes * 60:
                raise TimeoutError("No empty 2080 Ti pair within the GPU wait window")
            if queue or active:
                time.sleep(5)
    finally:
        for proc, log, locks, unit, attempt, meta in active.values():
            stop(proc)
            log.close()
            for lock in locks:
                lock.close()
            results[unit.name] = dict(meta, state="interrupted", path=str(attempt))
        write(opts.output / "summary.json", {"planned": done_count, "results": list(results.values())})
    if any(r["state"] != "passed" for r in results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
