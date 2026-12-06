"""Run one diagnostics unit on the RTX 2080 Ti cards of gpu39.

The unit is lmms-eval with ``--model diag`` (diag_entry.py). Cards are chosen from the allowed
indices and reserved through the same lock directory as run.py.

Placement (DIAGNOSTICS-PLAN-GPU39.md): every task first uses the accepted 16/16 pair, on cards
without any process or, with ``--share`` (co-tenancy rule accepted on 2026-12-05 for quality units),
next to at most one other user's job per card when the accepted free-memory floors hold (9,050 MiB
per card, 9,900 MiB on CDPruner's first card). Only when no pair is that free, or an attempt on a
pair aborts for memory, the 32 LLM layers are spread over four cards (``2,10,10,10``, 5,300 MiB free
each, same FP16 weights and kernels); ``--split 2,10,10,10`` starts there directly. All ten cards
may be used (user, CLI 2026-12-06 15:45; attempts before 15:45 were limited to four cards).

Before a placement carries the formal run of a unit, three documents are generated on it with the
original configuration replayed and compared with the archive; the formal run follows only when
that passes. An attempt that aborts for memory after producing trace rows is continued from the
missing documents (diag_resume.py); one that produced nothing is repeated on the next placement.
Every attempt is appended to the GPU-time ledger and, when its outputs are complete, goes through
the acceptance checks of its unit before it counts as passed.
"""

import argparse
import csv
import getpass
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent.parent / "fourier-llava"))

import diag_common as common  # noqa: E402
import diag_resume  # noqa: E402
from dispatch import reserve_card  # noqa: E402

PY = Path.home() / "vtc-envs/fourier-llava/env/bin/python"
LOCKS = common.RUNS / ".gpu-locks"
LEDGER = common.RUNS / "diag-gpu-ledger.jsonl"
FLOOR = 5 * 2**30
CARD_BUDGET = 10
QUAD = "2,10,10,10"
QUAD_NEED = (5300,) * 4
PAIR = "16/16"
IDLE_NEED = (9050, 9050)
PRE_DOCUMENTS = 3
UNITS = {
    "refcoco-cdpruner": dict(arm="cdpruner", mode="sparse", inputs=common.INPUTS / "refcoco",
                             plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner",
                             need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip": dict(arm="visionzip", mode="rpme", inputs=common.INPUTS / "refcoco",
                              plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip",
                              need=IDLE_NEED, accept="diag_accept_refcoco"),
    "scienceqa-crop": dict(arm="vanilla", mode="crop", inputs=common.INPUTS / "scienceqa", plan="plan.json",
                           root=common.RUNS / "diag-scienceqa-vanilla-crop", need=IDLE_NEED,
                           accept="diag_accept_scienceqa"),
    # Supplementary units (user, CLI 2026-12-06 16:30: resolve what the first pass left uncertain).
    "refcoco-cdpruner-control": dict(arm="cdpruner", mode="control", inputs=common.INPUTS / "refcoco",
                                     plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-control",
                                     need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-cdpruner-rpme": dict(arm="cdpruner", mode="rpme", inputs=common.INPUTS / "refcoco",
                                  plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-rpme",
                                  need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip-control": dict(arm="visionzip", mode="control", inputs=common.INPUTS / "refcoco",
                                      plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-control",
                                      need=IDLE_NEED, accept="diag_accept_refcoco"),
    "refcoco-visionzip-clip": dict(arm="visionzip", mode="clip", inputs=common.INPUTS / "refcoco",
                                   plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-clip",
                                   need=IDLE_NEED, accept="diag_accept_refcoco"),
    "scienceqa-pad": dict(arm="vanilla", mode="control", inputs=common.INPUTS / "scienceqa", plan="plan.json",
                          root=common.RUNS / "diag-scienceqa-vanilla-pad", need=IDLE_NEED,
                          accept="diag_accept_scienceqa"),
    "scienceqa-crop-eager": dict(arm="vanilla", mode="crop", attention="eager", inputs=common.INPUTS / "scienceqa",
                                 plan="plan.json", root=common.RUNS / "diag-scienceqa-vanilla-crop-eager",
                                 need=IDLE_NEED, accept="diag_accept_scienceqa"),
    "scienceqa-pad-eager": dict(arm="vanilla", mode="control", attention="eager", inputs=common.INPUTS / "scienceqa",
                                plan="plan.json", root=common.RUNS / "diag-scienceqa-vanilla-pad-eager",
                                need=IDLE_NEED, accept="diag_accept_scienceqa"),
    "scienceqa-official": dict(arm="vanilla", mode="crop", inputs=common.INPUTS / "scienceqa-official",
                               plan="plan.json", root=common.RUNS / "diag-scienceqa-official", need=IDLE_NEED,
                               accept="diag_accept_official"),
    "scienceqa-official-eager": dict(arm="vanilla", mode="crop", attention="eager",
                                     inputs=common.INPUTS / "scienceqa-official", plan="plan.json",
                                     root=common.RUNS / "diag-scienceqa-official-eager", need=IDLE_NEED,
                                     accept="diag_accept_official"),
    "scienceqa-square-eager": dict(arm="vanilla", mode="control", attention="eager",
                                   inputs=common.INPUTS / "scienceqa-square", plan="plan.json",
                                   root=common.RUNS / "diag-scienceqa-square-eager", need=IDLE_NEED,
                                   accept="diag_accept_square"),
    # Completion units (2026-12-06 17:25): the first-pass intervention cells rerun with the final entry code,
    # and the two missing cells of the token set x position scheme table.
    "refcoco-cdpruner-sparse-recheck": dict(arm="cdpruner", mode="sparse", inputs=common.INPUTS / "refcoco",
                                            plan="plan-cdpruner.json",
                                            root=common.RUNS / "diag-refcoco-cdpruner-sparse-recheck",
                                            need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip-rpme-recheck": dict(arm="visionzip", mode="rpme", inputs=common.INPUTS / "refcoco",
                                           plan="plan-visionzip.json",
                                           root=common.RUNS / "diag-refcoco-visionzip-rpme-recheck",
                                           need=IDLE_NEED, accept="diag_accept_refcoco"),
    "refcoco-cdpruner-clip": dict(arm="cdpruner", mode="clip", inputs=common.INPUTS / "refcoco",
                                  plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-clip",
                                  need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip-sparse": dict(arm="visionzip", mode="sparse", inputs=common.INPUTS / "refcoco",
                                     plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-sparse",
                                     need=IDLE_NEED, accept="diag_accept_refcoco"),
    # shuffle (18:50): the true positions as a set in a random order; separates the correspondence from the spread
    "refcoco-cdpruner-shuffle": dict(arm="cdpruner", mode="shuffle", inputs=common.INPUTS / "refcoco",
                                     plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-shuffle",
                                     need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip-shuffle": dict(arm="visionzip", mode="shuffle", inputs=common.INPUTS / "refcoco",
                                      plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-shuffle",
                                      need=IDLE_NEED, accept="diag_accept_refcoco"),
    # spread (18:50): distinct positions over the whole original range, ascending
    "refcoco-cdpruner-spread": dict(arm="cdpruner", mode="spread", inputs=common.INPUTS / "refcoco",
                                    plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-spread",
                                    need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip-spread": dict(arm="visionzip", mode="spread", inputs=common.INPUTS / "refcoco",
                                     plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-spread",
                                     need=IDLE_NEED, accept="diag_accept_refcoco"),
    # uniform (19:20): the kept sequence stretched evenly over the original range, ascending
    "refcoco-cdpruner-uniform": dict(arm="cdpruner", mode="uniform", inputs=common.INPUTS / "refcoco",
                                     plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-uniform",
                                     need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip-uniform": dict(arm="visionzip", mode="uniform", inputs=common.INPUTS / "refcoco",
                                      plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-uniform",
                                      need=IDLE_NEED, accept="diag_accept_refcoco"),
    # anchors (2026-12-06 evening): VisionZip with its true positions, each contextual token reduced to its
    # anchor's own feature (the mean of the assigned patches removed); paired with refcoco-visionzip-clip
    "refcoco-visionzip-anchors": dict(arm="visionzip", mode="anchors", inputs=common.INPUTS / "refcoco",
                                      plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-anchors",
                                      need=IDLE_NEED, accept="diag_accept_refcoco"),
    "scienceqa-crop-recheck": dict(arm="vanilla", mode="crop", inputs=common.INPUTS / "scienceqa", plan="plan.json",
                                   root=common.RUNS / "diag-scienceqa-vanilla-crop-recheck", need=IDLE_NEED,
                                   accept="diag_accept_scienceqa"),
    # gap / tail (17:35): the text and decode numbering of the true-position schemes, with the visual
    # tokens numbered contiguously again; separates the numbering after the image from the visual positions.
    "refcoco-cdpruner-gap": dict(arm="cdpruner", mode="gap", inputs=common.INPUTS / "refcoco",
                                 plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-gap",
                                 need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-cdpruner-tail": dict(arm="cdpruner", mode="tail", inputs=common.INPUTS / "refcoco",
                                  plan="plan-cdpruner.json", root=common.RUNS / "diag-refcoco-cdpruner-tail",
                                  need=(9900, 9050), accept="diag_accept_refcoco"),
    "refcoco-visionzip-gap": dict(arm="visionzip", mode="gap", inputs=common.INPUTS / "refcoco",
                                  plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-gap",
                                  need=IDLE_NEED, accept="diag_accept_refcoco"),
    "refcoco-visionzip-tail": dict(arm="visionzip", mode="tail", inputs=common.INPUTS / "refcoco",
                                   plan="plan-visionzip.json", root=common.RUNS / "diag-refcoco-visionzip-tail",
                                   need=IDLE_NEED, accept="diag_accept_refcoco"),
}
CODE = ("diag_entry.py", "diag_common.py", "diag_run.py", "diag_resume.py", "diag_accept_refcoco.py",
        "diag_accept_scienceqa.py", "diag_accept_official.py", "diag_accept_square.py")
RETRYABLE = ("GPU free-memory floor", "OutOfMemoryError", "CUDA out of memory")


def query(kind, fields):
    out = subprocess.check_output(["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
                                  text=True, timeout=15)
    return [tuple(x.strip() for x in row) for row in csv.reader(out.splitlines())]


def cards_state(indices):
    """Per requested card: index, uuid, free MiB, other users' processes, our processes."""
    users = dict(row.split(None, 1) for row in
                 subprocess.check_output(["ps", "-eo", "pid,user"], text=True, timeout=15).splitlines()[1:])
    mine = getpass.getuser()
    jobs = {}
    for uuid, pid in query("compute-apps", "gpu_uuid,pid"):
        jobs.setdefault(uuid, []).append((pid, users.get(pid, "?") == mine))
    out = []
    for index, uuid, free, name in query("gpu", "index,uuid,memory.free,name"):
        if int(index) in indices:
            here = jobs.get(uuid, [])
            out.append(dict(index=int(index), uuid=uuid, free=int(free), name=name,
                            foreign=[pid for pid, own in here if not own], ours=[pid for pid, own in here if own]))
    return sorted(out, key=lambda card: card["index"])


def pick(state, count, need, share):
    """Admissible cards right now, cards without any process first; None when there is no set."""
    usable = [c for c in state if not c["ours"] and (not c["foreign"] or (share and len(c["foreign"]) == 1))]
    if len(usable) < count:
        return None
    usable.sort(key=lambda c: (bool(c["foreign"]), -c["free"], c["index"]))
    chosen = usable[:count]
    if all(c["free"] >= want for c, want in zip(chosen, need)):
        return chosen
    if len(set(need)) > 1:
        # CDPruner's first card carries the FP32 text tower: pair the roomiest card with any other.
        for first in usable:
            if first["free"] >= need[0]:
                second = next((c for c in usable if c is not first and c["free"] >= need[1]), None)
                if second:
                    return [first, second]
    return None


def lock(cards):
    """Lock the cards; returns (locks held, cards another launcher holds)."""
    locks, blocked = [], []
    for card in cards:
        handle = reserve_card(LOCKS, card["uuid"])
        if handle is None:
            blocked.append(card)
        else:
            locks.append(handle)
    if blocked:
        for handle in locks:
            handle.close()
        return None, blocked
    return locks, []


def acquire(opts, unit, policy, began):
    """Cards under the placement policy: the 16/16 pair first, four cards once no pair has the memory."""
    since = time.monotonic()
    while True:
        state = cards_state(opts.gpus)
        if len(state) < 2 or any("2080 Ti" not in c["name"] for c in state):
            raise SystemExit("Requested cards are not 2080 Ti")
        seen = [(c["index"], c["free"], len(c["foreign"])) for c in state]
        if policy["forced"] is None:
            if pick(state, 2, unit["need"], opts.share) is None:  # memory, not our other units, blocks the pair
                if time.monotonic() - since >= opts.pair_minutes * 60:
                    policy["forced"] = QUAD
                    print(f"No 16/16 pair with the accepted free memory for {opts.pair_minutes} minutes; "
                          f"switching to four cards. Free MiB and other users' processes per card: {seen}",
                          flush=True)
            else:
                since = time.monotonic()
        free = CARD_BUDGET - len({c["uuid"] for c in cards_state(range(256)) if c["ours"]})
        offers = [(QUAD, 4, QUAD_NEED)] if policy["forced"] else [(None, 2, unit["need"])]
        for placement, count, need in offers:
            pool = state
            for _ in range(count + 1):  # cards locked by another launcher drop out of the pool
                found = pick(pool, count, need, opts.share) if count <= free else None
                if not found:
                    break
                locks, blocked = lock(found)
                if not blocked:
                    fresh = {c["index"]: c for c in cards_state([c["index"] for c in found])}
                    return [fresh[c["index"]] for c in found], locks, placement
                pool = [c for c in pool if c["uuid"] not in {b["uuid"] for b in blocked}]
        if time.monotonic() - began >= opts.wait_minutes * 60:
            raise SystemExit(f"No admissible cards within {opts.wait_minutes} minutes; last state {seen}")
        time.sleep(5)


def used_gpu_seconds():
    if not LEDGER.exists():
        return 0.0
    return sum(json.loads(line)["gpu_seconds"] for line in LEDGER.read_text().splitlines() if line.strip())


def write(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def unique_task(inputs, task):
    """lmms-eval indexes every yaml under the include path and lets the last one win: demand exactly one."""
    names = [re.search(r"""^task:\s*["']?([^"'\s]+)""", path.read_text(), re.M) for path in Path(inputs).rglob("*.yaml")]
    found = [str(path) for path, name in zip(sorted(Path(inputs).rglob("*.yaml")), names) if name and name[1] == task]
    if len(found) != 1:
        raise SystemExit(f"{inputs} must define the task {task} exactly once; found {found}")


def verify(attempt, unit):
    """The acceptance checks of the unit on any finished attempt (no coverage demands)."""
    try:
        return importlib.import_module(unit["accept"]).verify(attempt)
    except Exception as error:  # a crashing check is a failed check
        return dict(problems=[f"{type(error).__name__}: {error}"])


def run_once(opts, unit, chosen, locks, inputs, plan_path, plan, split, number, tag, limit):
    attempt = unit["root"] / f"{tag}-{time.time_ns()}"
    attempt.mkdir(parents=True)
    (attempt / "code").mkdir()  # the code this attempt ran, next to its record
    for name in CODE:
        shutil.copy2(HERE / name, attempt / "code" / name)
    env = dict(os.environ)
    for name in ("WORLD_SIZE", "LOCAL_RANK", "RANK", "MASTER_PORT", "MASTER_ADDR", "ACCELERATE_USE_CPU"):
        env.pop(name, None)
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(c["uuid"] for c in chosen), PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_EVALUATE_OFFLINE="1",
        BASELINE_VERIFY_KV="1", VTC_TRACE=str(attempt / "baseline-trace.jsonl"), VTC_ATTEMPT=str(attempt),
        DIAG_PLAN=str(plan_path), DIAG_TRACE=str(attempt / "diag-trace.jsonl"))
    if split:
        env.update(DIAG_SPLIT=split, FOURIER_MIN_FREE_MIB="5000")
    command = [str(PY), "-B", "-u", str(HERE / "diag_entry.py"), "--model", "diag", "--model_args",
               f"arm={unit['arm']},budget=144,conv_template=vicuna_v1,attn_implementation=sdpa,use_cache=true",
               "--tasks", plan["task"], "--batch_size", "1", "--log_samples", "--output_path", str(attempt),
               "--include_path", str(inputs)]
    keys = list(plan["docs"])[:limit] if limit else list(plan["docs"])
    if limit:
        command += ["--limit", str(limit)]
    # A control unit runs one pass per document; every other unit adds the replayed documents.
    replays = 0 if unit["mode"] == "control" else sum(bool(plan["docs"][key]["replay"]) for key in keys)
    meta = dict(unit=opts.unit, tag=tag, try_=number, arm=unit["arm"], task=plan["task"],
                mode=unit["mode"] + ("+eager" if unit.get("attention") == "eager" else "")
                + (f"+split{split}" if split else ""), command=command,
                cards=[c["index"] for c in chosen], uuids=[c["uuid"] for c in chosen],
                free_before=[c["free"] for c in chosen], split=split or PAIR,
                foreign_at_launch={str(c["index"]): c["foreign"] for c in chosen if c["foreign"]},
                plan=str(plan_path), plan_sha256=common.digest(plan_path), resume=plan.get("resume"),
                limit=limit, replay_documents=replays,
                code={name: common.digest(HERE / name) for name in CODE},
                accepted_sources={name: common.digest(HERE.parent / name)
                                  for name in ("baseline_entry.py", "operators.py", "assets.py")})
    write(attempt / "started.json", meta)
    started, began = time.time(), time.monotonic()
    print(f"STARTED {opts.unit} try {number} cards={meta['cards']} split={meta['split']} "
          f"free={meta['free_before']} foreign={meta['foreign_at_launch']} attempt={attempt}", flush=True)
    samples, occupied = 0, 0
    used_before = used_gpu_seconds()
    try:
        with (attempt / "run.log").open("wb", buffering=0) as log, \
                (attempt / "cotenancy.jsonl").open("w", buffering=1) as telemetry:
            child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while True:
                time.sleep(10)
                try:
                    frame = cards_state([c["index"] for c in chosen])
                    foreign = {c["index"]: c["foreign"] for c in frame if c["foreign"]}
                    telemetry.write(json.dumps(dict(t=round(time.time(), 1), foreign=foreign)) + "\n")
                    samples += 1
                    occupied += bool(foreign)
                except (subprocess.SubprocessError, OSError, ValueError):
                    pass
                if child.poll() is not None:
                    break
        code = child.returncode
    finally:
        for lock in locks:
            lock.close()
    wall = time.monotonic() - began
    diag_trace = attempt / "diag-trace.jsonl"
    expected = len(keys) + replays
    lines = sum(1 for _ in diag_trace.open()) if diag_trace.exists() else 0
    # lmms-eval logs an evaluation error and still exits 0, so the trace and the checks decide the state.
    complete = code == 0 and lines == expected and bool(list(attempt.glob("*_samples_*.jsonl")))
    log = (attempt / "run.log").read_text(errors="replace")
    outcome = dict(meta, state="checking" if complete else "failed", exit_code=code, path=str(attempt),
                   gpu_seconds_before=round(used_before, 1),
                   started=started, ended=time.time(), wall_seconds=round(wall, 1),
                   gpu_seconds=round(wall * len(chosen), 1), expected_trace_lines=expected, diag_trace_lines=lines,
                   cotenancy=dict(samples=samples, samples_with_foreign_process=occupied),
                   retryable=any(mark in log for mark in RETRYABLE))
    outcome["gpu_seconds_total"] = round(used_before + outcome["gpu_seconds"], 1)
    write(attempt / "done.json", outcome)  # the checks read the record of the attempt they check
    check = verify(attempt, unit) if complete else None
    outcome.update(state="passed" if complete and not check["problems"] else "failed", verification=check)
    write(attempt / "done.json", outcome)
    (unit["root"] / f"{tag}-latest.json").write_text(json.dumps(outcome, indent=2) + "\n")
    with LEDGER.open("a") as stream:
        stream.write(json.dumps(dict(unit=opts.unit, tag=tag, try_=number, attempt=str(attempt),
                                     cards=meta["cards"], split=meta["split"], started=started,
                                     ended=outcome["ended"], gpu_seconds=outcome["gpu_seconds"],
                                     trace=f"{lines}/{expected}", state=outcome["state"])) + "\n")
    print(f"{outcome['state'].upper()} {opts.unit} exit={code} wall={wall / 60:.1f} min "
          f"gpu={outcome['gpu_seconds'] / 3600:.3f} h trace={lines}/{expected} "
          f"problems={len(check['problems']) if check else 'not checked'}", flush=True)
    for line in (check["problems"][:12] if check else []):
        print("  ", line, flush=True)
    return outcome


def smoke_plan(unit, tag, placement, plan, replay):
    """The first documents of a plan with the original configuration replayed, for one placement."""
    keys = list(plan["docs"])[:replay]
    smoke = dict(plan, docs={key: dict(plan["docs"][key], replay=True) for key in keys})
    path = unit["root"] / f"{tag}-plan-smoke-{'quad' if placement == QUAD else 'pair'}.json"
    path.write_text(json.dumps(smoke, ensure_ascii=False, indent=1) + "\n")
    return path, smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("unit", choices=sorted(UNITS))
    parser.add_argument("--gpus", nargs="+", type=int, required=True, help="allowed gpu39 indices")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--wait-minutes", type=float, default=0)
    parser.add_argument("--tries", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0,
                        help="smoke only: evaluate the first N documents and stop (no formal run)")
    parser.add_argument("--replay-first", type=int, default=0, help="smoke: replay the first N documents")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--split", help=f"start on four cards ({QUAD}) instead of waiting for a pair")
    parser.add_argument("--pair-minutes", type=float, default=5.0,
                        help="wait this long for an admissible 16/16 pair before switching to four cards")
    parser.add_argument("--resume-dir", help="remaining-document inputs written by diag_resume.py")
    parser.add_argument("--verified", help="passed replay smoke of this unit: its placement needs no new smoke "
                                           "while the entry code is unchanged")
    opts = parser.parse_args()
    unit = dict(UNITS[opts.unit])
    if opts.split and opts.split != QUAD:
        parser.error(f"the only supported four-card placement is {QUAD}")
    if opts.replay_first and (not opts.limit or opts.replay_first > opts.limit):
        parser.error("--replay-first needs --limit and may not exceed it")
    if shutil.disk_usage(common.RUNS).free < FLOOR + 2**30:
        raise SystemExit("Less than 5 GiB plus a margin free on the output partition")
    inputs, plan_name = (Path(opts.resume_dir), "plan.json") if opts.resume_dir else (unit["inputs"], unit["plan"])
    plan_path = inputs / plan_name
    base = json.loads(plan_path.read_text())
    if opts.limit and opts.limit > len(base["docs"]):
        raise SystemExit("Limit exceeds the planned documents")
    if opts.replay_first:
        plan_path, base = smoke_plan(unit, opts.tag, "cli", base, opts.replay_first)
    if base["mode"] != unit["mode"] or base.get("attention", "sdpa") != unit.get("attention", "sdpa"):
        # A supplementary unit reads the frozen plan with its own mode; documents and expectations are kept.
        variant = common.INPUTS / "variants" / f"{opts.unit}-{common.digest(plan_path)[:12]}.json"
        variant.parent.mkdir(parents=True, exist_ok=True)
        base = dict(base, mode=unit["mode"], attention=unit.get("attention", "sdpa"),
                    derived_from=dict(path=str(plan_path), sha256=common.digest(plan_path)))
        if "positions" in base:  # the base plan's description belongs to its own mode, not to this unit's
            base["positions"] = dict(base["positions"], superseded=f"this unit runs mode {unit['mode']}; "
                                  "the fields above describe the base plan's intervention and do not apply here")
        variant.write_text(json.dumps(base, ensure_ascii=False, indent=1) + "\n")
        print(f"plan variant with mode {base['mode']} and {base['attention']} attention: {variant}", flush=True)
        plan_path = variant
    base_path = plan_path
    print(f"GPU time already used by the diagnostics: {used_gpu_seconds() / 3600:.3f} h; plan {base_path} "
          f"({len(base['docs'])} documents)", flush=True)
    policy, began, verified, sources = dict(forced=opts.split), time.monotonic(), set(), []
    if opts.verified:
        seen = json.loads((Path(opts.verified) / "done.json").read_text())
        if (seen["state"] != "passed" or seen["arm"] != unit["arm"] or not 0 < seen["limit"] < len(base["docs"])
                or seen["code"]["diag_entry.py"] != common.digest(HERE / "diag_entry.py")):
            raise SystemExit("--verified needs a passed limited attempt of the same arm on the current entry code")
        verified.add(seen["split"])
        print(f"{seen['split']} already verified by {opts.verified}", flush=True)
    for number in range(1, opts.tries + 1):
        chosen, locks, split = acquire(opts, unit, policy, began)
        try:
            unique_task(inputs, base["task"])
        except SystemExit:
            for lock in locks:
                lock.close()
            raise
        placement = split or PAIR
        plan_path, plan, limit, tag, kind = base_path, base, 0, opts.tag, "formal"
        if opts.limit:  # a smoke asked for on the command line: no formal run follows
            limit, kind = opts.limit, "smoke"
        elif placement not in verified:  # the original configuration on this placement, first
            plan_path, plan = smoke_plan(unit, opts.tag, placement, base, PRE_DOCUMENTS)
            limit, tag, kind = PRE_DOCUMENTS, f"{opts.tag}-pre", "pre"
        outcome = run_once(opts, unit, chosen, locks, inputs, plan_path, plan, split, number, tag, limit)
        if kind == "pre":
            if outcome["state"] != "passed":
                raise SystemExit(1)
            verified.add(placement)
            print(f"{placement} verified for {opts.unit}: original-configuration replay equals the archive",
                  flush=True)
        elif kind == "smoke" or outcome["state"] == "passed":
            raise SystemExit(0 if outcome["state"] == "passed" else 1)
        elif not outcome["retryable"] or number == opts.tries:
            raise SystemExit(1)
        elif len(outcome["cards"]) == 2:  # the pair ran out of memory: four cards from now on
            policy["forced"] = QUAD
            print("Memory abort on the pair; continuing on four cards", flush=True)
        if kind == "formal" and outcome["diag_trace_lines"]:
            sources.append(outcome["path"])
            inputs, record = diag_resume.write(opts.unit, diag_resume.build(opts.unit, sources))
            base_path = inputs / "plan.json"
            base = json.loads(base_path.read_text())
            if not base["docs"]:
                raise SystemExit("Every document has a trace row but the attempt failed; inspect it")
            print(f"Continuing from {inputs}: {record['summary']}", flush=True)
        elif kind == "formal":
            print("retrying a load-time memory abort", flush=True)
    raise SystemExit(1)


if __name__ == "__main__":
    sys.exit(main())
