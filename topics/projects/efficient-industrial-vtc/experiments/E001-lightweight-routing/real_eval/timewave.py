"""Plan and run a finite Real-IAD timing group with a durable per-unit ledger."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from uuid import uuid4

from ivt.spec import BANKS, E1, RUNS, SIZES, read, sha

SCHEMA = "realiad-e001-timewave-v1"
ROLES = {"forward": ("full", "candidate"), "reverse": ("candidate", "full")}
DIRECTIONS = tuple(ROLES)
RESIZES = {f"resize-{scale:g}" for scale in SIZES}
DATA_ERRORS = (AssertionError, EOFError, KeyError, OSError, TypeError, ValueError)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def store(path, record):
    """Replace a single JSON file atomically and sync its directory entry."""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        scratch = Path(stream.name)
        try:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(scratch, path)
        finally:
            scratch.unlink(missing_ok=True)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def timing_args(unit, direction, role, bank_root=None, deadline=None):
    args = [unit["scope"], unit["candidate"], unit["projection"], direction, role,
            "--edge", str(unit["edge"]), "--suite", unit["suite"], "--shard", str(unit["shard"]),
            "--lengths", *map(str, unit["lengths"])]
    if unit.get("setup_full_requests"):
        args.append("--condition")
    if bank_root is not None and role == "candidate" and unit["candidate"].rsplit("-", 1)[0] in BANKS:
        args += ["--bank-root", str(bank_root)]
    if deadline is not None:
        args += ["--deadline-unix", str(deadline)]
    return args


def create_plan(root, *, scope, candidates, gpus, projections=None, shards=None, edge=672,
                suite="wall", lengths=None, bank_root=None, retries=1, run_root=RUNS, condition=False):
    from real_eval.timing import LENGTHS, PROJECTIONS, SHARDS, parse_args

    projections = PROJECTIONS if projections is None else projections
    shards = list(range(SHARDS) if scope == "main" else (0,)) if shards is None else list(shards)
    lengths = list(((8,) if scope == "cal" else LENGTHS) if lengths is None else lengths)
    bank_root = str(Path(bank_root).resolve()) if bank_root is not None else None
    if not candidates or len(set(candidates)) != len(candidates) or "full" in candidates:
        raise ValueError("candidate list must contain unique non-Full arms")
    if not projections or len(set(projections)) != len(projections):
        raise ValueError("projection list must be nonempty and unique")
    if not shards or len(set(shards)) != len(shards) or (scope != "main" and shards != [0]):
        raise ValueError("select unique main shard indices, or use shard 0 for quick/cal")
    if retries < 0:
        raise ValueError("retries must be nonnegative")
    if condition and scope=="quick" and edge==672:
        raise ValueError("initial 672 quick protocol may not be changed")
    if scope == "main":
        if len(gpus) != len(shards):
            raise ValueError("main needs one GPU per selected shard, in shard-list order")
        allocation = {(shard, project): gpu for shard, gpu in zip(shards, gpus, strict=True)
                      for project in projections}
    else:
        if len(gpus) == 1:
            gpus = list(gpus) * len(projections)
        if len(gpus) != len(projections):
            raise ValueError("quick/cal needs one GPU or one per projection, in projection-list order")
        allocation = {(0, project): gpu for project, gpu in zip(projections, gpus, strict=True)}
    if any(gpu not in range(8) for gpu in gpus):
        raise ValueError("GPU indices must be in 0..7")
    if scope == "cal" and set(candidates) - RESIZES and not RESIZES <= set(candidates):
        raise ValueError("calibration targets require all five resize controls in their group")
    units = []
    for (shard, projection), gpu in allocation.items():
        for candidate in candidates:
            unit = dict(id=f"{len(units):04d}", scope=scope, candidate=candidate, projection=projection,
                        gpu=gpu, shard=shard, edge=edge, suite=suite, lengths=lengths)
            if condition:
                unit["setup_full_requests"] = 8
            # Reuse all timing-protocol argument constraints, including bank/grid compatibility.
            parse_args(timing_args(unit, "forward", "candidate", bank_root))
            units.append(unit)
    plan = dict(schema=SCHEMA, id=uuid4().hex, created_at=timestamp(), bank_root=bank_root,
                run_root=str(Path(run_root).resolve()), retries=retries, units=units)
    root.mkdir(parents=True, exist_ok=False)
    (root / "units").mkdir()
    store(root / "plan.json", plan)
    return plan


def read_plan(root):
    plan = read(root / "plan.json")
    if plan["schema"] != SCHEMA:
        raise ValueError("unsupported wave manifest")
    return plan


def state_path(root, unit):
    return root / "units" / f"{unit['id']}.json"


def read_state(root, plan, unit):
    file = state_path(root, unit)
    if file.exists():
        state = read(file)
        if (state["plan_id"], state["unit"]) != (plan["id"], unit):
            raise ValueError(f"unit state belongs to another plan: {file}")
        return state
    return dict(plan_id=plan["id"], unit=unit, status="pending", attempts=[], accepted={})


def jobs_root(plan):
    return Path(plan["run_root"]) / "E001" / "real-jobs"


def retained_units(plan, states, replaced_shards=()):
    """A whole segmented shard may move only if it yielded no acceptable direction."""
    moves = set(replaced_shards)
    units = plan["units"]
    if not moves:
        return units
    if (len(moves) != len(replaced_shards) or not moves < {u["shard"] for u in units}
            or any(u["scope"] != "main" or u["suite"] != "segments" for u in units)):
        raise ValueError("replacement requires a proper subset of main segmented shards")
    for u in units:
        if u["shard"] not in moves:
            continue
        s = states[u["id"]]
        if (s["accepted"] or s["status"] not in ("pending", "failed")
                or (s["status"] == "failed") != bool(s["attempts"])
                or any(a["status"] != "failed" or "unhealthy arm" not in a.get("error", "")
                       for a in s["attempts"])):
            raise ValueError("cannot replace an active, accepted, OOM or otherwise interrupted shard")
    return [u for u in units if u["shard"] not in moves]


def repair_plan(source, root, extra, *, replaced_shards=(), carry_unstarted=False):
    """Keep previous decisions and optionally transfer untouched wall units under all worker locks."""
    if not carry_unstarted:
        return _repair_plan(source, root, extra, replaced_shards, False)
    old = read_plan(source)
    if replaced_shards or any((u["scope"], u["suite"]) != ("main", "wall") for u in old["units"]):
        raise ValueError("only an intact main wall allocation can transfer untouched units")
    with ExitStack() as stack:
        for gpu in sorted({u["gpu"] for u in old["units"]}):
            lock = stack.enter_context((Path(old["run_root"]) / f"gpu-{gpu}.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if read_plan(source) != old:
            raise ValueError("plan changed while acquiring worker locks")
        child = _repair_plan(source, root, extra, (), True)
        store(source / "continued.json", dict(path=str(root.resolve()), id=child["id"],
                                              sha256=sha(root / "plan.json")))
        return child


def _repair_plan(source, root, extra, replaced_shards, carry_unstarted):
    """Only exhausted directions can run again. Never remeasure an accepted direction."""
    if (source / "continued.json").exists():
        raise ValueError("source has already continued in another namespace")
    if extra < 1:
        raise ValueError("a repair must allocate at least one new attempt")
    old = read_plan(source)
    all_states = {u["id"]: read_state(source, old, u) for u in old["units"]}
    kept = retained_units(old, all_states, replaced_shards)
    states = [all_states[u["id"]] for u in kept]
    untouched = set()
    if carry_unstarted:
        for s in states:
            if s["status"] == "pending" and not s["attempts"] and not s["accepted"]:
                untouched.add(s["unit"]["id"])
            if s["status"] == "failed" and any(
                    a["status"] == "failed" and "unhealthy arm" not in a.get("error", "") for a in s["attempts"]):
                raise ValueError("inspect non-health failures before transferring wall units")
        if not untouched:
            raise ValueError("no untouched units, use ordinary repair")
    if any(s["status"] not in ("complete", "failed", "oom") and s["unit"]["id"] not in untouched for s in states):
        raise ValueError("repair requires a closed wave, resume unfinished workers first")
    if not any(s["status"] == "failed" for s in states):
        raise ValueError("no failed non-OOM timing units")
    binding = {}
    for s in all_states.values():
        u = s["unit"]
        path = state_path(source, u)
        if u["id"] in untouched and not path.exists():
            continue
        if u["shard"] in replaced_shards and not path.exists():
            if s["attempts"]:
                raise ValueError(f"missing attempted shard evidence: {path}")
            continue
        # Check the exact version of the source ledger being inherited.
        digest = sha(path)
        if read(path) != s or digest != sha(path):
            raise ValueError(f"source unit changed during repair: {path}")
        binding[u["id"]] = digest
        successes = {}
        attempts = Counter()
        for number, a in enumerate(s["attempts"], 1):
            direction = a["direction"]
            if a["number"] != number or direction not in DIRECTIONS or direction in successes:
                raise ValueError("inconsistent source timing attempt sequence")
            if a["status"] == "accepted":
                successes[direction] = number
            elif a["status"] not in ("oom", "failed", "deadline"):
                raise ValueError("nonterminal source attempt")
            if a["status"] != "deadline":
                attempts[direction] += 1
        if successes != {d: a["attempt"] for d, a in s["accepted"].items()}:
            raise ValueError("source acceptance does not match attempts")
        if s["status"] == "complete" and set(successes) != set(DIRECTIONS):
            raise ValueError("incomplete source marked complete")
        if s["status"] == "failed":
            missing = set(DIRECTIONS) - set(successes)
            if (not missing or any(attempts[d] != old["retries"] + 1 for d in missing)
                    or any(a["status"] == "oom" for a in s["attempts"])):
                raise ValueError("invalid retry decision in source")
            s["status"] = "pending"
    parent = dict(path=str(source.resolve()), plan_id=old["id"], sha256=sha(source / "plan.json"),
                  state_sha256=binding, extra_attempts=extra)
    if replaced_shards:
        parent["replaced_shards"] = sorted(replaced_shards)
    if untouched:
        parent["unstarted_units"] = sorted(untouched)
    if read_plan(source) != old:
        raise ValueError("source plan changed during repair")
    new = dict(old, id=uuid4().hex, created_at=timestamp(), retries=old["retries"] + extra, units=kept,
               parent=parent)
    root.mkdir(parents=True, exist_ok=False)
    (root / "units").mkdir()
    for s in states:
        s.update(plan_id=new["id"], updated_at=timestamp())
        store(state_path(root, s["unit"]), s)
    store(root / "plan.json", new)
    return new


def find_job(plan, arm):
    """Use START's run ID, falling back to the request written before START."""
    log = Path(arm["log"])
    jobs = jobs_root(plan)
    if log.is_file():
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                words = line.split(maxsplit=4)
                if len(words) >= 4 and words[0] == "START" and words[2] == arm["tag"]:
                    path = jobs / words[1] / "request.json"
                    if path.is_file() and read(path)["tag"] == arm["tag"]:
                        return path.parent
    matches = [path.parent for path in jobs.glob("*/request.json") if request_tag(path) == arm["tag"]]
    if len(matches) > 1:
        raise ValueError(f"duplicate launcher tag: {arm['tag']}")
    return matches[0] if matches else None


def request_tag(path):
    # An unrelated GPU can be writing its request concurrently.
    try:
        return read(path).get("tag")
    except (OSError, ValueError):
        return None


def attach_job(plan, arm):
    folder = find_job(plan, arm)
    if folder is None:
        return
    arm.update(run_id=folder.name, directory=str(folder / "output"))
    result = folder / "exit.json"
    if result.is_file():
        arm.update(launcher_exit=read(result))
    for failure in ("oom", "deadline"):
        if (folder / "output" / f"{failure}.json").is_file():
            arm["failure"] = failure


def launch_arm(arm, lock_fd):
    with Path(arm["log"]).open("x", encoding="utf-8") as log:
        # The launcher holds the same lease if this worker dies. A terminal signal
        # delivered to the worker's process group will leave this arm running.
        return subprocess.run(arm["command"], stdout=log, stderr=subprocess.STDOUT,
                              cwd=E1, pass_fds=(lock_fd,), start_new_session=True).returncode


def check_pair(unit, attempt, cohort, device):
    from real_eval.timescore import paired_runs, read_run

    if len(attempt["arms"]) != 2:
        raise ValueError("pair did not launch both arms")
    runs = []
    for arm in attempt["arms"]:
        if "directory" not in arm:
            raise ValueError(f"{arm['role']} launcher did not create a request")
        directory = Path(arm["directory"])
        request = read(directory.parent / "request.json")
        result = arm.get("launcher_exit")
        if (not result or result["rc"] or result["conflict"]
                or arm.get("returncode") not in (None, 0) or
                (request["run_id"], result["run_id"], request["index"], request["tag"], request["experiment"])
                != (arm["run_id"], arm["run_id"], unit["gpu"], arm["tag"], "E001")):
            raise ValueError(f"{arm['role']} launcher failed or recorded mismatched allocation")
        loaded = read_run(directory, cohort)
        expected = {k: unit[k] for k in ("scope", "edge", "shard", "candidate", "projection", "suite", "lengths")}
        expected.update(direction=attempt["direction"], role=arm["role"])
        if unit.get("setup_full_requests"):
            expected["setup_full_requests"] = unit["setup_full_requests"]
        if not loaded or any(loaded[0].protocol.get(k) != v for k, v in expected.items()):
            raise ValueError(f"{arm['role']} timing protocol differs from planned unit")
        runs.extend(loaded)
    pairs, issues = paired_runs(runs)
    if issues or len(pairs) != len(unit["lengths"]):
        raise ValueError(f"timing pair rejected: {issues}")
    observed = list(next(iter(pairs.values())).full.gpu)
    if device is not None and device != observed:
        raise ValueError(f"timing directions used different physical GPUs: {device} and {observed}")
    return dict(device=observed, paths=[arm["directory"] for arm in attempt["arms"]])


def finish_attempt(plan, unit, state, attempt, cohort, validate):
    attempt["finished_at"] = timestamp()
    try:
        for arm in attempt["arms"]:
            attach_job(plan, arm)
        failures = {arm.get("failure") for arm in attempt["arms"]}
        for failure in ("oom", "deadline"):
            if failure in failures:
                attempt["status"] = failure
                return
        accepted_device = next((pair["device"] for pair in state["accepted"].values()), None)
        pair = validate(unit, attempt, cohort, accepted_device)
    except DATA_ERRORS as exc:
        attempt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    else:
        attempt["status"] = "accepted"
        state["accepted"][attempt["direction"]] = dict(attempt=attempt["number"], **pair)


def run_unit(root, plan, unit, cohort, lock_fd, deadline, *, dispatch=launch_arm, validate=check_pair):
    state = read_state(root, plan, unit)
    if state["status"] in ("complete", "failed", "oom"):
        return state["status"]

    def persist():
        state["updated_at"] = timestamp()
        store(state_path(root, unit), state)

    state["status"] = "running"
    for attempt in state["attempts"]:
        if attempt["status"] == "running":
            # The shared lease proves the previous launcher has exited.
            finish_attempt(plan, unit, state, attempt, cohort, validate)
    persist()
    limit = 1 + plan["retries"]
    counts = Counter(a["direction"] for a in state["attempts"] if a["status"] != "deadline")
    while not any(attempt["status"] == "oom" for attempt in state["attempts"]):
        pending = [d for d in DIRECTIONS if d not in state["accepted"] and counts[d] < limit]
        if not pending or (deadline is not None and time.time() >= deadline):
            break
        direction = pending[0]
        number = len(state["attempts"]) + 1
        attempt = dict(number=number, direction=direction, started_at=timestamp(), status="running", arms=[])
        state["attempts"].append(attempt)
        for role in ROLES[direction]:
            if deadline is not None and time.time() >= deadline:
                attempt["status"] = "deadline"
                break
            tag = f"tw-{plan['id']}-{unit['id']}-{number}-{direction[0]}{role[0]}"
            arm = dict(role=role, tag=tag, started_at=timestamp(), log=str(root / "units" / f"{tag}.log"),
                       command=[sys.executable, "-B", "-u", "-m", "real_eval.timewave", "_launch",
                                str(lock_fd), str(unit["gpu"]), tag,
                                *timing_args(unit, direction, role, plan["bank_root"], deadline)])
            attempt["arms"].append(arm)
            persist()
            try:
                arm["returncode"] = dispatch(arm, lock_fd)
            except OSError as exc:
                arm["error"] = str(exc)
            arm["finished_at"] = timestamp()
            persist()
            if arm.get("returncode") != 0:
                break
        if attempt["status"] == "running":
            finish_attempt(plan, unit, state, attempt, cohort, validate)
        else:
            attempt["finished_at"] = timestamp()
            for arm in attempt["arms"]:
                attach_job(plan, arm)
        if attempt["status"] != "deadline":
            counts[direction] += 1
        persist()
        print(f"unit {unit['id']} {direction} attempt {number}: {attempt['status']}"
              f" {attempt.get('error', '')}", flush=True)
        if attempt["status"] == "deadline":
            break
    if set(state["accepted"]) == set(DIRECTIONS):
        state["status"] = "complete"
    elif any(attempt["status"] == "oom" for attempt in state["attempts"]):
        state["status"] = "oom"
    elif any(d not in state["accepted"] and counts[d] < limit for d in DIRECTIONS):
        state["status"] = "paused"
    else:
        state["status"] = "failed"
    persist()
    return state["status"]


def worker(root, plan, gpu, deadline):
    from real_eval.stimuli import Cohort

    if Path(plan["run_root"]) != RUNS.resolve():
        raise ValueError("IVT_RUNS differs from the planned launcher root")
    units = [unit for unit in plan["units"] if unit["gpu"] == gpu]
    if not units:
        raise ValueError(f"GPU {gpu} has no allocation in this plan")
    cohort = Cohort()
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    with (RUNS / f"gpu-{gpu}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "continued.json").exists():
            raise ValueError("this wave has already continued, use its child plan")
        old_signals = {s: signal.signal(s, request_stop) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            statuses = []
            for unit in units:
                if stopping:
                    return 130
                if deadline is not None and time.time() >= deadline:
                    return 124
                print(f"GPU {gpu} unit {unit['id']} {unit['scope']} shard {unit['shard']}"
                      f" {unit['edge']} {unit['projection']} {unit['candidate']} {unit['suite']}", flush=True)
                status = run_unit(root, plan, unit, cohort, lock.fileno(), deadline)
                statuses.append(status)
                if status == "paused":
                    return 124
            return int(any(status != "complete" for status in statuses))
        finally:
            for signum, handler in old_signals.items():
                signal.signal(signum, handler)


def launcher(argv):
    from real_eval.job import launch

    lock_fd, gpu, tag, *args = argv
    lock_fd, gpu = int(lock_fd), int(gpu)
    lock_path = RUNS / f"gpu-{gpu}.lock"
    if not os.path.samestat(lock_path.stat(), os.fstat(lock_fd)):
        raise ValueError("launcher did not inherit its planned GPU lease")
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return launch(gpu, "E001", tag, "real_eval.timing", args)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_launch":
        return launcher(argv[1:])
    from real_eval.timing import ARMS, LENGTHS, PROJECTIONS, SHARDS

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    plan_cli = commands.add_parser("plan", help="create a new immutable group manifest")
    plan_cli.add_argument("--scope", required=True, choices=("quick", "cal", "main"))
    plan_cli.add_argument("--candidates", required=True, nargs="+", choices=ARMS)
    plan_cli.add_argument("--gpus", required=True, type=int, nargs="+")
    plan_cli.add_argument("--projections", nargs="+", choices=PROJECTIONS, default=PROJECTIONS)
    plan_cli.add_argument("--shards", type=int, nargs="+", choices=range(SHARDS))
    plan_cli.add_argument("--edge", type=int, choices=(672, 1024), default=672)
    plan_cli.add_argument("--suite", choices=("wall", "segments"), default="wall")
    plan_cli.add_argument("--lengths", type=int, nargs="+", choices=LENGTHS)
    plan_cli.add_argument("--bank-root", type=Path)
    plan_cli.add_argument("--condition", action="store_true")
    plan_cli.add_argument("--retries", type=int, default=1)
    repair_cli = commands.add_parser("repair", help="retry missing directions from a closed wave")
    repair_cli.add_argument("--source", type=Path, required=True)
    repair_cli.add_argument("--extra", type=int, required=True)
    repair_cli.add_argument("--carry-unstarted", action="store_true",
                            help="transfer unopened main wall units after all workers have cleanly stopped")
    repair_cli.add_argument("--replaced-shards", nargs="+", type=int, choices=range(SHARDS), default=(),
                            help="main segmented shards with no accepted arm, reassigned in separate plans")
    run_cli = commands.add_parser("run", help="run the finite allocation for a single physical GPU")
    run_cli.add_argument("--gpu", required=True, type=int, choices=range(8))
    run_cli.add_argument("--deadline-unix", type=float, default=os.environ.get("REAL_DEADLINE"))
    status_cli = commands.add_parser("status", help="show current progress from the unit ledger")
    status_cli.add_argument("--json", action="store_true")
    paths_cli = commands.add_parser("paths", help="list exact accepted REAL_OUTPUT paths")
    for command in (plan_cli, repair_cli, run_cli, status_cli, paths_cli):
        command.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    try:
        if args.action == "plan":
            opts = {k: v for k, v in vars(args).items() if k not in ("action", "root")}
            plan = create_plan(root, **opts)
            print(f"{root / 'plan.json'}: {len(plan['units'])} units; GPU counts "
                  f"{dict(sorted(Counter(u['gpu'] for u in plan['units']).items()))}")
            return 0
        if args.action == "repair":
            plan = repair_plan(args.source.resolve(), root, args.extra, replaced_shards=args.replaced_shards,
                               carry_unstarted=args.carry_unstarted)
            pending = Counter(u["gpu"] for u in plan["units"]
                              if read_state(root, plan, u)["status"] == "pending")
            print(f"{root / 'plan.json'}: GPU counts to repair {dict(pending)}")
            return 0
        plan = read_plan(root)
        if args.action == "run":
            if args.deadline_unix is not None and not math.isfinite(args.deadline_unix):
                raise ValueError("deadline must be a finite Unix timestamp")
            return worker(root, plan, args.gpu, args.deadline_unix)
        states = [read_state(root, plan, unit) for unit in plan["units"]]
        if args.action == "paths":
            for state in states:
                for direction in DIRECTIONS:
                    for path in state["accepted"].get(direction, {}).get("paths", ()):
                        print(path)
        else:
            counts = dict(sorted(Counter(s["status"] for s in states).items()))
            if args.json:
                print(json.dumps(dict(plan_id=plan["id"], counts=counts, states=states), indent=2))
            else:
                print(f"{root}: {counts}")
                for gpu in sorted({u["gpu"] for u in plan["units"]}):
                    chosen = [s for s in states if s["unit"]["gpu"] == gpu]
                    print(f"GPU {gpu}: {dict(sorted(Counter(s['status'] for s in chosen).items()))}")
        return 0
    except BlockingIOError:
        if args.action == "repair":
            parser.exit(1, "all source workers must release their GPU locks before repair\n")
        parser.exit(1, f"GPU {args.gpu} is already leased\n")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
