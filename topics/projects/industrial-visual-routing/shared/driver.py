"""One-shot dispatch inside an authorized run. Never creates scheduler services."""

from __future__ import annotations
import sys, subprocess, socket, os, time, shutil, fcntl, datetime, argparse, shlex
from shared.jobs import *

T = Path(os.environ["T"])
DEADLINE = datetime.datetime.fromisoformat("2026-12-14T17:46:05+00:00").timestamp()


def iso():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def output(*args):
    return subprocess.check_output(args, text=True, timeout=60).strip()


def newrun(tag):
    name = output(os.environ["TP"], "tools/register_run.py", "--new-id", "--host", "gpu41")
    run = R / name
    run.mkdir()
    (run / "snapshot/shared").mkdir(parents=True)
    (run / "outputs").mkdir()
    for f in (T / "shared").glob("*.py"):
        shutil.copy2(f, run / "snapshot/shared" / f.name)
    with (R / (tag + "-id")).open("x") as fp:
        fp.write(name + "\n")
    return run


def inventory(run, ds):
    files = {manifest(d) for d in ds}
    files.update(R / "inputs" / f"{d}.blocks.json" for d in ds if d in IND)
    files.update([R / "inference.env", R / "public/model.log", R / "weights3b.sha256", R / "s2.diff"])
    return dict(
        files={str(f.relative_to(R)): digest(f) for f in sorted(files)},
        code={
            str(f.relative_to(run / "snapshot")): digest(f)
            for f in sorted((run / "snapshot").rglob("*.py"))
        },
    )


def configure(args):
    jobs = build(args.kind, args.scale, args.extras)
    if args.kind in ("cal", "test"):
        from shared.holdout import verify

        seal = verify(args.scale, args.kind, jobs)
    ds = sorted({j["source"] for j in jobs})
    run = newrun(args.tag)
    parent = [(R / (x + "-id")).read_text().strip() for x in args.parents]
    cfg = dict(
        kind=args.kind,
        scale=args.scale,
        model=REV[args.scale],
        model_dir=str(MODELS[args.scale]),
        interpreter=os.environ["PY"],
        backend="eager",
        dtype="bfloat16",
        batch=1,
        seed=42,
        jobs=jobs,
        arms={l: spec(l).dump() for j in jobs for l in j["labels"]},
        tag=args.tag,
        parents=parent,
        run_id=run.name,
        created=iso(),
        deadline=DEADLINE,
        command=shlex.join(sys.orig_argv),
        base=output("git", "rev-parse", "HEAD"),
        **inventory(run, ds),
    )
    cfg["files"][f"inputs/{args.scale}-texts.json"] = digest(R / "inputs" / f"{args.scale}-texts.json")
    if args.kind in ("cal", "test"):
        cfg["files"]["inputs/industrial-lock.json"] = seal
    if args.kind == "test":
        cfg["files"]["inputs/TRODO.review.json"] = digest(R / "inputs/TRODO.review.json")
    if args.peer:
        assert args.kind in ("r2", "peercheck") and args.scale == "7B"
        cfg.update(
            peer=args.peer,
            interpreter=str(R / "peer/isolated/bin/python"),
            vlmeval="cb1b907680808ffb3c314b8a34e0c90a7a3db1de",
        )
        for f in [R / "peer/base.env", R / "peer/kit.sha256", *(R / "peer/VLMEvalKit").rglob("*.py")]:
            cfg["files"][str(f.relative_to(R))] = digest(f)
    atomic(run / "config.json", cfg)
    print("prepared", iso(), run, len(jobs), sum(x["predictions"] for x in jobs), flush=True)
    return run


def inventory_gpu():
    def lines(what):
        return [
            [x.strip() for x in row.split(",")]
            for row in output(
                "nvidia-smi", "--query-" + what, "--format=csv,noheader,nounits"
            ).splitlines()
        ]

    devices = lines("gpu=index,uuid,memory.used,utilization.gpu,name")
    used = {uuid for uuid, pid in lines("compute-apps=gpu_uuid,pid")}
    return [
        (int(i), u)
        for i, u, m, l, n in devices
        if n == "NVIDIA GeForce RTX 3090" and u not in used and int(m) < 16 and int(l) == 0
    ]


def available(run, cfg):
    for task in cfg["jobs"]:
        b = run / "outputs" / task["name"]
        if b.with_suffix(".done").exists():
            continue
        with b.with_suffix(".lock").open("a") as fp:
            try:
                fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not b.with_suffix(".done").exists():
                return True
    return False


def pinned(i):
    return [int(i >= 4) * 64 + (i % 4) * 12 + k for k in range(8)]


def run_worker(run, attempt, i, u, module, extra=()):
    # GPU memory may still read 1 MiB while a previous worker imports Python.
    # Hold a per-UUID project lock across import, loading, and the entire child.
    pool = R / "leases"
    pool.mkdir(exist_ok=True)
    guard = (pool / (u + ".lock")).open("a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        guard.close()
        return None
    if (i, u) not in inventory_gpu():
        guard.close()
        return None
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=u,
        CONFIG_LOCK=digest(run / "config.json"),
        PYTHONPATH=os.pathsep.join(map(str, (run / "snapshot", R / "extra", os.environ["SRC"]))),
    )
    cfg = load(run / "config.json")
    if cfg.get("peer"):
        env.update(
            PYTHONPATH=os.pathsep.join(map(str, (run / "snapshot", os.environ["SRC"]))),
            PY=cfg["interpreter"],
        )
    command = [
        "taskset",
        "-c",
        ",".join(map(str, pinned(i))),
        env["PY"],
        "-u",
        "-m",
        module,
        str(run),
        str(attempt),
        *extra,
    ]
    with (attempt / f"{i}.log").open("xb") as fp:
        record = dict(
            index=i,
            uuid=u,
            command=command,
            config_sha=env["CONFIG_LOCK"],
            start=time.time(),
            utc=iso(),
            pythonpath=env["PYTHONPATH"],
        )
        p = subprocess.Popen(
            command,
            stdout=fp,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=run / "snapshot",
            pass_fds=(guard.fileno(),),
        )
    record["pid"] = p.pid
    atomic(attempt / f"{i}.json", record)
    print("started", i, p.pid, iso(), flush=True)
    return p, record, guard


def inspect(run, cfg):
    files = []
    total = 0
    sig = digest(run / "config.json")
    for j in cfg["jobs"]:
        raw = run / "outputs" / (j["name"] + ".jsonl.gz")
        m = raw.with_suffix("").with_suffix(".done")
        r = load(m)
        assert r["count"] == j["predictions"] and r["config"] == sig and digest(raw) == r["sha"]
        total += r["count"]
        files.append(dict(key=j["name"], sha=digest(m)))
    atomic(run / "complete.json", dict(shards=files, predictions=total, config=sig, at=iso()))
    print("intact", iso(), len(files), total, flush=True)


def dispatch(run, n):
    cfg = load(run / "config.json")
    j = len(list(run.glob("attempt-??"))) + 1
    attempt = run / f"attempt-{j:02}"
    attempt.mkdir()
    active = {}
    seen = set()
    failed = False
    t = time.time()
    while True:
        for i, (p, r, guard) in list(active.items()):
            rc = p.poll()
            if rc is None:
                continue
            r.update(end=time.time(), exit_code=rc)
            atomic(attempt / f"{i}.json", r)
            guard.close()
            del active[i]
            print("exit", iso(), i, rc, flush=True)
            if rc:
                failed = True
        if failed or (run / "cancel").exists() or time.time() >= cfg["deadline"] - 600:
            (run / "cancel").touch()
            if not active:
                raise RuntimeError("Run interrupted, check attempt logs")
        elif available(run, cfg):
            if len(seen) < n:
                for i, u in inventory_gpu():
                    if i in seen or len(seen) >= n:
                        continue
                    if shutil.disk_usage(R).free < 100 * 1024**3:
                        raise RuntimeError("shared free space warning")
                    owned = run_worker(run, attempt, i, u, cfg.get("worker", "shared.worker"))
                    if owned is not None:
                        active[i] = owned
                        seen.add(i)
            if not active and (seen or time.time() - t > 1800):
                raise RuntimeError("No eligible devices or unfinished jobs")
        elif not active:
            break
        time.sleep(1.5)
    inspect(run, cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    parser.add_argument("kind")
    parser.add_argument("scale", choices=["3B", "7B"])
    parser.add_argument("--peer", choices=["stack", "vqa", "kit"])
    parser.add_argument("--parents", nargs="*", default=[])
    parser.add_argument("--extras", nargs="*", default=[])
    parser.add_argument("--devices", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    run = configure(args)
    dispatch(run, args.devices)


if __name__ == "__main__":
    main()
