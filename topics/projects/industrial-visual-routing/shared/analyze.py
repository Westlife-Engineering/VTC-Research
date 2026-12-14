"""Run a CPU-only scorer with immutable source/config and an output directory."""

from __future__ import annotations
from shared.driver import *
import hashlib


def main():
    a = argparse.ArgumentParser()
    a.add_argument("tag")
    a.add_argument("script", type=Path)
    a.add_argument("--parents", nargs="+", required=True)
    a.add_argument("--args", nargs="*", default=[])
    a.add_argument("--ap", action="store_true")
    a.add_argument("--files", nargs="*", type=Path, default=[])
    args = a.parse_args()
    run = newrun(args.tag)
    snap = run / "snapshot"
    for script in (T / "experiments").glob("*/*.py"):
        dest = snap / script.relative_to(T)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(script, dest)
    paths = [snap, *[x for x in sorted((snap / "experiments").iterdir()) if x.is_dir()]]
    if not args.ap:
        paths += [R / "extra"]
    paths += [os.environ["SRC"]]
    py = os.environ["AP" if args.ap else "PY"]
    parents = [(R / (x + "-id")).read_text().strip() for x in args.parents]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH=os.pathsep.join(map(str, paths)),
        PARENTS=",".join(parents),
    )
    cmd = [py, "-u", str(snap / args.script.resolve().relative_to(T)), str(run / "outputs"), *args.args]
    files = {f for f in args.files}
    for name in parents:
        files.update(f for f in [R / name / "config.json", R / name / "complete.json"] if f.is_file())
    cfg = dict(
        kind="cpu",
        interpreter=py,
        tag=args.tag,
        run_id=run.name,
        parents=parents,
        created=iso(),
        command=shlex.join(sys.orig_argv),
        exec=cmd,
        base=output("git", "rev-parse", "HEAD"),
        files={str(f): digest(f) for f in sorted(files)},
        code={str(f.relative_to(snap)): digest(f) for f in sorted(snap.rglob("*.py"))},
    )
    atomic(run / "config.json", cfg)
    attempt = run / "attempt-01"
    attempt.mkdir()
    print(iso(), run, flush=True)
    start = time.time()
    with (attempt / "cpu.log").open("xb") as fp:
        p = subprocess.Popen(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT)
        rc = p.wait()
    atomic(attempt / "cpu.json", dict(pid=p.pid, start=start, end=time.time(), exit_code=rc))
    if rc:
        print((attempt / "cpu.log").read_text()[-2000:])
        raise SystemExit(rc)
    atomic(
        run / "complete.json",
        dict(
            at=iso(),
            config=digest(run / "config.json"),
            outputs={
                str(f.relative_to(run)): dict(sha=digest(f), bytes=f.stat().st_size)
                for f in sorted((run / "outputs").rglob("*"))
                if f.is_file()
            },
        ),
    )
    print(iso(), "success")


if __name__ == "__main__":
    main()
