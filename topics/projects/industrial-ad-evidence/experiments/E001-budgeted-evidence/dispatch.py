"""Run one E001 atom on gpu39 and register its raw evidence, including failures."""
import argparse
import datetime as dt
from contextlib import ExitStack
from collections import Counter
import errno
import fcntl
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import stat
import subprocess as sp
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
ROOT = Path.home() / "vtc-runs/industrial-ad-evidence/E001-budgeted-evidence"
LOCKS = Path.home() / ".cache/vtc-gpu-locks/gpu39"
PY = Path.home() / "vtc-envs/fourier-llava/env/bin/python"
SITE = Path.home() / "vtc-envs/e008-train/site"
REGISTER = [sys.executable, str(REPO / "tools/register_run.py")]
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct@66285546d2b821cf421d4f5eb2576359d3770cd3"
DATA = "Real-IAD/Real-IAD@6713deac4c5fb286c2139b2d674258a25af5ddde"
MMAD = ("jiang-cc/MMAD@13e5c0e403fb9c9a09babfab20027bc03736fb97"
        "+jam-cc/MMAD@49db95b39b49acd344c7b915d0b422b09d303102")
MMAD_PATH = Path.home()/"vtc-assets/datasets/industrial/MMAD/.verification/manifest.jsonl"
MMAD_SHA = "7f66fdda6f3d3e8c872dd7f56e6339b00ce26344c823141fe5ae939ec0acd24b"
AD2 = "MVTec-AD-2@P0-13d63d8f+P2b-ea3732f7"
AD2_MANIFESTS = frozenset((
    "872e665cf01aab6a4f2d6260cd09386d465844a3cf711877ecff8aa5e6c3b63d",
    "a20280f07c42058bb9c04073dd36136f52206f2a6f002d831818354889683854",
))


def dataset_for(manifest_digest, requested=None):
    """Resolve pinned AD2 inputs before allocating a card or recording metadata."""
    if manifest_digest == MMAD_SHA:
        if requested is not None and requested != MMAD:
            raise ValueError("MMAD manifest conflicts with explicit dataset revision")
        return MMAD
    if manifest_digest in AD2_MANIFESTS:
        if requested is not None and requested != AD2:
            raise ValueError("AD2 manifest conflicts with explicit dataset revision")
        return AD2
    return DATA if requested is None else requested


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(*args):
    return sp.check_output(args, text=True, timeout=30).strip()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(2**22), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def cards():
    text = read("nvidia-smi", "--query-gpu=index,uuid,name,memory.used,utilization.gpu,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits")
    used = {line.split(",")[0] for line in read("nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                               "--format=csv,noheader,nounits").splitlines()}
    out = []
    for line in text.splitlines():
        index, uuid, name, mb, util, temp, driver = (v.strip() for v in line.split(","))
        if uuid not in used and int(mb) < 64 and not int(util) and "2080 Ti" in name:
            out.append(dict(index=int(index), uuid=uuid, name=name, used_mib=int(mb),
                            temp_c=int(temp), util=int(util), driver=driver))
    return sorted(out, key=lambda x: (x["temp_c"], x["index"]))


def reserve(cpu, wait, fixed, count=1):
    """Return the locked stack, hardware record and lock descriptors for the direct worker."""
    assert count in (1, 2) and (count == 1 or (not cpu and fixed is None))
    if cpu:
        return None, {"name": "Intel Xeon Gold 6136", "uuid": ""}, ()
    LOCKS.mkdir(exist_ok=True, parents=True)
    until = time.monotonic() + wait
    while True:
        choices = [gpu for gpu in cards() if fixed is None or fixed == gpu["index"]]
        # gpu39's two PIX groups are currently 0..4 and 5..9. This only
        # affects preference. Never hold a partial allocation while waiting.
        groups = sorted(combinations(choices, count), key=lambda g: len({q["index"] // 5 for q in g}))
        for group in groups:
            with ExitStack() as pool:
                descriptors = []
                try:
                    for gpu in group:
                        handle = pool.enter_context((LOCKS / (gpu["uuid"] + ".lock")).open("a+"))
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        descriptors.append(handle.fileno())
                except BlockingIOError:
                    continue
                if not {g["uuid"] for g in group}.issubset({g["uuid"] for g in cards()}):
                    continue
                card = group[0] if count == 1 else dict(
                    name=group[0]["name"], index=group[0]["index"], devices=list(group),
                    uuid=",".join(g["uuid"] for g in group), use="quality only")
                return pool.pop_all(), card, tuple(descriptors)
        if time.monotonic() >= until:
            sys.exit("No idle GPU within queue window, no job started")
        time.sleep(4)


def store_source(path,dest,cache):
    """Store exact bytes independently of the checkout. Only new read-only copies share an inode."""
    raw = path.read_bytes()
    key = hashlib.sha256(raw).hexdigest()
    bucket = cache/key[:2]
    bucket.mkdir(exist_ok=True,parents=True)
    blob = bucket/key

    def standalone():
        with dest.open("xb") as stream:
            stream.write(raw)
        dest.chmod(0o400)

    if not blob.exists():
        standalone()
        try:
            # Publish only a complete, read-only inode. An independent writer may have won.
            os.link(dest,blob)
            mode = "created"
        except FileExistsError:
            mode = "raced"
    else:
        s = blob.lstat()
        if not (stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and
                stat.S_IMODE(s.st_mode)==0o400 and s.st_size==len(raw) and digest(blob)==key):
            # Never repair or overwrite an earlier run's evidence.
            standalone()
            mode = "bypass"
        else:
            try:
                os.link(blob,dest,follow_symlinks=False)
                mode = "shared"
            except OSError as exc:
                if exc.errno not in (errno.EXDEV,errno.EMLINK):
                    raise
                standalone()
                mode = "independent"
    assert not dest.is_symlink() and digest(dest)==key
    return key,mode,len(raw)


def snapshot(out):
    """Execute the copy. Subsequent edits in the worktree cannot affect this run."""
    base = out / "source"
    files = {}
    tally,volumes = Counter(),Counter()
    for path in sorted(HERE.rglob("*")):
        rel = path.relative_to(HERE)
        if rel.parts[0] in {"results", "tmp", "logs", ".tmp", "cache"} or "__pycache__" in rel.parts:
            continue
        if not path.is_file() or (path.suffix not in {".py", ".sh", ".cu", ".cpp", ".json", ".toml", ".yaml", ".txt"}
                                  and rel.as_posix() not in {"run", "PLAN.md", "README.md"}):
            continue
        dest = base / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        key,mode,size = store_source(path,dest,ROOT/"cache"/"source-by-sha256")
        files[rel.as_posix()] = key
        tally[mode]+=1
        volumes[mode]+=size
    write(out / "source.json", files)
    write(out / "source-storage.json",dict(files=tally,logical_bytes=volumes,mode="read-only links by SHA-256"))
    (out / "tracked.diff").write_bytes(sp.check_output(["git", "diff", "HEAD", "--", "."]))
    return digest(out / "source.json")


def published_metrics(out):
    """Optionally attach a few curated numbers to the repository's Run index."""
    path = out / "report-metrics.json"
    if not path.is_file():
        return []
    metrics = json.loads(path.read_bytes())
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("Expected a nonempty list of report metrics")
    seen = set()
    for metric in metrics:
        if not isinstance(metric, dict):
            raise ValueError("Invalid metric")
        fields = ("task", "split", "arm", "name", "unit", "source")
        if not all(type(metric.get(k)) is str and metric[k].strip() for k in fields):
            raise ValueError("Incomplete report-metric labels")
        key = tuple(metric[k] for k in fields[:-1])
        source = metric["source"].split("#")[0]
        value = metric.get("value")
        if key in seen or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Duplicate or non-finite metric")
        if Path(source).name != source or not (out / source).is_file():
            raise ValueError("Missing metric source in raw Run")
        seen.add(key)
    return metrics


def wait_for_worker(proc,stop_at,signals):
    """Retain UUID locks through worker shutdown, including supervisor termination."""
    while not signals:
        left = stop_at-time.monotonic()
        if left <= 0:
            break
        try:
            rc = proc.wait(timeout=min(1.0,left))
        except sp.TimeoutExpired:
            continue
        return rc, ("dispatcher "+signal.Signals(signals[0]).name if signals else "")
    reason = "dispatcher "+signal.Signals(signals[0]).name if signals else "TimeoutExpired"
    for sig,timeout in ((signal.SIGTERM,15),(signal.SIGKILL,None)):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid,sig)
            except ProcessLookupError:
                pass
        try:
            return proc.wait(timeout=timeout),reason
        except sp.TimeoutExpired:
            pass
    raise RuntimeError("worker wait failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--parent", action="append", default=[])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--gpu", type=int, help="Only for paired timing on the same idle card")
    ap.add_argument("--gpu-count", type=int, choices=(1, 2), default=1,
                    help="Two only for sharded quality evaluation")
    ap.add_argument("--wait", type=int, default=1800)
    ap.add_argument("--kind", choices=["inference", "evaluation", "score-only", "analysis", "replay"])
    ap.add_argument("--split", default="ref/fit/dev")
    ap.add_argument("--id", help="Previously allocated ID for a run which has not started")
    manifests = ap.add_mutually_exclusive_group()
    manifests.add_argument("--manifest", choices=["manifest", "extension", "extra", "visibility", "trainfit"], default="manifest")
    manifests.add_argument("--manifest-path", type=Path, help="Absolute path to audited metadata under this experiment's raw root")
    ap.add_argument("--dataset", help="Default from pinned manifest, otherwise Real-IAD")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    args = a.args[1:] if a.args[:1] == ["--"] else a.args
    assert socket.gethostname().split(".")[0] == "gpu39" and __debug__
    assert args and (HERE / args[0]).is_file() and not Path(args[0]).is_absolute() and ".." not in Path(args[0]).parts
    assert re.fullmatch(r"[a-zA-Z0-9._-]+", a.tag)
    assert all(re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-gpu[0-9]+-[a-f0-9]{32}", i)
               and (HERE / "results/runs" / (i + ".json")).exists() for i in a.parent)
    assert len(a.parent) == len(set(a.parent))
    manifest = ROOT / "roles" / (a.manifest + ".jsonl")
    if a.manifest_path is not None:
        assert a.manifest_path.is_absolute()
        manifest = a.manifest_path.resolve(strict=True)
        assert manifest.is_file() and (manifest.is_relative_to(ROOT.resolve()) or
                                       (manifest == MMAD_PATH and digest(manifest) == MMAD_SHA))
        assert manifest.suffix in (".csv", ".json", ".jsonl")
    a.dataset = dataset_for(digest(manifest) if a.manifest_path is not None else None, a.dataset)
    if a.gpu_count == 2:
        assert a.kind == "evaluation" and a.gpu is None and not a.cpu
    handle, card, lock_fds = reserve(a.cpu, a.wait, a.gpu, a.gpu_count)
    interrupted = []
    def receive(signum,frame):
        interrupted.append(signum)
    for sig in (signal.SIGTERM,signal.SIGHUP,signal.SIGINT):
        signal.signal(sig,receive)
    start = time.monotonic()
    started = utc()
    run = a.id or read(*REGISTER, "--new-id", "--host", "gpu39")
    assert re.fullmatch(r"[0-9]{8}T[0-9]{6}Z-gpu39-[a-f0-9]{32}", run)
    out = ROOT / "runs" / run
    out.mkdir(exist_ok=False, parents=True)
    print(a.tag, run, card["uuid"] or "CPU", flush=True)
    workhash = snapshot(out)
    env = dict(PYTHONPATH=f"{SITE}:{out / 'source'}", TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES=card["uuid"],
               CUDA_DEVICE_ORDER="PCI_BUS_ID", IED_ROOT=str(ROOT), IED_OUT=str(out), IED_RUN=run,
               IED_EXP=str(HERE), IED_STOP_AT=str(start + 1630), IED_GPU=str(card.get("index", -1)),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", NVIDIA_TF32_OVERRIDE="0",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    cmd = [str(PY), "-B", "-u", str(out / "source" / args[0]), *args[1:]]
    env["IED_MANIFEST"] = str(manifest)
    setup = ROOT / "setup"
    config = dict(tag=a.tag, run_id=run, parent_run_ids=a.parent, start=started, command=cmd, cwd=str(HERE),
                  launch=shlex.join(["./run", *sys.argv[1:]]), env=env, hardware=card, model=a.model,
                  dataset=a.dataset, split=a.split, source=workhash, free_bytes=shutil.disk_usage(ROOT).free,
                  role_receipts=({p.name:digest(p) for p in sorted((ROOT/"roles").glob("*.jsonl")) if p.name!="exclusions.jsonl"}
                                 if a.manifest_path is None else {manifest.name:digest(manifest)}),
                  manifest=str(manifest), manifest_sha256=digest(manifest) if manifest.is_file() else None,
                  setup={p.name: digest(p) for p in (setup / "pip-freeze.txt", setup / "weights.sha256") if p.is_file()},
                  git_commit=read("git", "rev-parse", "HEAD"), hard_deadline_s=1800, worker_stop_s=1700)
    write(out / "config.json", config)
    with (out / "stdout.log").open("wb") as log:
        if interrupted:
            rc,reason = None,"before launch "+signal.Signals(interrupted[0]).name
        else:
            # A hard supervisor exit must not release the card while its worker is alive.
            # Inherited descriptors share the same flock open file description on gpu39.
            proc = sp.Popen(cmd, stdout=log, stderr=sp.STDOUT, env={**os.environ, **env},
                            start_new_session=True, pass_fds=lock_fds)
            rc,reason = wait_for_worker(proc,start+1700,interrupted)
    elapsed = time.monotonic() - start
    if handle:
        handle.close()
    finalize(out,config,elapsed,rc,reason,utc())


def finalize(out,config,elapsed,rc,reason,end):
    """Register only against the saved launch. A missing exit status cannot pass."""
    assert not any((out / f).exists() for f in ("attempt.json","artifacts.json","run.json"))
    assert json.loads((out / "config.json").read_bytes())==config
    assert elapsed>=0 and (rc is not None or reason)
    run,started = config["run_id"],config["start"]
    assert out==ROOT/"runs"/run
    card,workhash = config["hardware"],config["source"]
    opts = shlex.split(config["launch"])
    opts = opts[:opts.index("--")] if "--" in opts else opts
    cpu = "--cpu" in opts
    count = 0 if cpu else len(card["uuid"].split(","))
    kind = opts[opts.index("--kind")+1] if "--kind" in opts else ("analysis" if cpu else "inference")
    assert count in (0,1,2)
    status = "incomplete" if reason or rc == 75 else "failed" if rc else "passed"
    summary = out / "summary.json"
    metrics = []
    if status == "passed":
        try:
            data = json.loads(summary.read_bytes())
            if not isinstance(data, dict) or not data:
                raise ValueError("Expected a nonempty summary object")
            json.dumps(data, allow_nan=False)
            metrics = published_metrics(out)
        except (OSError, ValueError) as err:
            reason, status = str(err), "failed"
    write(out / "attempt.json", dict(start=started, end=end, wall_s=elapsed, exit_code=rc, reason=reason,
                                     status=status, free_bytes=shutil.disk_usage(ROOT).free))
    artifacts = {p.relative_to(out).as_posix(): dict(sha256=digest(p), size_bytes=p.stat().st_size)
                 for p in sorted(out.rglob("*")) if p.is_file() and "source" not in p.relative_to(out).parts}
    write(out / "artifacts.json", artifacts)
    evidence = [dict(uri=str(out / name), retention="key", state="available",
                     size_bytes=(out / name).stat().st_size, sha256=digest(out / name))
                for name in ("artifacts.json", "summary.json", "stdout.log") if (out / name).is_file()]
    record = dict(experiment_id="E001", run_id=run, kind=kind,
                  tag=config["tag"], status=status, parent_run_ids=config["parent_run_ids"], artifact_uri=str(out),
                  git_commit=config["git_commit"], config_hash=digest(out / "config.json"),
                  command=config["launch"], model_revision=config["model"], dataset_revision=config["dataset"],
                  evaluator_revision="E001 source.json sha256:" + workhash, hardware={"host": "gpu39", **card},
                  environment=dict(python=config["command"][0], freeze=str(ROOT/"setup/pip-freeze.txt"), **config["setup"]),
                  working_tree_hash=workhash, snapshot_uri=str(out / "source"),
                  gpu_hours=count * elapsed / 3600,
                  split=config["split"], samples={"manifest": config["manifest"] if config["manifest_sha256"] else None,
                                         "sha256": config["manifest_sha256"], "scope": str(out / "config.json")},
                  acceptance=dict(wall_s=elapsed, started=started, exit_code=rc, reason=reason, atom_limit_s=1800,
                                  summary_and_log=str(out / "artifacts.json")), evidence=evidence)
    if metrics:
        record["metrics"] = metrics
    write(out / "run.json", record)
    sp.run([*REGISTER, "--topic", "industrial-ad-evidence", "--experiment", "E001",
            "--record", str(out / "run.json")], check=True, timeout=60)
    print(status, config["tag"], round(elapsed, 2), str(out), reason)
    if status != "passed":
        print((out / "stdout.log").read_text(errors="replace")[-2200:])
        sys.exit(1)


if __name__ == "__main__":
    main()
