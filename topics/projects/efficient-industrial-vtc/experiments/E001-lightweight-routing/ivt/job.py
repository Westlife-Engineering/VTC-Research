"""One immutable job directory per process, with a GPU lease and input fingerprint."""
from __future__ import annotations

import argparse
import datetime
import os
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

from .spec import BASELINE, E1, ROOT, RUNS, command, digest, put, sha


def allocation(index):
    import pynvml as nv
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(index)
    if (nv.nvmlDeviceGetComputeRunningProcesses(h)
            or nv.nvmlDeviceGetGraphicsRunningProcesses(h)
            or nv.nvmlDeviceGetMemoryInfo(h, nv.nvmlMemory_v2).used > 256 << 20
            or nv.nvmlDeviceGetUtilizationRates(h).gpu > 5):
        raise RuntimeError(f"GPU {index} not idle")
    assert "3090" in nv.nvmlDeviceGetName(h)
    return nv.nvmlDeviceGetUUID(h)


def snapshot(out):
    names = []
    for ext in ("py", "cpp", "sh"):
        names.extend(p for p in E1.rglob("*." + ext) if "results" not in p.parts)
    names.extend([E1 / "PLAN.md", E1 / "FALLBACK.md", E1.parent / "MLLM-EVALUATION.md"])
    files = {}
    for src in sorted(names):
        relative = str(src.relative_to(ROOT))
        target = out / "code" / relative
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, target)
        files[relative] = sha(target)
    for f in ("pip.freeze", "s2prune.diff", "assets.json", "historical.json"):
        files[f] = sha(RUNS / "provenance" / f)
    put(out / "snapshot.json", files)
    (out / "tracked.diff").write_bytes(subprocess.check_output(
        ["git", "diff", "HEAD", "--binary"], cwd=ROOT, stderr=subprocess.DEVNULL))
    return digest(files)


def new_id():
    assert os.uname().nodename == "gpu41"
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ-gpu41-") + uuid.uuid4().hex


def launch(gpu, mode, args, parent=None, tag=None):
    assert __debug__ and shutil.disk_usage(RUNS).free > 48 << 30
    gpu_uuid = allocation(gpu)
    run = new_id()
    path = RUNS / "jobs" / run
    path.mkdir()
    cpus = list(range(gpu * 16, gpu * 16 + 8))
    cmd = ["taskset", "-c", f"{cpus[0]}-{cpus[-1]}", sys.executable, "-B", "-u",
           "-m", "ivt." + mode, str(path), *args]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu_uuid, IVT_GPU=gpu_uuid)
    rec = dict(run_id=run, mode=mode, args=args, tag=tag, parent=parent, model=BASELINE,
               git=command("git", "rev-parse", "HEAD"), source=snapshot(path), device=gpu_uuid,
               index=gpu, cpus=cpus, cmd=cmd, cwd=str(E1), start=time.time(),
               disk_free=shutil.disk_usage(RUNS).free)
    put(path / "request.json", rec)
    print("START", run, gpu, mode, *args, flush=True)
    with (path / "output.log").open("x") as log:
        rc = subprocess.call(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=E1)
    end = time.time()
    files = {p.name: [p.stat().st_size, sha(p)] for p in path.iterdir() if p.is_file()}
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    put(path / "exit.json", dict(run_id=run, rc=rc, seconds=end - rec["start"], end=end,
                                 disk_free=shutil.disk_usage(RUNS).free, bytes=size, files=files))
    print("END", run, rc, round(end - rec["start"], 2), flush=True)
    return run, rc


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--parent")
    a.add_argument("--tag")
    a.add_argument("gpu", type=int)
    a.add_argument("mode", choices=("smoke", "quality", "timing", "gate", "repeat"))
    a.add_argument("args", nargs=argparse.REMAINDER)
    opts = a.parse_args()
    _, code = launch(opts.gpu, opts.mode, opts.args, opts.parent, opts.tag)
    sys.exit(code)
