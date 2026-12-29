"""Wall-clock, throughput and GPU memory accounting shared by every stage."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from .config import run_dir


def tensor_digest(tensor) -> str:
    import hashlib
    import torch
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def gpu_visible() -> list[str]:
    value = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [] if value == "" else value.split(",")


def _nvidia(args: list[str]) -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return [line.split(", ") for line in out.splitlines() if line.strip()]


def gpu_sample() -> dict:
    """One sample per visible GPU: utilisation, used MiB and this user's compute processes."""
    rows = _nvidia(["--query-gpu=index,utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits"])
    apps = _nvidia(["--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"])
    uuids = _nvidia(["--query-gpu=index,uuid", "--format=csv,noheader"])
    by_uuid = {row[1]: row[0] for row in uuids if len(row) == 2}
    mine = {int(p) for p in subprocess.run(["pgrep", "-u", os.environ.get("USER", "zengzx")],
                                           capture_output=True, text=True).stdout.split()}
    result = {"t": time.time(), "gpus": {}}
    for index, util, used, total in rows:
        if gpu_visible() and index not in gpu_visible():
            continue
        processes = [dict(pid=int(pid), mib=int(mib)) for uid, pid, mib in apps
                     if by_uuid.get(uid) == index and int(pid) in mine]
        result["gpus"][index] = dict(util=int(util), used_mib=int(used), total_mib=int(total), mine=processes)
    return result


class Ledger:
    """Append-only stage events. `start`/`end` pairs carry counters, never derived numbers."""

    def __init__(self, name: str, *, run: Path | None = None, extra: dict | None = None):
        self.run = run or run_dir()
        self.path = self.run / "logs" / "timing.jsonl"
        self.name = name
        self.counts: dict[str, float] = {}
        self.note: dict = {}
        self.meta = dict(host=socket.gethostname(), pid=os.getpid(), name=name, **(extra or {}))
        self._t0 = time.time()

    def _write(self, event: str, **fields):
        row = dict(event=event, t=now(), epoch=round(time.time(), 3), **self.meta, **fields)
        if _cuda_ready():
            import torch
            row["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
            row["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 2**20)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")

    def start(self, **counts):
        self.counts = dict(counts)
        self._t0 = time.time()
        self._write("start", counts=self.counts, gpus=gpu_visible())

    def add(self, **counts):
        for key, value in counts.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"counter {key} must be a number")
            self.counts[key] = self.counts.get(key, 0) + value

    def notes(self, **notes):
        self.note = notes

    def end(self, status: str = "passed"):
        self._write("end", status=status, seconds=round(time.time() - self._t0, 3), counts=self.counts, notes=self.note)


@contextmanager
def stage(ledger: Ledger, **counts):
    """`start` on entry; `end` on exit, marked failed with the error when the stage raises."""
    ledger.start(**counts)
    try:
        yield ledger
    except BaseException as error:
        ledger.notes(error=repr(error)[:400])
        ledger.end(status="failed")
        raise
    ledger.end()


def _cuda_ready() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.is_initialized()
    except Exception:
        return False


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=1, allow_nan=False) + "\n")
    os.replace(tmp, path)


def progress(text: str, run: Path | None = None) -> None:
    """Human-readable one-line status. `echo`-safe for a user returning after a disconnect."""
    run = run or run_dir()
    (run / "progress").mkdir(exist_ok=True)
    with (run / "progress" / "LATEST.md").open("a") as stream:
        stream.write(f"- {now()} {text}\n")
