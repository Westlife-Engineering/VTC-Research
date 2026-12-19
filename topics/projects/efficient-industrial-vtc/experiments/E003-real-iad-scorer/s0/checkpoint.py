"""Immutable resumable training states with a digest-bound latest pointer."""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
from io import BytesIO
from pathlib import Path

import torch

from .head import S0Head
from .manifest import is_digest
from .records import REAL, atomic_bytes, canonical, code_fingerprint, read_json, read_locked, sha_bytes


@contextmanager
def locked_run(root: Path, identity: dict, *, resume: bool):
    """Serialize writers and forbid changing a run's data, code, or schedule."""
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = root / "run.json"
        encoded = canonical(identity)
        if resume:
            if record.read_bytes() != encoded:
                raise ValueError("resume input, epoch schedule, or code differs from the frozen run")
        else:
            atomic_bytes(record, encoded)
        yield sha_bytes(encoded)


def write_state(root: Path, run_sha: str, state: dict):
    step = len(state["losses"])
    stream = BytesIO()
    torch.save(dict(run_sha256=run_sha, step=step, state=state), stream)
    payload = stream.getvalue()
    digest = sha_bytes(payload)
    path = root / f"step-{step:05d}-{digest}.pt"
    if path.exists():
        read_locked(path, digest)
    else:
        atomic_bytes(path, payload)
    pointer = dict(step=step, state_sha256=digest, run_sha256=run_sha)
    atomic_bytes(root / "latest.json", canonical(pointer), replace=True)


def read_state(root: Path, run_sha: str):
    pointer = read_json(root / "latest.json")
    if (
        set(pointer) != {"step", "state_sha256", "run_sha256"}
        or pointer["run_sha256"] != run_sha
        or type(pointer["step"]) is not int
        or pointer["step"] < 1
    ):
        raise ValueError("invalid S0 checkpoint pointer")
    step = pointer["step"]
    digest = pointer["state_sha256"]
    if not is_digest(digest):
        raise ValueError("invalid S0 checkpoint digest")
    payload = read_locked(root / f"step-{step:05d}-{digest}.pt", digest)
    checkpoint = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
    if checkpoint["run_sha256"] != run_sha or checkpoint["step"] != step or len(checkpoint["state"]["losses"]) != step:
        raise ValueError("checkpoint payload disagrees with its run and step")
    return checkpoint["state"], digest


def evaluation_head(root: Path, run_sha: str, state_sha: str, *, source_sha: str, host_sha: str, device):
    """Read a complete real S0 learning arm. Verification arms stay sealed."""
    run = read_json(root / "run.json", run_sha)
    if (
        run.get("schema") != "e003-run-v1"
        or run.get("kind") != REAL
        or run.get("source_sha256") != source_sha
        or run.get("host_sha256") != host_sha
        or run.get("mode") not in {"small", "large", "large-equal-steps", "small-only"}
        or run.get("code") != code_fingerprint()
    ):
        raise ValueError("scoring requires a real learning arm with matching source and host")
    state, actual = read_state(root, run_sha)
    if actual != state_sha or len(state["losses"]) != len(run["plan"]["batches"]):
        raise ValueError("evaluation head must be complete and pinned by its exact checkpoint SHA-256")
    head = S0Head(run["head"])
    head.load_state_dict(state["head"], strict=True)
    if any(not torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("nonfinite S0 evaluation head")
    return head.to(device=device, dtype=torch.float32).eval()
