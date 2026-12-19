"""E007 paths, frozen settings and small helpers."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
TOPIC = EXP.parents[1]
ROOT = TOPIC.parents[2]
R = ROOT / ".tmp/e007"
TOPIC_E6 = TOPIC / "experiments/E006-diversity-anomaly-suppression"
E006_ARCHIVE = Path.home() / "VTC-Research-routing-E006/.tmp/e006"  # read-only
INPUT_HOME = Path.home() / "VTC-Research-routing/.tmp/ivr"  # read-only
MODEL = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct"
SRC = Path.home() / "vtc-assets/baseline-sources/gpu41-official/S2Prune"
PY = Path.home() / "vtc-envs/block-local-official/s2prune/bin/python"
REV = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
S2PRUNE_COMMIT = "de3e6d497bc03e286c29fd79a3e443d76864a140"
PROMPT = "Does this image show a defective product or surface? Answer yes or no only."
DATASETS = ("VisA", "MVTec")
ENDPOINTS = (
    "X_RO_2_LR", "X_RO_2_FO", "X_OO_8_FR", "X_OO_8_FO", "A5_side_3", "A5_side_5",
    "AP192", "ST", "AN",
)
ARMS = (*ENDPOINTS, "D")
ROUTE_NAMES = (
    "P61_160510", "P61_36231", "P61_160690", "P61_36096", "P58_95916", "P58_15776", "P53_72463",
)
ANSWER = (9454, 2753)  # "Yes", "No"
IMAGE_TOKEN = 151655
TAPS = (8, 16, 24)  # vision block outputs used as features
LAYERS = (8, 16, 24, 32)
EPS = 1e-8
BANK_BLOCK = 2048  # E006 merger GEMM boundaries for the stable nearest search
NEIGHBORS = 20  # stable top-k normal rows kept per cell
D1_NEIGHBORS = 10
WINDOWS = (1, 3, 5)
EPSILON_FLOOR = 1e-6  # A5 standard-deviation floor, as E006
_LOCK = threading.Lock()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha256_bytes(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def load(path):
    return json.loads(Path(path).read_bytes())


def put(path, obj, *, pretty=False):
    """Atomic, no-clobber publication inside the E007 run tree."""
    path = Path(path)
    assert R in path.resolve().parents, f"refusing a write outside {R}: {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, sort_keys=True, indent=1, allow_nan=False) if pretty
           else json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")))
    with _LOCK:
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        tmp.write_text(raw + "\n")
        if path.exists():
            tmp.unlink()
            raise FileExistsError(path)
        os.replace(tmp, path)
    return sha256_bytes((raw + "\n").encode())


def log(*parts):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *parts, flush=True)


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # pragma: no cover
        return ""


# Files whose bytes decide the GPU results. Replay and reporting code may change freely.
RUNTIME_FILES = ("common.py", "data.py", "features.py", "bank.py", "select.py", "signals.py", "vision.py",
                 "score.py", "worker.py", "kernel.cpp")


def code_hashes():
    return {name: sha256_file(HERE / name) for name in RUNTIME_FILES}
