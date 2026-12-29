"""Frozen pilot config, pinned asset locations and the seed hashing convention."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
PILOT = EXP / "pilot.json"
SCHEMA = "lightweight-training/E002/pilot-v1"

QWEN_DIR = Path.home() / "vtc-assets/block-local-official/Qwen2.5-VL-7B-Instruct"
AD_DIR = Path.home() / ("vtc-assets/models-by-rev/jiang-cc/AD-Copilot/"
                        "0081f9363ad871e84475a250cf371cf4b1e53c42")
REALIAD_DATA = Path.home() / "vtc-runs/efficient-industrial-vtc/E003/real-s0/data"

IMAGE_TOKEN = 151655
VISION_START = 151652
VISION_END = 151653
EOS = (151645, 151643)
YES, NO = 9454, 2753


def digest(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pilot(path: Path = PILOT) -> dict:
    pilot = json.loads(Path(path).read_bytes())
    if pilot.get("schema") != SCHEMA or pilot.get("scope") != "pilot-only":
        raise ValueError(f"{path}: not a {SCHEMA} pilot config")
    for name, revision in pilot["revisions"].items():
        if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError(f"malformed revision for {name}")
    if AD_DIR.name != pilot["revisions"]["ad_copilot"]:
        raise ValueError("AD-Copilot snapshot directory is not the pinned revision")
    return pilot


def run_dir() -> Path:
    run = Path(os.environ["E002_RUN"]).resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"E002_RUN does not exist: {run}")
    return run


def hkey(seed: int, domain: str, value) -> bytes:
    """SHA-256 of UTF-8 `seed/domain/text`; composite IDs are compact JSON arrays, never escaped."""
    text = value if isinstance(value, str) else json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    if not isinstance(text, str) or not text:
        raise ValueError("hash input must be a nonempty string or a list of strings")
    return hashlib.sha256(f"{seed}/{domain}/{text}".encode("utf-8")).digest()


def hhex(seed: int, domain: str, value) -> str:
    return hkey(seed, domain, value).hex()
