"""Absolute E003 authorization window. No restarts, submissions or holder changes here."""
from datetime import datetime
from hashlib import sha256
import json
import time

START = "2026-12-26T19:10:47Z"
END = "2026-12-27T07:10:47Z"
LOCK = "c1a26eeecdaef42ffdce6b258daaa529d05354cc66424e55a4d3743e68fc2fa8"
EPOCH = datetime.fromisoformat(END.replace("Z","+00:00")).timestamp()
# Conservative admission margins. The investigator separately estimates the full job and scoring.
GPU_RESERVE = 3600
CPU_RESERVE = 900


def remaining():
    seconds = EPOCH-time.time()
    if seconds<=0:
        raise RuntimeError("E003 experiment window closed at "+END)
    return seconds


def admit(root, reserve=0):
    """Check immutable operator record before each research admission, including retries."""
    if any((root/p).exists() or (root/p).is_symlink() for p in (
            "state/stop","state/finish-watcher","provenance/research-closed.json")):
        raise RuntimeError("researcher stop signal or research closed")
    raw=(root/"state/deadline.json").read_bytes()
    if sha256(raw).hexdigest()!=LOCK:
        raise RuntimeError("check E003 deadline record")
    z=json.loads(raw)
    if z["received_utc"]!=START or z["deadline_utc"]!=END or z["final"] is not True:
        raise RuntimeError("deadline record inconsistent")
    if remaining()<=reserve:
        raise RuntimeError("E003 reserved for scoring or closeout, deadline "+END)
