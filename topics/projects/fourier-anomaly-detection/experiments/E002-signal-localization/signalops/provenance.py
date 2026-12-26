"""Stable file formats shared by the trusted join and the RGB-only processes."""
import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(os.environ["E002_RUN"])
HERE = Path(__file__).resolve().parents[1]
ARMS = "LMHN"
BASE = tuple([f'Q{i:02d}' for i in range(1, 25)] + [f'R{i:02d}' for i in range(1, 9)])
PLAN_SHA = "b7cd10365c5707efce8f3859c644a11f3a901d841d705d6da10f28627b7c6480"


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def new_id():
    return f"{stamp()}-{os.uname().nodename}-{uuid.uuid4().hex}"


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_bytes(canonical(obj) + b'\n')
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for buf in iter(lambda: f.read(2**22), b''):
            h.update(buf)
    return h.hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"file fingerprint changed: {path}")
    return path


def capture(label):
    """Snapshot the exact uncommitted code (including untracked files) before launch."""
    import shutil
    target = ROOT / "source" / label
    target.mkdir(exist_ok=False, parents=True)
    files = [HERE/'PLAN.md', HERE/'run.sh'] + [
        f for folder in ["tests", "signalops"] for f in sorted((HERE/folder).glob("*"))
        if f.suffix in {".py", ".cu", ".sh"}
    ]
    files += sorted(HERE.glob('*.py'))
    files += sorted(HERE.glob('*.sh')) if not (HERE/'run.sh').exists() else sorted(p for p in HERE.glob('*.sh') if p.name != 'run.sh')
    record = {}
    for f in files:
        rel = f.relative_to(HERE)
        (target / rel).parent.mkdir(exist_ok=True)
        shutil.copy2(f, target / rel)
        record[str(rel)] = sha(target / rel)
    (target / "git.diff").write_bytes(subprocess.check_output(["git", "diff", "--binary"], cwd=HERE))
    (target / "git.state").write_bytes(subprocess.check_output(["git", "status", "-sb", "-uall"], cwd=HERE))
    write(target/'fingerprints.json', record)
    return dict(id=label, source=digest(record), files=record)


def t0():
    return dict(utc=stamp(), wall=time.time())


def elapsed(clock):
    return dict(start=clock['utc'], end=stamp(), seconds=time.time()-clock['wall'])
