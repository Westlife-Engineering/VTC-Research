"""Source snapshot and run metadata: which code, models, data and environment produced the records.

Run before the full round (`source`) and at closeout (`closeout`): an archive of the experiment's code with a
per-file SHA-256 listing, the Git state, the pinned model and data revisions, and the environment file.
"""
from __future__ import annotations

import hashlib
import platform
import socket
import subprocess
import sys
import tarfile

from .config import AD_DIR, EXP, QWEN_DIR, load_pilot
from .cohort import Sample
from .runlog import now, progress, write_json

FILES = ("env.sh", "stage.sh", "pipeline.sh", "PLAN.md", "README.md", "pilot.json", "RUNBOOK.md")
FOLDERS = ("e002", "tests")


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(tag: str = "source") -> dict:
    sample = Sample()
    target = sample.run / "provenance"
    target.mkdir(exist_ok=True)
    files = sorted(path for name in FILES if (path := EXP / name).exists())
    files += sorted(path for folder in FOLDERS for path in (EXP / folder).glob("*.py"))
    listing = {path.relative_to(EXP).as_posix(): sha(path) for path in files}
    (target / f"{tag}.sha256").write_text("".join(f"{value}  {name}\n" for name, value in listing.items()))
    with tarfile.open(target / f"{tag}.tar.gz", "w:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(EXP).as_posix())
    git = lambda *args: subprocess.run(["git", "-C", str(EXP), *args], capture_output=True, text=True, check=True).stdout.strip()
    pilot, freeze = load_pilot(), target / "pip.freeze"
    meta = dict(
        run_id=sample.run.name, host=socket.gethostname(), taken_at=now(), tag=tag,
        git_head=git("rev-parse", "HEAD"), git_branch=git("rev-parse", "--abbrev-ref", "HEAD"),
        git_status=git("status", "--short").splitlines(),
        working_tree_hash=sha(target / f"{tag}.sha256"), source_files=listing,
        snapshot_uri=f"ssh://{socket.gethostname()}{target}/{tag}.tar.gz",
        config_hash=sha(EXP / "pilot.json"),
        models=dict(qwen=dict(revision=pilot["revisions"]["qwen"], path=str(QWEN_DIR)),
                    ad_copilot=dict(revision=pilot["revisions"]["ad_copilot"], path=str(AD_DIR),
                                    modeling_sha256=sha(AD_DIR / "modeling_ad_copilot.py"))),
        data=dict(manifest_sha256=sample.manifest_sha256, real_iad=pilot["revisions"]["real_iad"],
                  lock_sha256=pilot["data"]["lock_sha256"], catalog_sha256=pilot["data"]["catalog_sha256"]),
        environment=dict(python=platform.python_version(), pip_freeze_sha256=sha(freeze) if freeze.exists() else None,
                         pip_freeze_uri=f"ssh://{socket.gethostname()}{freeze}" if freeze.exists() else None),
        environment_path=sys.executable)
    write_json(target / f"{tag}.json", meta)
    progress(f"provenance:{tag} {len(listing)} files, working tree {meta['working_tree_hash'][:16]}, git {meta['git_head'][:10]}")
    return meta


if __name__ == "__main__":
    main(*sys.argv[1:2])
