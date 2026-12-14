"""Private, byte-preserving working-tree snapshot without modifying any Git index."""

from shared.verify_archive import PARENT, ROOT, T, R, digest, load, atomic, ref
from pathlib import Path
import json, os, subprocess, tempfile, hashlib

DST = R / "handover"
TOPIC = ref(T)


def git(*args, rc=(0,)):
    v = subprocess.run(
        ["git", *args], env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"), capture_output=True, check=False
    )
    if v.returncode not in rc:
        raise RuntimeError(v.stderr.decode())
    return v.stdout


def description(p):
    return dict(sha256=digest(p), bytes=p.stat().st_size)


def tree():
    assert git("rev-parse", "HEAD").decode().strip() == PARENT
    assert git("branch", "--show-current").strip() == b"codex/industrial-visual-routing"
    paths = git("ls-files", "--others", "--exclude-standard", "-z", "--", TOPIC).decode().split("\0")
    files = sorted([p for p in paths if p])
    observed = sorted(ref(p) for p in T.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    assert files == observed, (set(files) - set(observed), set(observed) - set(files))
    assert files and all(not Path(p).is_symlink() for p in files)
    return {p: description(Path(p)) for p in files}


def produce(dest):
    record = tree()
    dest.mkdir(exist_ok=True)
    assert not (dest / "manifest.json").exists()
    diff = git("diff", "--no-ext-diff", "--binary", "HEAD", "--")
    (dest / "tracked.diff").write_bytes(diff)
    (dest / "status.txt").write_bytes(git("status", "--short", "--untracked-files=all"))
    patch = dest / "new-files.patch"
    with patch.open("wb") as stream:
        for name in record:
            raw = git(
                "diff", "--binary", "--no-ext-diff", "--no-index", "--", "/dev/null", name, rc=(0, 1)
            )
            assert raw.startswith(b"diff --git ") and b"new file mode " in raw
            stream.write(raw)
    entries = git("apply", "--numstat", "-z", str(patch)).decode()
    rebuilt = {l.split("\t", 2)[-1] for l in entries.split("\0") if l}
    assert set(record) == rebuilt
    assert tree() == record
    summary = dict(
        git=PARENT,
        topic=TOPIC,
        topic_files=len(record),
        new_bytes=sum(v["bytes"] for v in record.values()),
        files=record,
        auxiliary={k: description(dest / k) for k in ("new-files.patch", "tracked.diff", "status.txt")},
    )
    atomic(dest / "manifest.json", summary)
    return summary


def validate(dest):
    r = load(dest / "manifest.json")
    assert r["files"] == tree()
    for f, x in r["auxiliary"].items():
        assert description(dest / f) == x
    assert (dest / "tracked.diff").read_bytes() == git(
        "diff", "--no-ext-diff", "--binary", "HEAD", "--"
    )
    return dict(
        manifest=str(dest / "manifest.json"),
        sha256=digest(dest / "manifest.json"),
        files=r["topic_files"],
        new_bytes=r["new_bytes"],
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--write"]:
        produce(DST)
        print(json.dumps(validate(DST), indent=2))
    elif sys.argv[1:] == ["--dry-run"]:
        with tempfile.TemporaryDirectory(prefix="preview-", dir=R / "tmp") as tmp:
            produce(Path(tmp))
            print(json.dumps(validate(Path(tmp))))
    else:
        assert len(sys.argv) == 1
        print(json.dumps(validate(DST), indent=2))
