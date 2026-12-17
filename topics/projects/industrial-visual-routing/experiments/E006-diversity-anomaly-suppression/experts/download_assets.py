"""Download the locked source archives and official checkpoint files."""
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from expert_assets import ASSET_LOCK, git_hash, sha256_file, verify_assets, verify_tree


def download(url, output):
    partial = output.with_name(output.name + ".part")
    subprocess.run(
        ["curl", "-fLsS", "--retry", "3", "--max-time", "600", url, "-o", str(partial)],
        check=True,
    )
    partial.replace(output)


def get_source(root, name, meta):
    api = f"https://api.github.com/repos/{meta['repository']}"
    commit_file = root / "api" / f"{name}.commit.json"
    tree_file = root / "api" / f"{name}.tree.json"
    folder = root / "src" / name
    if folder.exists():
        return
    if not commit_file.exists():
        download(f"{api}/commits/{meta['commit']}", commit_file)
    commit = json.loads(commit_file.read_bytes())
    if (commit["sha"], commit["commit"]["tree"]["sha"]) != (meta["commit"], meta["tree"]):
        raise ValueError(f"Unexpected commit or tree for {name}")
    if not tree_file.exists():
        download(f"{api}/git/trees/{meta['tree']}?recursive=1", tree_file)
    tree = json.loads(tree_file.read_bytes())
    verify_tree(tree, meta["tree"])

    with tempfile.TemporaryDirectory(dir=root / "src", prefix=f".{name}-") as scratch:
        scratch = Path(scratch)
        archive = scratch / "source.tar.gz"
        contents = scratch / "contents"
        download(f"https://codeload.github.com/{meta['repository']}/tar.gz/{meta['commit']}", archive)
        blobs = {item["path"]: item["sha"] for item in tree["tree"] if item["type"] == "blob"}
        extracted = set()
        with tarfile.open(archive, mode="r:gz") as tar:
            for member in tar:
                path = PurePosixPath(member.name)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Unsafe archive path for {name}: {member.name}")
                if member.isdir():
                    continue
                relative = str(PurePosixPath(*path.parts[1:]))
                if not member.isreg() or relative not in blobs or relative in extracted:
                    raise ValueError(f"Unexpected archive entry for {name}: {relative}")
                data = tar.extractfile(member).read()
                if git_hash("blob", data) != blobs[relative]:
                    raise ValueError(f"Git blob hash mismatch for {name}: {relative}")
                target = contents / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                extracted.add(relative)
        omitted = sorted(blobs.keys() - extracted)
        if omitted:
            print(f"{name} Git blob paths omitted by the source archive: {omitted}", flush=True)
        contents.rename(folder)


def main():
    root = Path(sys.argv[1]).resolve()
    for name in ("api", "src", "weights"):
        (root / name).mkdir(parents=True, exist_ok=True)
    lock = json.loads(ASSET_LOCK.read_bytes())
    for name, meta in lock["repositories"].items():
        get_source(root, name, meta)
    for meta in lock["weights"].values():
        path = root / "weights" / meta["file"]
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=root / "weights") as staging:
                file = Path(staging) / meta["file"]
                download(meta["url"], file)
                if file.stat().st_size != meta["bytes"] or sha256_file(file) != meta["sha256"]:
                    raise ValueError(f"Official checkpoint bytes mismatch: {file}")
                file.replace(path)
    verify_assets(root)
    print(f"Verified locked repository and checkpoint bytes in {root}", flush=True)


if __name__ == "__main__":
    main()
