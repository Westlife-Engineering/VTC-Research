"""Fetch compatible, version-pinned wheels and verify the PyPI release hashes."""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename


TAGS = {tag: i for i, tag in enumerate(sys_tags())}


def download(spec, directory):
    package, version = spec.split("==")
    metadata = subprocess.check_output(
        ["curl", "-fLsS", "--retry", "3", "--max-time", "60", f"https://pypi.org/pypi/{package}/{version}/json"]
    )
    candidates = []
    for item in json.loads(metadata)["urls"]:
        if item["packagetype"] != "bdist_wheel" or item["yanked"]:
            continue
        _, _, _, tags = parse_wheel_filename(item["filename"])
        priorities = [TAGS[tag] for tag in tags if tag in TAGS]
        if priorities:
            candidates.append((min(priorities), item["filename"], item))
    if not candidates:
        raise ValueError(f"No matching wheel for {spec}")
    _, name, item = min(candidates, key=lambda candidate: candidate[:2])
    path = directory / name
    expected = item["digests"]["sha256"]
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        partial = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", "--max-time", "160", item["url"], "-o", str(partial)],
            check=True,
        )
        if hashlib.sha256(partial.read_bytes()).hexdigest() != expected:
            raise ValueError(f"PyPI wheel hash mismatch: {name}")
        partial.replace(path)
    return dict(package=package, version=version, file=name, sha256=expected, url=item["url"])


def main():
    directory = Path(sys.argv[1])
    directory.mkdir(parents=True, exist_ok=True)
    requirements = Path(__file__).with_name("requirements.txt").read_text().splitlines()
    with ThreadPoolExecutor(max_workers=4) as workers:
        lock = list(workers.map(lambda spec: download(spec, directory), requirements))
    (directory / "wheel-lock.json").write_text(json.dumps(lock, indent=2) + "\n")


if __name__ == "__main__":
    main()
