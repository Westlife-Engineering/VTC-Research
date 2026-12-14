"""Reject links and unsafe paths, stream a private, hash-recorded extraction."""

import json, hashlib, stat, zipfile, tarfile, os, sys, shutil, subprocess, contextlib
from pathlib import Path, PurePosixPath

root = Path(os.environ["IA"])
spec = {
    "MVTec": (
        "2019/mvtec_anomaly_detection.tar.xz",
        5264982680,
        "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d",
    ),
    "VisA": (
        "20220922/VisA_20220922.tar",
        1929840640,
        "2eb8690c803ab37de0324772964100169ec8ba1fa3f7e94291c9ca673f40f362",
    ),
    "TRODO": (
        "1/trodo-v01.zip",
        186580124,
        "fe8a7f9c441a9ba246a07e0eb69d7617c59ec5d502d398ee6cb89972041fb93f",
    ),
    "KSDD2": (
        "20230928/KolektorSDD2.zip",
        853126555,
        "edcdb486809b24f1d17b785e30c52fafc5999554dd5fe18ddf77b61ceb6f36a8",
    ),
}


def extract(ds):
    rel, n, h = spec[ds]
    path = root / ds / rel
    assert (
        path.stat().st_size == n
        and subprocess.check_output(["sha256sum", str(path)]).decode().split()[0] == h
    )
    temp = path.parent / "unpacking"
    final = path.parent / "raw"
    if final.exists():
        raise RuntimeError("refuse overwriting existing data")
    temp.mkdir(exist_ok=True)
    record = {}

    def add(name, stream, size):
        p = PurePosixPath(name)
        assert (
            not p.is_absolute()
            and ".." not in p.parts
            and "\\" not in name
            and p.parts
            and ":" not in p.parts[0]
            and 0 <= size < 2**30
        )
        assert str(p) not in record, p
        target = temp / p
        assert target.resolve().is_relative_to(temp.resolve()) and not target.is_symlink()
        target.parent.mkdir(exist_ok=True, parents=True)
        with stream:
            b = stream.read()
        assert len(b) == size
        target.write_bytes(b)
        record[str(p)] = [size, hashlib.sha256(b).hexdigest()]

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            for m in archive.infolist():
                assert not stat.S_ISLNK(m.external_attr >> 16)
                if not m.is_dir():
                    add(m.filename, archive.open(m), m.file_size)
    else:
        with tarfile.open(path, "r|*") as archive:
            for m in archive:
                if m.isdir():
                    continue
                assert m.isfile(), (m.name, m.type)
                add(m.name, archive.extractfile(m), m.size)
    assert len(record) > 1000
    (path.parent / "extracted.json").write_text(
        json.dumps(dict(archive=rel, sha256=h, files=record), indent=1)
    )
    temp.rename(final)
    print(ds, len(record), sum(x[0] for x in record.values()), list(record)[:4])


if __name__ == "__main__":
    extract(sys.argv[1])
