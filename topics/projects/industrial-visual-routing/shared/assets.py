"""Verify original archives, extracted bytes, checkpoints and relevant fixed sources."""

from __future__ import annotations
import os, sys, hashlib, re, struct, subprocess
from functools import lru_cache
from shared.evidence import *
from shared.holdout import check_seal, LOCK
from shared.registry import PARENT, UP, MET, uri
from shared.statistics_utils import write

SRC = Path(os.environ["SRC"])
KIT = "cb1b907680808ffb3c314b8a34e0c90a7a3db1de"


@lru_cache(None)
def sha(p):
    return digest(p)


def info(p):
    return dict(uri=uri(p), sha256=sha(p), bytes=p.stat().st_size)


def hashes(filename, root=None):
    result = {}
    for l in filename.read_text().splitlines():
        if not re.match(r"^[0-9a-f]{64}\s+", l):
            continue
        h, name = l.split(maxsplit=1)
        p = Path(name) if root is None else root / name
        assert p.is_absolute() and sha(p) == h, (filename, p)
        result[str(p)] = info(p)
    assert result
    return result


def archive(d):
    base = R / "industrial" / d
    (p,) = base.glob("*/*extracted.json")
    obj = load(p)
    pack = base / obj["archive"]
    origin = p.parent / "raw"
    summary = info(pack)
    assert summary["sha256"] == obj["sha256"] == load(R / "inputs/dataset-identity.json")[d]["revision"]
    rows = obj["files"]
    assert {str(t.relative_to(origin)) for t in origin.rglob("*") if t.is_file()} == rows.keys()
    for path, (n, h) in rows.items():
        local = origin / path
        assert local.stat().st_size == n and sha(local) == h, (d, local)
    summary.update(
        extraction=info(p), members=len(rows), expanded_bytes=sum(x[0] for x in rows.values())
    )
    print("archive", d, len(rows), flush=True)
    return summary


def checkpoint(scale, inventory):
    directory = MODELS[scale]
    files = {Path(f).name: meta for f, meta in inventory.items() if Path(f).parent == directory}
    index = load(directory / "model.safetensors.index.json")
    pieces = set(index["weight_map"].values())
    assert pieces <= files.keys() and len(pieces) == (5 if scale == "7B" else 2)
    tensors = {}
    total = 0
    for name in sorted(pieces):
        p = directory / name
        with p.open("rb") as f:
            length = int.from_bytes(f.read(8), "little")
            assert 0 < length < 2**22
            metadata = json.loads(f.read(length))
        metadata.pop("__metadata__", None)
        assert not (tensors.keys() & metadata.keys())
        tensors.update({k: name for k in metadata})
        intervals = sorted(v["data_offsets"] for v in metadata.values())
        assert intervals[0][0] == 0 and intervals[-1][1] + 8 + length == p.stat().st_size
        assert all(x[1] == y[0] for x, y in zip(intervals, intervals[1:]))
        total += intervals[-1][1]
    assert tensors == index["weight_map"] and total == index["metadata"]["total_size"]
    print("weights", scale, len(tensors), total, flush=True)
    return dict(
        revision=REV[scale],
        files=files,
        shards=len(pieces),
        tensor_count=len(tensors),
        tensor_bytes=total,
    )


def data(d):
    p = manifest(d)
    rows = load(p)
    inventory = load(R / "inputs/dataset-identity.json")[d]
    assert inventory["sha256"] == sha(p)
    assert len({s["id"] for s in rows}) == len(rows) == inventory["items"]
    assert {x["revision"] for x in rows} == {inventory["revision"]}
    assert Counter(x["split"] for x in rows) == inventory["splits"]
    for s in rows:
        assert sha(Path(s["image_path"])) == s["sha256"]
        if s.get("mask_path"):
            assert sha(Path(s["mask_path"])) == s["annotation_sha256"]
    item = dict(
        **inventory,
        bytes=p.stat().st_size,
        images=len({s["sha256"] for s in rows}),
        groups=len({s["group_id"] for s in rows}),
    )
    if d in PUBLIC:
        item["source_files"] = hashes(R / "public" / (d + ".log"))
    else:
        item["archive"] = archive(d)
        item["extra"] = {
            q: info(R / "inputs" / (d + "." + q + ".json")) for q in ("blocks", "audit", "near")
        }
        if d == "TRODO":
            item["extra"]["overlay"] = info(R / "inputs/TRODO.review.json")
            item["extra"]["outside"] = info(R / "inputs/outside-window.json")
            item["extra"]["v1"] = info(R / "industrial/TRODO/1/manifest.json")
            item["overlay_counts"] = load(R / "inputs/TRODO.review.json")["counts"]
        if d == "VisA":
            item["extra"]["1cls"] = info(R / "industrial/VisA/20220922/1cls.csv")
    print("verified images", d, len(rows), flush=True)
    return item


def sources():
    req = R / "sources/requests.json"
    replies = (R / "sources/curl.log").read_text()
    result = {}
    for repo, rev, name, first, last in load(req):
        p = R / "sources" / repo / rev / name
        body = p.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(body)).encode() + b"\0" + body).hexdigest()
        assert blob in replies and sha(p) in replies
        license = R / "sources" / repo / rev / "LICENSE"
        result[name + "@" + repo] = dict(
            repository="https://github.com/" + repo,
            revision=rev,
            path=name,
            blob=blob,
            root_license=info(license) if license.exists() else "root LICENSE not found",
            inspected_lines=[first, last],
            **info(p),
        )
    return result


def splits():
    counts = []
    for d in IND:
        samples = load(manifest(d))
        if d == "TRODO":
            samples = reviewed_trodo(samples)
        for label in ("dev", "cal", "test", "quarantined"):
            sub = [s for s in samples if s["split"] == label]
            groups = sorted({s["category"] for s in sub})
            for category in groups + (["all"] if sub else []):
                data = [s for s in sub if s["category"] == category or category == "all"]
                rec = dict(
                    source=d,
                    split=label,
                    category=category,
                    images=len(data),
                    groups=len({s["group_id"] for s in data}),
                    pilot=sum(bool(s.get("pilot")) for s in data),
                )
                if d == "TRODO":
                    vals = [s for s in data if s["gold"]]
                    rec.update(
                        verified=len(vals),
                        numeric_only=len(data) - len(vals),
                        chars=sum(len(s["gold"]) for s in vals),
                        point=sum(s["point"] for s in vals),
                        leading=sum(s["leading"] for s in vals),
                        fixed_jpeg=sum(s["eoi_appended"] for s in data),
                    )
                else:
                    positives = [s for s in data if s["gold"]]
                    normals = [s for s in data if not s["gold"]]
                    rec.update(
                        positive=len(positives),
                        normal=len(normals),
                        micro=sum(s["micro"] for s in positives),
                        low_contrast=sum(s["contrast_bin"] == "low" for s in positives),
                        high_texture=sum(s["texture"] == "high" for s in normals),
                        highlight=sum(s["bright"] for s in normals),
                    )
                counts.append(rec)
    return counts


def main():
    dest = Path(sys.argv[1])
    seal = check_seal()
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == PARENT
    assert (
        subprocess.check_output(["git", "-C", str(SRC), "rev-parse", "HEAD"], text=True).strip() == UP
    )
    assert subprocess.check_output(["git", "-C", str(SRC), "diff"]) == (R / "s2.diff").read_bytes()
    main_files = hashes(R / "public/model.log")
    small_files = hashes(R / "weights3b.sha256")
    kit = hashes(R / "peer/kit.sha256", R / "peer/VLMEvalKit")
    assert sha(SRC / "s2prune/metrics.py") == MET
    out = dict(
        base=PARENT,
        industrial_lock=info(LOCK),
        sealed=seal["timestamp"],
        revisions=REV,
        models={
            scale: checkpoint(scale, inp) for scale, inp in (("7B", main_files), ("3B", small_files))
        },
        data={d: data(d) for d in IND + PUBLIC},
        s2prune=dict(
            repository="https://github.com/yuanyuanjia71-spec/S2Prune",
            revision=UP,
            patch=info(R / "s2.diff"),
            files={Path(k).name: v for k, v in main_files.items() if Path(k).is_relative_to(SRC)},
        ),
        references=sources(),
        vlmeval=dict(repository="https://github.com/open-compass/VLMEvalKit", revision=KIT, files=kit),
        environment={
            k: info(R / k)
            for k in (
                "inference.env",
                "inference-complete.env",
                "analysis.env",
                "extra.env",
                "tools.env",
                "peer/base.env",
                "viewer.env",
            )
        },
        inputs={
            k: info(R / "inputs" / k)
            for k in (
                "7B-texts.json",
                "3B-texts.json",
                "audit-independent.json",
                "timing.json",
                "dataset-identity.json",
            )
        },
    )
    records = splits()
    write(dest / "splits.csv", records)
    atomic(dest / "assets.lock.json", out)
    print(
        "hash lists and split table matched", len(records), sha.cache_info().currsize, flush=True
    )


if __name__ == "__main__":
    main()
