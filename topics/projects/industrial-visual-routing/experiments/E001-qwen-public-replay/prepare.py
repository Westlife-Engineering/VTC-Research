"""Validate public task assets before dispatch. Cache only inside the isolated run."""

from pathlib import Path
from hashlib import sha256, sha1
import csv, json, os, sys, io, collections
import pyarrow.parquet as pq
from PIL import Image
from s2prune import data
from safetensors import safe_open

r, base, old, lat, survey, src = [Path(os.environ[k]) for k in ("R", "DATA", "HIST", "LT", "O", "SRC")]
out = r / "public"
out.mkdir(exist_ok=True)
repo = Path.home() / "vtc-assets"


def load(f):
    return json.loads(f.read_bytes())


def digest(f):
    h = sha256()
    with f.open("rb") as fp:
        for b in iter(lambda: fp.read(1 << 23), b""):
            h.update(b)
    return h.hexdigest()


def verify(f, e):
    assert e.get("bytes", f.stat().st_size) == f.stat().st_size
    h = digest(f)
    if "sha256" in e:
        assert e["sha256"] == h, (e, f)
    if "git_blob" in e:
        assert sha1(f"blob {f.stat().st_size}\0".encode() + f.read_bytes()).hexdigest() == e["git_blob"]
    print(h, f, flush=True)
    return h


def weights(folder, parts):
    idx = load(folder / "model.safetensors.index.json")["weight_map"]
    assert len(set(idx.values())) == parts
    allkeys = {}
    for part in sorted(set(idx.values())):
        with safe_open(str(folder / part), framework="pt") as g:
            for k in g.keys():
                assert k not in allkeys
                allkeys[k] = part
    assert idx == allkeys


def rows(f):
    for batch in pq.ParquetFile(f).iter_batches(50):
        yield from batch.to_pylist()


def pack(name, samples, n, rev, split, dev=0):
    assert len(set(s["id"] for s in samples)) == len(samples) == n
    idmap = {}
    for s in samples:
        p = Path(s["image_path"])
        if p not in idmap:
            with Image.open(p) as im:
                idmap[p] = (digest(p), im.size, im.getexif().get(274, 1))
        h, size, ori = idmap[p]
        s.update(
            group_id=h, sha256=h, size=size, orientation=ori, source=name, split=split, revision=rev
        )
        s["annotation_sha256"] = sha256(
            json.dumps(
                [
                    s["id"],
                    s["question"],
                    s.get("answer", s.get("answers")),
                    s.get("options"),
                    s.get("hint"),
                ],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        s["prompt"] = (
            data.format_prompt(s, name, data.default_instruction(name))
            if name != "OCRBench"
            else s["question"].strip()
        )
    counts = collections.Counter(s["group_id"] for s in samples)
    if name == "POPE":
        assert len(counts) == 500 and set(counts.values()) == {6}
    keys = set(sorted(counts, key=lambda k: sha256(f"42|{name}|{k}".encode()).digest())[:dev])
    for s in samples:
        s["dev"] = s["group_id"] in keys
    dest = out / f"{name}.json"
    dest.with_suffix(".part").write_text(json.dumps(samples, ensure_ascii=False))
    dest.with_suffix(".part").replace(dest)
    print(name, n, len(counts), sum(s["dev"] for s in samples), digest(dest), flush=True)


locks = load(survey / "experiments/assets.lock.json")
if sys.argv[1] == "model":
    for e in locks[0]["files"]:
        verify(base / locks[0]["directory"] / e["path"], e)
    weights(base / locks[0]["directory"], 5)
    for p in sorted((src / "s2prune").glob("*.py")):
        verify(p, {})
elif sys.argv[1] == "MMBench":
    e = locks[2]
    verify(base / e["directory"] / e["files"][0]["path"], e["files"][0])
    ref = next((old / "s-64").glob("attempt-*/output/image_cache/mmbench_en_dev"))
    samples = data.collect_mmbench(str(base / e["directory"]), "en", "dev", out / "images")
    for s in samples:
        p = Path(s["image_path"])
        assert digest(p) == digest(ref / p.name), p
    pack("MMBench", samples, 4329, e["revision"], "dev")
elif sys.argv[1] == "POPE":
    d = lat / "data"
    t = d / "POPE-native"
    e = load(d / "verified.json")[-1]
    verify(Path(e["local"]), e)
    verify(
        t / "coco/coco_pope_adversarial.json",
        dict(sha256="420b3407db1fa9f1187a805dca41cb7b97fd91504e6c2179706188c107fb8ef8"),
    )
    samples = data.collect_pope(str(t), "adversarial")
    byid = {s["id"]: s for s in samples}
    diff = 0
    for x in rows(Path(e["local"])):
        s = byid[str(x["question_id"])]
        assert Path(s["image_path"]).stem == x["image_source"] and s["answer"] == x["answer"]
        assert digest(Path(s["image_path"])) == sha256(x["image"]["bytes"]).hexdigest()
        diff += s["question"] != x["question"]
    assert diff == 57
    pack("POPE", samples, 3000, e["revision"], "adversarial", 32)
elif sys.argv[1] == "TextVQA":
    d = lat / "data"
    f = d / "TextVQA_0.5.1_val.json"
    verify(f, dict(sha256="4ceb5aadc1a41719d0a3e4dfdf06838bcfee1db569a9a65ee67d31c99893081d"))
    gt = {x["question_id"]: x for x in load(f)["data"]}
    images = out / "val_images/train_images"
    images.mkdir(exist_ok=True, parents=True)
    if not (out / f.name).exists():
        (out / f.name).symlink_to(f)
    seen = set()
    for e in load(d / "verified.json")[:3]:
        p = Path(e["local"])
        verify(p, e)
        for x in rows(p):
            k = x["question_id"]
            assert k not in seen and all(x[z] == gt[k][z] for z in ["image_id", "question", "answers"])
            seen.add(k)
            dest = images / (x["image_id"] + ".jpg")
            b = x["image"]["bytes"]
            if dest.exists():
                assert dest.read_bytes() == b
            else:
                dest.write_bytes(b)
    assert seen == gt.keys()
    pack("TextVQA", data.collect_textvqa(str(out)), 5000, e["revision"], "val", 64)
else:
    e = locks[3]
    p = Path(
        next(
            x["files"][0]
            for x in load(repo / "datasets/fourier-llava-snapshots.json")
            if x["repo"] == e["id"] and x["revision"] == e["revision"]
        )
    )
    verify(p, e["files"][0])
    images = out / "ocr"
    images.mkdir(exist_ok=True)
    samples = []
    for i, x in enumerate(rows(p)):
        dest = images / f"{i:04}.img"
        dest.write_bytes(x.pop("image")["bytes"])
        samples.append(dict(**x, id=str(i), category=x["question_type"], image_path=str(dest)))
    pack("OCRBench", samples, 1000, e["revision"], "test")
