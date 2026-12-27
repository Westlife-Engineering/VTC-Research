"""Immutable R01 quality readouts. No lookup by score, action, filename or approximate features."""
from collections import Counter
from contextlib import closing
import hashlib
from itertools import groupby
import json
import math
import os
from pathlib import Path
import sqlite3
import struct
import sys

MODEL = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
READOUT = "all; FP32 log_softmax Yes 9454 - No 2753"
HASHES = ("visual_hash", "position_hash_full", "ids_hash", "mask_hash")
FIELDS = (*HASHES, "n", "text_rows", "grid")
PAYLOAD = struct.Struct(">ddd32s")
PROTOCOL = dict(version=1, source_tag="R01", model=MODEL, readout=READOUT, size=672,
                dtype="BF16", backend="sdpa", tf32=False, k=192)
ROLES = {"A", "calibration"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def hbytes(s):
    check(type(s) is str and len(s) == 64 and bytes.fromhex(s).hex() == s, "invalid SHA256")
    return bytes.fromhex(s)


def signature_key(signature):
    check(set(signature) == set(FIELDS) and signature["n"] == 576 and signature["text_rows"] == 37
          and signature["grid"] == [24, 24] and all(type(x) is int for x in
          [signature["n"], signature["text_rows"], *signature["grid"]]), "invalid prompt signature")
    return b"".join(hbytes(signature[k]) for k in HASHES)


def selection_key(selected):
    # A 576-bit vector is injective here: original ascending order is mandatory.
    check(type(selected) in (tuple, list) and len(selected) in (0, 192), "expected Full [] or 192 rows")
    if not selected:
        return b""
    prev, bits = -1, 0
    for x in selected:
        check(type(x) is int and prev < x < 576, "noncanonical visual indices")
        bits |= 1 << x
        prev = x
    return bits.to_bytes(72, "little")


class Reader:
    """Only for a frozen, SHA-pinned database and the exact same R01 per-ID cache."""
    def __init__(self, relative_path, sha256, *, source_run=None):
        base = Path(os.environ["R"]).resolve(strict=True)
        rel = Path(relative_path)
        check(len(rel.parts) == 4 and rel.parts[0] == "runs" and ".." not in rel.parts
              and rel.parts[2:] == ("out", "readouts.sqlite"), "expected R-relative readout path")
        path = base/rel
        check(path.resolve(strict=True) == path and digest(path) == sha256, "index path or hash mismatch")
        self.db = sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1", uri=True)
        try:
            self.db.execute("PRAGMA query_only=ON")
            meta, = self.db.execute("SELECT data FROM metadata").fetchall()
            self.metadata = json.loads(meta[0])
            check(self.metadata["protocol"] == PROTOCOL and self.metadata["run"] == rel.parts[1],
                  "incompatible readout protocol or run")
            self.source_run = self.metadata["source_run"]
            check(source_run is None or source_run == self.source_run, "R01 source mismatch")
        except BaseException:
            self.close()
            raise

    def lookup(self, sid, signature, sorted_selected):
        check(type(sid) is str and sid, "invalid image ID")
        image = self.db.execute("SELECT id,signature FROM images WHERE sid=?", (sid,)).fetchone()
        check(image is not None, f"unknown R01 sample {sid}")
        check(image[1] == signature_key(signature), f"prompt signature mismatch {sid}")
        selected = selection_key(sorted_selected)
        row = self.db.execute("SELECT arm,payload FROM readouts WHERE image=? AND selected=?",
                              (image[0], selected)).fetchone()
        if row is None:
            return None
        score, yes, no, position = PAYLOAD.unpack(row[1])
        return row[0], dict(score=score, yes=yes, no=no, position_hash=position.hex())

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def prompt(base, sid, rec, image_hash, bank_sha):
    """Authenticate the original cache and read its M-RoPE fields without any GPU calls."""
    import numpy as np
    import torch
    from safetensors import safe_open
    key = hashlib.sha256(sid.encode()).hexdigest()
    file = base/"cache/prompts"/key[:2]/(key+".safetensors")
    check(rec["id"] == sid and rec["image"] == image_hash and digest(file) == rec["file"],
          f"image or cache mismatch {sid}")
    with safe_open(file, framework="pt", device="cpu") as src:
        check(src.metadata() == dict(id=sid, model=MODEL, bank=bank_sha), f"cache identity {sid}")
        ts = [src.get_tensor(k) for k in ("query", "pos", "inputs", "mask")]
        qpos = src.get_tensor("qpos").numpy()
        signature = rec["signature"]
        encoded = signature_key(signature)
        for name, t in zip(HASHES, ts, strict=True):
            raw = memoryview(t.contiguous().view(torch.uint8).numpy()).cast("B")
            check(hashlib.sha256(raw).hexdigest() == signature[name], f"{name} mismatch {sid}")
        query, positions, ids, mask = ts
        check(query.shape == (576,3584) and query.dtype == torch.bfloat16
              and ids.shape == mask.shape == (1,613) and np.all(mask.numpy() == 1)
              and positions.shape == (3,1,613) and positions.dtype == torch.int64
              and qpos.shape == (576,) and np.all(np.diff(qpos) == 1)
              and np.array_equal(qpos, np.flatnonzero(ids.numpy()[0] == 151655)), f"prompt layout {sid}")
        return encoded, positions.numpy().copy(), qpos.copy()


def readouts(rows, sample, verified):
    """Validate one contiguous R01 arm block. Keep only its actual original forwards."""
    import numpy as np
    signature, positions, qpos = verified
    values = {}
    for row in rows:
        arm, sid = row["arm"], sample["id"]
        check((sid, sample["role"], sample["sha256"]) == (row["id"], row["role"], row["sha256"])
              and signature_key({k: row[k] for k in FIELDS}) == signature, f"identity drift {sid}/{arm}")
        selected, order = row["selected"], row["order"]
        key = selection_key(selected)
        check((arm == "Full") == (not key) and row["k"] == (len(selected) or 576)
              and all(type(x) is int for x in order) and selected == sorted(order), f"bad order {sid}/{arm}")
        score, yes, no = row["score"], row["yes"], row["no"]
        check(all(type(x) in (int, float) and math.isfinite(x) for x in (score, yes, no))
              and score == yes-no, f"bad score {sid}/{arm}")
        payload = PAYLOAD.pack(score, yes, no, hbytes(row["position_hash"]))
        if key in values:
            check(values[key] == (row["readout_arm"], payload), f"reused result mismatch {sid}/{arm}")
            continue
        check(row["readout_arm"] == arm, f"nonprimary readout {sid}/{arm}")
        live = np.ones(613, bool)
        if selected:
            live[qpos] = False
            live[qpos[selected]] = True
        expected = hashlib.sha256(positions[:, :, live].tobytes()).hexdigest()
        check(expected == row["position_hash"], f"compressed position mismatch {sid}/{arm}")
        values[key] = (arm, payload)
    return values


def build(path, metadata, paths, arms, samples, authenticate):
    """Streaming insertion. A failed or incomplete DB is never published as the output."""
    check(not path.exists() and not path.with_suffix(".tmp").exists(), "database already exists")
    tmp = path.with_suffix(".tmp")
    counts, seen = Counter(), set()
    with closing(sqlite3.connect(tmp)) as db:
        db.executescript("""
            CREATE TABLE metadata(data TEXT NOT NULL);
            CREATE TABLE images(id INTEGER PRIMARY KEY, sid TEXT UNIQUE NOT NULL, signature BLOB NOT NULL);
            CREATE TABLE readouts(image INTEGER, selected BLOB, arm TEXT NOT NULL, payload BLOB NOT NULL,
                                  PRIMARY KEY(image,selected)) WITHOUT ROWID;
        """)
        db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(metadata, sort_keys=True),))
        for src in paths:
            with Path(src).open("rb") as fp:
                for sid, group in groupby(map(json.loads, fp), key=lambda row: row["id"]):
                    check(sid in samples and sid not in seen, f"foreign or duplicate sample {sid}")
                    seen.add(sid)
                    block = list(group)
                    check([r["arm"] for r in block] == arms, f"missing or unordered arms {sid}")
                    sample = samples[sid]
                    fields = authenticate(sample)
                    unique = readouts(block, sample, fields)
                    image = db.execute("INSERT INTO images(sid,signature) VALUES (?,?)",
                                       (sid, fields[0])).lastrowid
                    db.executemany("INSERT INTO readouts VALUES (?,?,?,?)",
                                   [(image, key, arm, data) for key, (arm, data) in sorted(unique.items())])
                    counts.update(arm for arm, _ in unique.values())
                    if len(seen) % 500 == 0:
                        print("verified", len(seen), "of", len(samples), flush=True)
        check(seen == samples.keys() and counts["Full"] == len(samples), "incomplete sample coverage")
        db.commit()
        check(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "index integrity error")
        check(db.execute("SELECT COUNT(*) FROM readouts").fetchone()[0] == sum(counts.values()),
              "readout count mismatch")
    tmp.replace(path)
    return counts


def main(file):
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only indexing")
    from study import R, get, info, manifest, put
    job = get(file)
    cfg = job["config"]
    check(file == R/"runs"/job["run_id"]/"study.json"
          and cfg["parents"] == cfg["pred"] == ["R01"] and set(cfg["samples"]) == ROLES,
          "requires registered R01, A and calibration")
    root, frozen, status, paths = info("R01")
    parent = frozen["config"]
    check(status["status"] == "verified" and job["parents"] == [root.name]
          and job["receipts"] == {"R01": status["receipt"]} and parent["name"] == "R01"
          and frozen["run_id"] == root.name and frozen["samples"] == job["samples"]
          and set(parent["samples"]) == ROLES and parent["stage"] == "inference"
          and parent["write_cache"] and not parent["cache_run"] and not parent["audit"]
          and all(parent[k] == v for k,v in PROTOCOL.items() if k not in ("source_tag","version")),
          "unverified or incompatible parent")
    arms = parent["arms"]
    check(arms[0] == "Full" and len(set(arms)) == len(arms), "unexpected R01 arm order")
    samples = {}
    for role in sorted(ROLES):
        path = manifest(role)
        check(digest(path) == job["samples"][role], "sample hash drift")
        with path.open("rb") as f:
            for row in map(json.loads, f):
                sid = row["id"]
                check(row["role"] == role and sid not in samples, f"duplicate/foreign sample {sid}")
                samples[sid] = {k: row[k] for k in ("id","role","dataset","product","sha256")}
    review = get(root/"review.json")["details"]
    cache_file = root/"cache_index.json"
    check(digest(cache_file) == review["cache_index"], "cache index hash drift")
    index = get(cache_file)
    check(index.keys() == samples.keys() and len(samples) == review["images"]
          and review["predictions"] == len(arms)*len(samples), "cache index incomplete")
    banks = {}
    for s in samples.values():
        key = s["dataset"]+"/"+s["product"]
        if key not in banks:
            bank = get(R/"bank"/key/"verified.json")
            check(bank["product"] == key and bank["revision"] == MODEL, "wrong product bank")
            banks[key] = bank["files"]["bank.safetensors"]["sha"]

    def verified(sample):
        sid = sample["id"]
        return prompt(R, sid, index[sid], sample["sha256"], banks[sample["dataset"]+"/"+sample["product"]])

    check(paths and all(Path(f).name == "predictions.jsonl" and Path(f).is_relative_to(root/"attempt-001")
                        for f in paths), "non-R01 prediction source")
    metadata = dict(protocol=PROTOCOL, source_run=root.name, run=job["run_id"],
                    source_receipt=status["receipt"], cache_index=review["cache_index"],
                    samples=job["samples"], source_config_hash=frozen["config_hash"],
                    sources={str(Path(p).relative_to(root)): digest(Path(p)) for p in paths})
    out = file.parent/"out"
    out.mkdir()
    db = out/"readouts.sqlite"
    counts = build(db, metadata, paths, arms, samples, verified)
    check(sum(counts.values()) == review["primary_forwards"], "primary forward count mismatch")
    check(all(digest(root/p) == h for p, h in metadata["sources"].items()), "predictions changed")
    h = digest(db)
    with Reader(db.relative_to(R), h, source_run=root.name) as reader:
        check(reader.metadata == metadata, "metadata roundtrip failed")
    summary = dict(**metadata, images=len(samples), predictions=review["predictions"],
                   unique_readouts=sum(counts.values()), primary_by_arm=counts,
                   path=str(db.relative_to(R)), bytes=db.stat().st_size, sha256=h, sqlite=sqlite3.sqlite_version)
    put(out/"summary.json", summary, new=True)
    print("indexed", len(samples), "images,", sum(counts.values()), "unique readouts", h)


if __name__ == "__main__":
    main(Path(sys.argv[1]))

