"""D91. Authenticated per-image LM inputs for a diagnostic repeat of D86, never routing."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

from reuse import FIELDS, PAYLOAD, PROTOCOL, ROLES, check, digest, hbytes, signature_key


VERSION = 1
POSITIONS = struct.Struct("<192H")
FILES = ["inputs.jsonl", "index.json", "summary.json"]


def config():
    import score_precision as d86
    return dict(name="D91", kind="analysis", program="exact_inputs.py", decision="records/R91.md",
                parents=["D86", *d86.PRED], pred=list(d86.PRED), arms=list(d86.ARMS),
                samples=["A", "calibration"], outputs=FILES, reserve_bytes=800_000_000,
                code=["score_precision.py", "paired.py", "tables.py", "reuse.py", "frontend.py",
                      "worker.py", "test_exact_inputs.py", "EXACT_INPUTS.md"])


def _packed(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _selection(selected):
    check(type(selected) is list and len(selected) == 192 and
          all(type(i) is int and 0 <= i < 576 for i in selected) and
          all(a < b for a, b in zip(selected, selected[1:])), "noncanonical selected rows")
    return POSITIONS.pack(*selected)


def _payload(record):
    s, yes, no = (record[k] for k in ("score", "yes", "no"))
    check(all(type(v) in (float, int) and math.isfinite(v) for v in (s, yes, no))
          and yes-no == s, "invalid original log-probabilities or difference")
    check("position_hash" in record, "missing compressed position hash")
    return PAYLOAD.pack(s, yes, no, hbytes(record["position_hash"]))


def authenticate(samples, cache):
    """Check the signed cache registry. Actual tensor content is checked by R91 read_cache."""
    check(samples and samples.keys() == cache.keys(), "cache coverage")
    for sid, sample in samples.items():
        slot = cache[sid]
        check(sample["id"] == sid == slot["id"] and sample["role"] in ROLES
              and slot["image"] == sample["sha256"], "R01 cache identity")
        hbytes(slot["image"])
        hbytes(slot["file"])
        signature_key(slot["signature"])


def collect(rows, tag, sources, samples, cache, obs, stop):
    """Retain only compact, lossless D86 evidence across differently sharded input files."""
    expected = {a for a, t in sources.items() if t == tag}
    check(expected, "unreferenced source")
    seen = Counter()
    for j, row in enumerate(rows):
        if j % 10000 == 0:
            stop()
        sid, arm = row["id"], row["arm"]
        check(sid in samples, f"foreign prediction {sid}")
        if arm not in sources:
            continue
        check(arm in expected and arm not in obs[sid], f"wrong source or duplicate {sid}/{arm}")
        sample = samples[sid]
        check(row["role"] == sample["role"] and row["sha256"] == sample["sha256"]
              and all(row[k] == sample[k] for k in ("dataset", "product", "tiny", "label", "group_id")
                      if k in row), f"sample drift {sid}/{arm}")
        signature = {k: row[k] for k in FIELDS}
        signature_key(signature)
        check(signature == cache[sid]["signature"], f"prompt drift {sid}/{arm}")
        selected, order = row["selected"], row["order"]
        key = _selection(selected)
        check(row["k"] == 192 and type(order) is list and len(order) == 192 and
              all(type(i) is int for i in order) and sorted(order) == selected, "trajectory drift")
        branch = row["branch"]
        check(type(branch) is str and branch, "invalid source branch")
        obs[sid][arm] = (key, _payload(row), branch)
        seen[arm] += 1
    check(seen == Counter({a: len(samples) for a in expected}), f"incomplete source {tag}")


def assemble(sample, cache_entry, evidence, arms):
    """One sample only. A disagreement on the same selected input is fatal."""
    check(set(arms) == evidence.keys() and len(arms) == len(evidence), "arm coverage")
    by_input, branches = {}, {}
    for arm in arms:
        key, payload, branch = evidence[arm]
        branches[arm] = branch
        baseline, owners = by_input.setdefault(key, (payload, []))
        check(baseline == payload, f"position/readout conflict {sample['id']}/{arm}")
        owners.append(arm)
    groups = []
    for key, (payload, owners) in by_input.items():
        score, yes, no, position = PAYLOAD.unpack(payload)
        groups.append(dict(selected=list(POSITIONS.unpack(key)), position_hash=position.hex(),
                           yes=yes, no=no, score=score, arms=owners))
    return dict(id=sample["id"], role=sample["role"], sha256=sample["sha256"],
                signature=cache_entry["signature"], cache_sha=cache_entry["file"],
                branches=branches, groups=groups)


def _validate(row, sid, arms, n):
    check(row["id"] == sid and row["role"] in ROLES and len(row["groups"]) == n,
          "row identity or group count")
    hbytes(row["sha256"])
    hbytes(row["cache_sha"])
    signature_key(row["signature"])
    check(set(row["branches"]) == set(arms) and
          all(type(v) is str and v for v in row["branches"].values()), "branch coverage")
    ranks = {a: j for j, a in enumerate(arms)}
    present, keys, previous = set(), set(), -1
    for group in row["groups"]:
        key = _selection(group["selected"])
        _payload(group)
        names = group["arms"]
        check(type(names) is list and names and set(names) <= ranks.keys()
              and names == sorted(set(names), key=ranks.get) and ranks[names[0]] > previous
              and not present.intersection(names) and key not in keys, "invalid input grouping")
        previous = ranks[names[0]]
        keys.add(key)
        present.update(names)
    check(present == ranks.keys(), "missing arm in grouped inputs")


class Reader:
    """Load just the verified offsets. Every read authenticates its own full JSONL line."""

    def __init__(self, index_path, index_sha, *, source_run=None):
        path = Path(index_path)
        if not path.is_absolute():
            check(".." not in path.parts, "expected an R-relative index")
            path = Path(os.environ["R"])/path
        check(path.name == "index.json", "unexpected index name")
        raw = path.read_bytes()
        check(hashlib.sha256(raw).hexdigest() == index_sha, "index hash mismatch")
        index = json.loads(raw)
        self.meta, self._offsets = index["meta"], index["offsets"]
        self.ids = tuple(sorted(self._offsets))
        m = self.meta
        check(m["version"] == VERSION and (source_run is None or m["source_run"] == source_run)
              and len(self.ids) == m["images"] > 0 and len(set(m["arms"])) == len(m["arms"])
              and set(m["arms"]) == m["inputs"].keys()
              and m["predictions"] == len(m["arms"])*len(self.ids), "index metadata mismatch")
        hbytes(m["sha256"])
        pos = count = 0
        for sid in self.ids:
            at, length, sha, n = self._offsets[sid]
            check(sid and all(type(v) is int for v in (at, length, n))
                  and at == pos and length > 0 and 1 <= n <= len(m["arms"]), "invalid offsets")
            hbytes(sha)
            pos += length
            count += n
        check(pos == m["bytes"] and count == m["unique"], "index totals")
        self._file = path.with_name("inputs.jsonl").open("rb", buffering=0)
        if os.fstat(self._file.fileno()).st_size != pos:
            self.close()
            raise ValueError("input size mismatch")

    def __len__(self):
        return len(self.ids)

    def count(self, sid):
        return self._offsets[sid][3]

    def __getitem__(self, sid):
        pos, length, sha, n = self._offsets[sid]
        raw = os.pread(self._file.fileno(), length, pos)
        check(len(raw) == length and hashlib.sha256(raw).hexdigest() == sha, f"input hash mismatch {sid}")
        row = json.loads(raw)
        _validate(row, sid, self.meta["arms"], n)
        return row

    def rows(self, ids=None):
        for sid in (self.ids if ids is None else ids):
            yield self[sid]

    def __iter__(self):
        return self.rows()

    def close(self):
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def build(out, meta, samples, cache, obs, stop):
    """Write in stable image/arm order and validate an independent random-access readback."""
    arms = meta["arms"]
    check(samples.keys() == cache.keys() == obs.keys(), "incomplete image coverage")
    offsets, h, counts = {}, hashlib.sha256(), Counter()
    out.mkdir()
    with (out/"inputs.jsonl").open("xb") as fp:
        for i, sid in enumerate(sorted(samples)):
            if i % 500 == 0:
                stop()
            row = assemble(samples[sid], cache[sid], obs[sid], arms)
            data = _packed(row)+b"\n"
            n = len(row["groups"])
            offsets[sid] = [fp.tell(), len(data), hashlib.sha256(data).hexdigest(), n]
            h.update(data)
            fp.write(data)
            counts[row["role"]+"_images"] += 1
            counts[row["role"]+"_unique"] += n
        size = fp.tell()
    check(size < 800_000_000, "unexpected grouped input volume")
    m = dict(meta, version=VERSION, images=len(samples), predictions=len(samples)*len(arms),
             unique=sum(v[3] for v in offsets.values()), bytes=size, sha256=h.hexdigest())
    index = out/"index.json"
    index.write_bytes(_packed(dict(meta=m, offsets=offsets)))
    index_sha = digest(index)
    with Reader(index, index_sha, source_run=m["source_run"]) as reader:
        check(reader.meta == m and reader.ids == tuple(sorted(samples)), "metadata roundtrip")
        for i, row in enumerate(reader):
            if i % 500 == 0:
                stop()
            sid = row["id"]
            check(row == assemble(samples[sid], cache[sid], obs[sid], arms), "grouped input roundtrip")
    check(digest(out/"inputs.jsonl") == m["sha256"], "file changed")
    summary = dict(m, index_sha=index_sha, counts=dict(counts))
    (out/"summary.json").write_bytes(_packed(summary))
    return summary


def registry(st, job):
    import paired
    import score_precision as d86
    cfg = config()
    check(job["config"] == cfg and job["name"] == "D91" and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
          "unexpected study")
    paths = [st.manifest(role) for role in cfg["samples"]]
    check(job["samples"] == {p.stem: st.sha(p) for p in paths}, "manifest drift")
    samples = paired.manifests(*paths)
    check(Counter(r["role"] for r in samples.values()) == {"A": 2381, "calibration": 9840}
          and len(cfg["arms"]) == len(set(cfg["arms"])) == 28, "D86 scope")
    root, state, status, _ = st.info("D86")
    summary = st.get(st.path_for("D86", "out/summary.json"))
    sources = summary["inputs"]
    check(state["config"] == d86.config() and state["code"]["score_precision.py"] == job["code"]["score_precision.py"]
          and state["samples"] == summary["samples"] == job["samples"]
          and state["receipts"] == summary["receipts"] and summary["scale"] == d86.SCALE
          and summary["rows"] == len(samples)*len(cfg["arms"])
          and set(sources) == set(cfg["arms"]) and set(sources.values()) == set(cfg["pred"]),
          "D86 source mismatch")
    roots, receipts = {"D86": root.name}, {"D86": status["receipt"]}
    files = {}
    for tag in cfg["pred"]:
        st.check_stop()
        folder, frozen, accepted, paths = st.info(tag)
        roots[tag], receipts[tag] = folder.name, accepted["receipt"]
        check(state["receipts"][tag] == receipts[tag] and folder.name in state["parents"]
              and all(frozen["samples"][k] == v for k, v in job["samples"].items()), "source lineage")
        files[tag] = [p for p in paths if Path(p).name == "predictions.jsonl"]
        check(files[tag] and all(Path(p).is_relative_to(folder) for p in files[tag]), "source file")
        if tag == "R01":
            parent = frozen["config"]
            check(parent["name"] == "R01" and parent["stage"] == "inference" and parent["write_cache"]
                  and not parent["audit"] and not parent["cache_run"]
                  and all(parent[k] == v for k,v in PROTOCOL.items() if k not in ("source_tag", "version")),
                  "wrong R01 protocol")
            review = st.get(folder/"review.json")
            cache_index = st.sha(folder/"cache_index.json")
            check(review["cache_index"] == review["details"]["cache_index"] == cache_index
                  and review["details"]["images"] == len(samples), "cache index receipt")
            cache = st.get(folder/"cache_index.json")
            authenticate(samples, cache)
    check(job["parents"] == list(roots.values()) and job["receipts"] == receipts, "study registration")
    meta = dict(run=job["run_id"], source_run=roots["R01"], source_receipt=receipts["R01"],
                cache_index=cache_index, samples=job["samples"], arms=cfg["arms"], inputs=sources,
                parents=roots, receipts=receipts, config_hash=job["config_hash"])
    return samples, cache, files, meta


def main(path):
    import paired
    import study as st
    job = st.get(path)
    samples, cache, files, meta = registry(st, job)
    obs = {sid: {} for sid in samples}
    for tag, paths in files.items():
        collect(paired.records(paths), tag, meta["inputs"], samples, cache, obs, st.check_stop)
        print("verified", tag, flush=True)
    summary = build(path.parent/"out", meta, samples, cache, obs, st.check_stop)
    print(summary["predictions"], "observations,", summary["unique"], "distinct per-image inputs", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
