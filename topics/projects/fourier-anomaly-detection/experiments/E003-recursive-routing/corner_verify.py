"""Q62. Authenticate each phase, recover Q22 cycle bit for bit and bind repeated waves."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
from functools import cache

import numpy as np

from control import digest, get, put, sha
import map_store as maps
import row_verify as rv
from runio import grouped, product, rows
from study import info
from verify_run import readlines, state_for


ALL = ("j0", "j1", "j2", "j3")
FILES = ("corner.f32", "corner.jsonl", "banks.jsonl")
FIELDS = tuple(f"layer{t}" for t in maps.TAPS)
SHAPE = (13, 576)
MIRROR = {"small": "Q22s", "validation": "Q22v", "full": "Q22"}
COLUMNS = ("id", "role", "key", "n", "support_index", "image", "visual", "signature", "query", "merger")


def queries(cfg):
    assert cfg["stage"] == "corner_audit" and cfg["focus"] == "corner"
    assert cfg["arms"] == list(ALL) and cfg["maps"] == MIRROR[cfg["map_pool"]]
    return maps.choose(dict(stage="audit", focus="references", samples=cfg["samples"],
                            map_pool=cfg["map_pool"], auxiliary=list(maps.FEATURES)))


def validate(cfg):
    pool = cfg["map_pool"]
    i = list(maps.STAGES).index(pool)
    assert cfg["audit"] == (i < 2) and not any(cfg.get(k) for k in ("cache_run", "write_cache", "reuse_index"))
    assert cfg["prompt_source"] == state_for("R01")[0].name
    assert {"R00a1", "R01", cfg["maps"]} <= set(cfg["requires"])
    assert {"corner_probe.py", "corner_verify.py", "test_corner_probe.py", "row_verify.py", "row_subset.py",
            "row_memory.py", "map_store.py", "frontend.py", "worker.py", "study.py", "audit_gpu.py"} <= set(cfg["code"])
    assert len(queries(cfg)) >= cfg["max_workers"]
    mirror = state_for(cfg["maps"])[1]["config"]
    assert mirror["stage"] == "row_audit" and mirror["samples"] == cfg["samples"] and mirror["map_pool"] == pool
    prior = cfg["repeat_parent"]
    if i:
        assert prior in cfg["requires"]
        old = state_for(prior)[1]["config"]
        assert old["stage"] == cfg["stage"] and old["map_pool"] == list(maps.STAGES)[i-1]
        assert old["arms"] == cfg["arms"] and old["maps"] == MIRROR[old["map_pool"]]
    else:
        assert prior is None


def _phase(j):
    if isinstance(j, str) and j in ALL:
        return ALL.index(j)
    if isinstance(j, (int, np.integer)) and not isinstance(j, bool) and 0 <= j < 4:
        return int(j)
    raise ValueError("expected phase 0..3 or j0..j3")


def four(d, j):
    """Return merger, tap 8, 16, 24 for a shared phase or a specified triple."""
    if d.shape != SHAPE or d.dtype != np.float32:
        raise ValueError("expected a [13,576] FP32 corner block")
    phases = j if isinstance(j, (tuple, list)) else (j,)*3
    if len(phases) != 3:
        raise ValueError("expected one phase per tap")
    return d[[0, *(1+3*_phase(v)+t for t, v in enumerate(phases))]]


def valid_sha(s):
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


@cache
def positions(n):
    """Independent NumPy reconstruction in original support order, never after omission."""
    image, y, x = np.indices((n, 24, 24), dtype="<i8")
    first = 4*((image*24+y)*24+x)
    return tuple(rv.sha_array(first+(image+y+x+j)%4) for j in range(4))


def bank_record(r, support):
    n = r["n"]
    assert n == len(support) == (12 if r["key"] == "MVTec/toothbrush" else 32)
    assert r["ids"] == digest([s["id"] for s in support])
    assert r["positions"] == list(positions(n))
    assert len(r["layers"]) == 3 and all(valid_sha(s) for s in r["layers"])
    assert valid_sha(r["source"])
    assert r["bank"] == digest({k: r[k] for k in ("n", "ids", "source", "layers", "positions")})
    return r["bank"]


def check_row(row, item, basis, bank, d, cycle, audit):
    assert row["id"] == item["id"] and row["image"] == item["sha256"] and row["key"] == product(item)
    assert row["role"] == item["role"] and row["bank"] == bank and valid_sha(bank)
    assert all(row[k] == basis[k] for k in COLUMNS)
    assert len(row["query"]) == 3 and all(valid_sha(s) for s in row["query"])
    if item["role"] == "support":
        assert type(row["support_index"]) is int and 0 <= row["support_index"] < row["n"]
        assert row["signature"] is None
    else:
        assert item["role"] in ("A", "calibration") and row["support_index"] is None
        assert valid_sha(row["signature"])
    assert row["row_count"] == (row["n"]-int(item["role"] == "support"))*576
    assert row["row_count"] == basis["row_counts"]["cycle"]
    assert d.shape == SHAPE and d.dtype == np.float32 and 0 <= d.min() <= d.max() <= 2
    assert rv.sha_array(d[0]) == row["merger"]
    assert cycle.shape == (4, 576) and cycle.dtype == np.float32 and four(d, 0).tobytes() == cycle.tobytes()
    assert len(row["checks"]) == 3
    for c in row["checks"]:
        assert c["masks"] == (4 if audit else 0)
        assert 0 <= c["masked_changes"] <= c["masks"]*576 and 0 <= c["masked_gap"] <= 1.e-5
        assert (c["masked_changes"] == 0) == (c["masked_gap"] == 0)
        if audit:
            assert 0 <= c["full_changes"] <= 576 and 0 <= c["full_gap"] <= 1.e-5
            assert (c["full_changes"] == 0) == (c["full_gap"] == 0)
            if item["role"] != "support":
                assert c["full_gap"] == 0
        else:
            assert "full_gap" not in c and "full_changes" not in c


def previous(tag):
    root, state, status, _ = info(tag)
    cfg = state["config"]
    assert cfg["stage"] == "corner_audit" and cfg["arms"] == list(ALL) and status["status"] == "verified"
    details = get(root / "review.json")["details"]
    index = root / "corner.json"
    assert sha(index) == details["corner_index"] and sha(root / "corner_banks.json") == details["corner_banks"]
    return root, get(index)


def check(root, f):
    cfg = f["config"]
    validate(cfg)
    source, old = rv.previous(cfg["maps"])
    assert source.name in f["parent_run_ids"]
    data = queries(cfg)
    assert set(old) == {r["id"] for r in data}
    prior = {}
    if cfg["repeat_parent"]:
        parent, prior = previous(cfg["repeat_parent"])
        assert parent.name in f["parent_run_ids"] and prior.keys() <= old.keys()
    support = grouped(rows(["support"]))
    size = len(get(root / "state.json")["workers"])
    counts, peaks = Counter(repeated=0), Counter()
    seen, banks = {}, {}
    with ExitStack() as stack:
        # RowEvidence requires the entire manifest. Q22s and Q22v use their own shard counts.
        handles = {}
        for i in range(size):
            folder = maps.folder(root, i)
            done = get(folder / "done.json")
            items = maps.part(data, i, size)
            assert done["images"] == done["rows"] == len(items) > 0
            assert done["id_hash"] == digest([r["id"] for r in items]) and done["arms"] == cfg["arms"]
            assert done["map_pool"] == cfg["map_pool"] and {str(folder / name) for name in FILES} == set(done["files"])
            bank = {}
            for b in readlines(folder / FILES[2]):
                key = b["key"]
                assert key not in bank and banks.setdefault(key, b) == b
                bank[key] = bank_record(b, support[key])
            assert set(bank) == {product(r) for r in items}
            with (folder / FILES[0]).open("rb") as raw:
                for rec, row in zip(items, readlines(folder / FILES[1]), strict=True):
                    sid, key = rec["id"], product(rec)
                    assert sid not in seen and row["shard"] == i and row["distances"]["offset"] == raw.tell()
                    d = maps.unpack(raw, row["distances"], SHAPE)
                    basis = old[sid]
                    ix = basis["shard"]
                    if ix not in handles:
                        handles[ix] = stack.enter_context((maps.folder(source, ix) / rv.FILES[0]).open("rb"))
                    cycle = rv.four(maps.unpack(handles[ix], basis["distances"], rv.SHAPE), "cycle")
                    check_row(row, rec, basis, bank[key], d, cycle, cfg["audit"])
                    assert row["n"] == banks[key]["n"]
                    if rec["role"] == "support":
                        assert support[key][row["support_index"]]["id"] == sid
                    counts[rec["role"]] += 1
                    counts["cycle_equal"] += 1
                    for c in row["checks"]:
                        counts.update(masks=c["masks"], masked_changes=c["masked_changes"],
                                      full_changes=c.get("full_changes", 0))
                        for k in ("masked_gap", "full_gap"):
                            peaks[k] = max(peaks[k], c.get(k, 0.))
                    if sid in prior:
                        before = prior[sid]
                        assert all(before[k] == row[k] for k in (*COLUMNS, "bank", "row_count"))
                        assert before["distances"]["sha256"] == row["distances"]["sha256"]
                        counts["repeated"] += 1
                    seen[sid] = row
                assert raw.read(1) == b""
    assert len(seen) == len(data) == counts["cycle_equal"] and counts["repeated"] == len(prior)
    assert counts["masks"] == 12*len(data)*int(cfg["audit"])
    if cfg["map_pool"] == "full":
        assert len(banks) == 27 and sum(b["n"] for b in banks.values()) == 844
        assert (counts["support"], counts["A"], counts["calibration"]) == (844, 2381, 9840)
    put(root / "corner.json", seen)
    put(root / "corner_banks.json", banks)
    return dict(images=len(seen), products=len(banks), corner_index=sha(root / "corner.json"),
                corner_banks=sha(root / "corner_banks.json"), query_pool=cfg["map_pool"],
                counts=dict(counts), peaks=dict(peaks), source=cfg["maps"], methods=cfg["arms"])


class CornerEvidence:
    def __init__(self, tag):
        self.root, self.index = previous(tag)
        assert set(self.index) == {r["id"] for r in queries(state_for(tag)[1]["config"])}
        self.handles = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for f in self.handles.values():
            f.close()
        self.handles.clear()

    def read(self, r):
        rec = self.index[r["id"]]
        assert (rec["id"], rec["key"], rec["role"], rec["image"]) == (
            r["id"], product(r), r["role"], r["sha256"])
        ix = rec["shard"]
        if ix not in self.handles:
            self.handles[ix] = (maps.folder(self.root, ix) / FILES[0]).open("rb")
        return maps.unpack(self.handles[ix], rec["distances"], SHAPE)
