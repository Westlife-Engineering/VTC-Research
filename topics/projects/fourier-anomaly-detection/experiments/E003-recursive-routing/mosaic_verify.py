"""R97. Verify mixed-resolution inputs independently from the packing implementation."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import math
import re
import struct

from control import get, digest
from runio import rows


# (cue, representative corner, substitute the coarse reconstruction for all detail)
MIXED = {
    "m97_residual": ("residual", 0, False),
    "m97_shift": ("shift", 0, False),
    "m97_blur": ("residual", 0, True),
    "m97_blur_shift": ("shift", 0, True),
    "m97_uniform": ("uniform", 0, False),
    "m97_gradient": ("gradient", 0, False),
    "m97_chroma": ("chroma", 0, False),
    "m97_local": ("local", 0, False),
    "m97_corner": ("residual", 3, False),
    "m97_coarse": ("none", 0, False),
}
DENSE = {"m97_336": 336, "m97_392": 392}
ARMS = [*MIXED, *DENSE]
LEVELS = {"smoke": ["smoke"], "regression": ["regression"], "complete": ["A", "calibration"]}
GLOBAL = [7, 15, 23, 31]
KEYS = ("score", "yes", "no", "ids_hash", "position_hash", "mask_hash", "position_hash_full",
        "visual_hash", "text_rows", "grid", "n", "k")
HASHES = ("packed_sha", "pixels_sha", "embed_sha", "window_embed_sha", "rotary_sha",
          "premerge_sha", "merged_sha", "active_sha")


def spec():
    return {a: dict(cue=m, corner=c, blurred=b, fine=16 if m != "none" else 0)
            for a, (m, c, b) in MIXED.items()}


def validate(cfg):
    level = cfg["level"]
    assert cfg["stage"] == "mosaic" and cfg["round"] == "R97" and cfg["arms"] == ARMS
    assert cfg["samples"] == LEVELS[level] and cfg["audit"] == (level != "complete")
    assert cfg["model"] == "cc594898137f460bfe9f0759e9844b3ce807cfb5"
    assert cfg["dtype"] == "BF16" and cfg["backend"] == "sdpa" and cfg["tf32"] is False
    assert cfg["readout"] == "all; FP32 log_softmax Yes 9454 - No 2753"
    assert cfg["mixed"] == spec() and cfg["dense"] == DENSE
    assert cfg["size"] == [672, 336] and cfg["k"] == 0
    assert not any(cfg.get(k) for k in ("cache_run", "write_cache", "reuse_index", "extension"))
    assert cfg["max_workers"] <= (6 if level == "smoke" else 8)
    assert {"mosaic_tower.py", "mosaic_cues.py", "mosaic_verify.py", "frontend.py",
            "test_mosaic_verify.py", "study.py", "stage_mosaic.py"} <= set(cfg["code"])
    assert {"R00c", "R01"} <= set(cfg["requires"])
    prior = cfg["repeat_parent"]
    if level == "smoke":
        assert prior is None
    else:
        from launch import FROZEN
        f = get(FROZEN/(prior+".json"))["config"]
        assert prior in cfg["requires"] and f["stage"] == "mosaic"
        assert f["level"] == ("smoke" if level == "regression" else "regression")
        assert f["arms"] == ARMS and f["mixed"] == spec() and f["dense"] == DENSE


def id_hash(x):
    return sha256(struct.pack("<"+"q"*len(x), *x)).hexdigest()


def expected(fine, corner):
    """Construct by expanding macrocells. No calls into the implementation under test."""
    assert len(fine) == len(set(fine)) and fine == sorted(fine)
    assert all(type(i) is int and 0 <= i < 144 for i in fine)
    source = {}
    for i in range(144):
        y, x = divmod(i, 12)
        for c in range(4) if i in fine else [corner]:
            v, h = divmod(c, 2)
            j = (2*y+v)*24 + 2*x+h
            source[j] = j if i in fine else 576+i
    order = sorted(source)
    wid = lambda j: (j//96)*6 + (j%24)//4
    count = Counter(map(wid, order))
    return dict(keep=order, window_lengths=[4*count[k] for k in range(36)],
                source_sha=id_hash([source[j] for j in order]), window_sha=id_hash(sorted(order, key=wid)))


def hash_ok(x):
    return isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) is not None


def physical(info, fine, keep, corner, active_sha):
    n = 144 + 3*len(fine)
    comp = expected(fine, corner)
    assert keep == comp.pop("keep") and len(keep) == n
    assert info == dict(**comp, corner=corner, fine_count=len(fine), coarse_count=144-len(fine),
                        patch_rows=4*n, merger_rows=n, block_rows=[4*n]*32, global_blocks=GLOBAL)
    assert hash_ok(active_sha)


def row(rec, sample, arm):
    assert (rec["id"], rec["sha256"], rec["role"]) == tuple(sample[k] for k in ("id","sha256","role"))
    assert arm == rec["action"] == rec["readout_arm"] == rec["arm"]
    assert rec["order"] == rec["selected"] == [] and rec["branch"] == "single"
    assert rec["hit"] is rec["defect"] is rec["coverage"] is rec["x"] is None
    assert rec["steps"] == rec["refs"] == 0 and rec["calls"] == 1
    assert rec["yes"] - rec["no"] == rec["score"] and math.isfinite(rec["score"])
    assert rec["yes"] <= 0 and rec["no"] <= 0
    assert all(hash_ok(rec[k]) for k in (*KEYS[3:8], "active_sha"))
    n = rec["k"]
    assert rec["text_rows"] == 37 and rec["lm_rows"] == 37+n
    if arm in DENSE:
        side = DENSE[arm]//28
        assert rec["grid"] == [side, side] and n == rec["n"] == side*side
        assert rec["position_hash"] == rec["position_hash_full"] and rec["active_sha"] == rec["visual_hash"]
        assert rec["tower"] == dict(patch_rows=4*n, merger_rows=n, block_rows=[4*n]*32, global_blocks=GLOBAL)
        assert rec["fine"] == rec["keep_actual"] == [] and rec["views"] == [DENSE[arm]]
    else:
        cue, corner, blur = MIXED[arm]
        assert rec["grid"] == [24, 24] and rec["n"] == 576 and rec["views"] == [672, 336]
        assert rec["position_hash"] != rec["position_hash_full"]
        assert len(rec["fine"]) == (0 if cue == "none" else 16)
        assert n == len(rec["keep_actual"]) and rec["cue"] == cue and rec["blurred"] is blur
        physical(rec["tower"], rec["fine"], rec["keep_actual"], corner, rec["active_sha"])


def compare(batch):
    a = batch["m97_residual"]
    shift = sorted((j//12)*12+(j+6)%12 for j in a["fine"])
    regular = [(1+i*3)*12+1+j*3 for i in range(4) for j in range(4)]
    assert batch["m97_uniform"]["fine"] == regular
    assert batch["m97_shift"]["fine"] == shift
    assert batch["m97_corner"]["fine"] == a["fine"]
    for x,y in (("m97_residual","m97_blur"), ("m97_shift","m97_blur_shift")):
        assert all(batch[x][k] == batch[y][k] for k in ("fine","keep_actual","position_hash","tower"))
    known = {}
    for arm in MIXED:
        v = batch[arm]
        assert all(v[k] == a[k] for k in ("ids_hash", "mask_hash", "position_hash_full"))
        ident = (tuple(v["keep_actual"]), v["blurred"])
        values = [v[k] for k in (*KEYS,"active_sha")]
        assert known.setdefault(ident, values) == values


def check_audit(item, rec):
    assert item["physical"] == [4*rec["k"]]*34+[rec["k"]]
    h = item["hashes"]
    if rec["arm"] in DENSE:
        assert not h
    else:
        assert set(h) == set(HASHES) and all(map(hash_ok, h.values()))
        assert h["active_sha"] == rec["active_sha"]


def check(root, f):
    from verify_run import readlines
    from study import select_paths
    cfg = f["config"]
    validate(cfg)
    files = sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    inputs = rows(cfg["samples"])
    assert len(files) == len(get(root/"state.json")["workers"])
    parent = {}
    if cfg["repeat_parent"]:
        for path in select_paths([cfg["repeat_parent"]]):
            for a in readlines(path):
                key = (a["id"],a["arm"])
                assert key not in parent
                parent[key] = a
    original = {}
    if cfg["audit"]:
        for path in select_paths(["R00c"]):
            for a in readlines(path):
                if a["arm"] == "Full":
                    assert a["id"] not in original
                    original[a["id"]] = a
        assert len(original) == 72
    seen = set()
    count = matched = checks = 0
    by_method = Counter()
    changed = Counter()
    ordered = {}
    if not cfg["audit"]:
        from study import path_for
        assert cfg["cpu_parents"] == ["D97"]
        for a in readlines(path_for("D97","out/observations.jsonl")):
            assert a["id"] not in ordered and a["role"] == "A"
            ordered[a["id"]] = (a["sha256"],a["order"])
        assert len(ordered) == 2381
    for i,path in enumerate(files):
        done = get(path.parent/"done.json")
        subset = inputs[i::len(files)]
        assert done["rows"] == len(subset)*len(ARMS) and done["images"] == len(subset)
        assert done["id_hash"] == digest([s["id"] for s in subset]) and done["arms"] == ARMS
        output = readlines(path)
        if cfg["audit"]:
            audit = readlines(path.parent/"controls.jsonl")
        for sample in subset:
            sid = sample["id"]
            assert sid not in seen
            seen.add(sid)
            if cfg["audit"]:
                control = next(audit)
                assert control["id"] == sid and set(control["arms"]) == set(ARMS)
                z = control["ordinary"]
                assert z == {k:original[sid][k] for k in KEYS}
                assert control["physical"] == [2304]*34+[576]
                assert control["full_sha"] == z["visual_hash"]
                checks += 1
            batch = {}
            for arm in ARMS:
                rec = next(output)
                row(rec, sample, arm)
                if cfg["audit"]:
                    check_audit(control["arms"][arm], rec)
                if (sid,arm) in parent:
                    assert rec == parent.pop((sid,arm)), (sid,arm)
                    matched += 1
                count += 1
                by_method[arm] += rec["k"]
                batch[arm] = rec
            compare(batch)
            if cfg["audit"]:
                for x, z in (("m97_residual","m97_blur"), ("m97_shift","m97_blur_shift")):
                    for key in ("packed_sha","pixels_sha","active_sha"):
                        hashes = [control["arms"][a]["hashes"][key] for a in (x,z)]
                        changed[x+"_"+key] += int(hashes[0]!=hashes[1])
            elif sample["role"] == "A":
                digest_rgb, order = ordered.pop(sid)
                assert digest_rgb == sample["sha256"]
                for arm, (cue, _, _) in MIXED.items():
                    if cue != "none":
                        assert batch[arm]["fine"] == sorted(order[cue][:16])
        assert next(output,None) is None
        if cfg["audit"]:
            assert next(audit,None) is None
    assert len(seen) == len(inputs) and not parent and not ordered
    assert matched == {"smoke":0,"regression":6,"complete":72}[cfg["level"]]*len(ARMS)
    n = len(seen)
    k = {a: by_method[a]//n for a in ARMS}
    assert set(k.values()) == {144, 192, 196}
    return dict(images=n, predictions=count, repeated=matched, primary_forwards=count,
                audit_images=checks, different_detail=dict(changed),
                cue_images=0 if cfg["audit"] else 2381, nominal_patch_rows={a:4*v for a,v in k.items()},
                lm_visual_rows=k, compressed_block_count=32, bank_rows=0)
