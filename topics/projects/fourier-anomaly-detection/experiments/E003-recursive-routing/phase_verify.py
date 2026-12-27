"""R140. Independent grids, bank/cache provenance, physical rows and same-image replay."""
from collections import Counter
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from control import R, digest, get, sha
import phase_plan as p
from runio import product, rows, sha_tensor


SIGNATURE = {"position_hash_full","ids_hash","mask_hash","visual_hash","n","grid","text_rows"}
FIELDS = SIGNATURE | {"arm","action","readout_arm","branch","steps","x","k","selected","order",
                      "position_hash","active_sha","score","yes","no","id","role","sha256",
                      "cache_sha","hit","defect","coverage","layers","projected"}
CODE = {"phase_plan.py","phase_verify.py","phase_worker.py","test_phase_verify.py","stage_phase.py",
        "PHASE_GRID.md","frontend.py","worker.py","route_arms.py","study.py","runio.py","verify_run.py"}


def grids():
    """Walk eight parallel lines. Row/column runs and wraparound diagonals are explicit."""
    result = {}
    for f in "HVDM":
        for j in range(3):
            ids = []
            for start in range(j, 24, 3):
                for t in range(24):
                    if f == "H":
                        y, x = start, t
                    elif f == "V":
                        y, x = t, start
                    else:
                        y, x = t, (start + (t if f == "D" else -t)) % 24
                    ids.append(24*y+x)
            name = "uniform" if (f,j) == ("H",1) else f"g140_{f}{j}"
            assert len(ids) == len(set(ids)) == 192
            result[name] = sorted(ids)
    families = list(result.values())
    for i, ids in enumerate(families):
        for j, other in enumerate(families[:i]):
            assert len(set(ids).intersection(other)) == (0 if i//3 == j//3 else 64)
    assert [k for k in result if k != "uniform"] == p.ARMS and p.NATIVE == "uniform"
    assert sorted(i//24*24+23-i%24 for i in result["g140_D0"]) == result["g140_M2"]
    return result


def validate(cfg):
    from launch import FROZEN
    level = cfg["level"]
    prev = cfg["repeat_parent"]
    assert cfg["stage"] == p.STAGE == "phase_grid" and cfg["round"] == "R140"
    assert cfg["decision"] == p.DOC and cfg["arms"] == p.ARMS
    assert cfg["positions"] == p.POSITIONS == grids()
    assert all(type(i) is int for ids in cfg["positions"].values() for i in ids)
    assert cfg["samples"] == p.LEVELS[level] and cfg["audit"] is (level != "complete")
    assert cfg["size"] == 672 and cfg["k"] == 192 and 1 <= cfg["max_workers"] <= (6 if level=="smoke" else 8)
    assert not any(cfg.get(k) for k in ("write_cache","reuse_index","extension","cpu_parents"))
    assert CODE <= set(cfg["code"])
    assert (prev is None) == (level == "smoke")
    assert cfg["requires"] == ["R01"]+([prev] if prev else [])
    base = get(FROZEN/"R01.json")
    assert cfg["reference_run"] == base["run_id"]
    assert cfg["cache_run"] == (None if cfg["audit"] else cfg["reference_run"])
    assert all(cfg[k] == base["config"][k] for k in ("size","model","tf32","backend","dtype","readout"))
    assert "uniform" in base["config"]["arms"] and base["config"]["write_cache"]
    if prev:
        old = get(FROZEN/(prev+".json"))["config"]
        assert old["level"] == {"regression":"smoke","complete":"regression"}[level]
        assert all(old[k] == cfg[k] for k in ("stage","round","decision","arms","positions","reference_run"))


def native_rows(needed):
    from study import select_paths
    from verify_run import readlines
    found = {}
    for path in select_paths(["R01"]):
        for r in readlines(path):
            if r["arm"] == "uniform" and r["id"] in needed:
                assert r["id"] not in found
                found[r["id"]] = r
    assert set(found) == needed
    return found


def previous(cfg, frozen):
    from study import info
    from verify_run import readlines
    tag = cfg["repeat_parent"]
    prior = {}
    if tag:
        _, old, _, files = info(tag)
        assert old["decision_hash"] == frozen["decision_hash"]
        for k in ("phase_plan.py","phase_worker.py","phase_verify.py","frontend.py","worker.py"):
            assert old["code"][k] == frozen["code"][k]
        for name in files:
            path = Path(name)
            assert path.name == "predictions.jsonl"
            proof = path.with_name("uniform.jsonl")
            assert sha(proof) == get(path.parent/"done.json")["files"][str(proof)]["sha256"]
            stream = readlines(path)
            for h in readlines(proof):
                sid = h["id"]
                assert sid not in prior
                batch = [next(stream) for _ in p.ARMS]
                assert all(x["id"] == sid for x in batch)
                prior[sid] = digest(batch), digest(h)
            assert next(stream, None) is None
    assert len(prior) == {"smoke":0,"regression":6,"complete":72}[cfg["level"]]
    return prior


def cache_inputs(s, rec, bank, model):
    import torch
    from safetensors import safe_open
    from frontend import cache_path
    sid = s["id"]
    path = cache_path(sid)
    assert rec["image"] == s["sha256"] and rec["file"] == sha(path)
    with safe_open(path, framework="pt", device="cpu") as sf:
        assert sf.metadata() == dict(id=sid, bank=bank, model=model)
        q, pos, slots, ids, mask = [sf.get_tensor(k) for k in ("query","pos","qpos","inputs","mask")]
    assert q.shape == (576,3584) and q.dtype == torch.bfloat16 and q.is_contiguous()
    assert pos.shape == (3,1,613) and ids.shape == mask.shape == (1,613)
    assert slots.shape == (576,) and slots.dtype == ids.dtype == pos.dtype == torch.long
    assert rec["signature"] == dict(visual_hash=sha_tensor(q), ids_hash=sha_tensor(ids),
                                    position_hash_full=sha_tensor(pos), mask_hash=sha_tensor(mask),
                                    n=576, text_rows=37, grid=[24,24])
    visual = np.flatnonzero(ids.numpy()[0] == 151655)
    assert np.array_equal(slots.numpy(), visual) and np.all(np.diff(visual) == 1)
    assert 0 < visual[0] < 37 and (mask.numpy() == 1).all()
    return q.view(torch.uint8).numpy(), pos.numpy(), visual


def expected_hashes(q, pos, visual, layouts):
    """Extract exact BF16 bytes and every preserved text/visual M-RoPE coordinate."""
    text = np.setdiff1d(np.arange(613), visual, assume_unique=True)
    assert len(text) == 37 and text[-1] == 612
    result = {}
    for a, ids in layouts.items():
        ix = np.sort(np.concatenate((text,visual[ids])))
        assert len(ix) == 229 and ix[-1] == 612
        result[a] = sha256(q[ids]).hexdigest(), sha256(pos[:,:,ix].tobytes(order="C")).hexdigest()
    assert len({v[1] for v in result.values()}) == 12
    return result


def annotation(s, ids):
    if not s["label"]:
        return dict(hit=None, defect=None, coverage=None)
    target, weights = s["target"]
    assert 0 < len(target) == len(set(target)) == len(weights)
    kept = set(ids)
    present = [i for i,t in enumerate(target) if t in kept]
    return dict(hit=len(present), defect=len(target), coverage=sum(weights[i] for i in present)/sum(weights))


def _score(r):
    assert all(type(r[k]) is float and math.isfinite(r[k]) for k in ("score","yes","no"))
    assert r["score"] == r["yes"]-r["no"] and max(r["yes"],r["no"]) <= 0


def verify_group(s, rec, old, batch, witness, layouts, hashes):
    assert [r["arm"] for r in batch] == p.ARMS
    assert old["arm"] == p.NATIVE and set(rec["signature"]) == SIGNATURE
    for r in [old, *batch] + ([] if witness is None else [witness]):
        a = r["arm"]
        ids = layouts[a]
        active, position = hashes[a]
        assert all(r[k] == s[k] for k in ("id","role","sha256"))
        assert all(r[k] == v for k,v in rec["signature"].items())
        assert r["branch"] == "single" and r["action"] == a and r["steps"] == 0 and r["x"] is None
        assert r["k"] == 192 and r["selected"] == ids and sorted(r["order"]) == ids
        assert all(type(i) is int for key in ("selected","order") for i in r[key])
        assert r["position_hash"] == position
        assert all(r[k] == v for k,v in annotation(s,ids).items())
        _score(r)
        if r is not old:
            assert set(r) == FIELDS and r["cache_sha"] == rec["file"]
            assert (r["layers"],r["projected"]) == (28,229)
            assert r["readout_arm"] == a and r["order"] == ids and r["active_sha"] == active
    if witness is not None:
        assert witness["arm"] == p.NATIVE
        assert all(witness[k].hex() == old[k].hex() for k in ("score","yes","no"))
    if s["label"]:
        complete = {r["arm"]:r for r in [old,*batch]}
        for f in "HVDM":
            triple = [complete[a] for a in p.fields(f)]
            assert sum(r["hit"] for r in triple) == len(s["target"][0])
            assert math.isclose(sum(r["coverage"] for r in triple),1.,rel_tol=1e-12)


def check(root, f):
    from verify_run import readlines
    from worker import get_cache
    cfg = f["config"]
    validate(cfg)
    data = rows(cfg["samples"])
    n, audit = len(data), cfg["audit"]
    assert n == {"smoke":6,"regression":72,"complete":12221}[cfg["level"]]
    roles = Counter(s["role"] for s in data)
    assert roles == ({"A":n} if audit else {"A":2381,"calibration":9840})
    cache = get_cache(cfg["reference_run"])
    native = native_rows({s["id"] for s in data})
    prior = previous(cfg, f)
    repeat = len(prior)
    layouts = grids()
    banks = {}
    files = sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files) == len(get(root/"state.json")["workers"]) > 0
    for i, path in enumerate(files):
        assert path.parent.name == f"shard-{i:02d}"
        part = sorted(data[i::len(files)], key=product)
        d = get(path.parent/"done.json")
        proof = path.with_name("uniform.jsonl")
        assert set(d["files"]) == ({str(path),str(proof)} if audit else {str(path)})
        assert proof.exists() == audit and d["audit"] == audit and d["arms"] == p.ARMS
        assert d["images"] == len(part) and d["rows"] == len(part)*11
        assert d["primary_forwards"] == len(part)*(11+int(audit))
        assert d["uniform_checks"] == len(part)*int(audit)
        assert d["extra_forwards"] == d["primary_forwards"]*int(audit)
        assert d["id_hash"] == digest([s["id"] for s in part])
        stream = readlines(path)
        extra = readlines(proof) if audit else iter(())
        for s in part:
            sid, name = s["id"], product(s)
            if name not in banks:
                banks[name] = get(R/"bank"/name/"verified.json")["files"]["bank.safetensors"]["sha"]
            rec = cache[sid]
            q, pos, visual = cache_inputs(s, rec, banks[name], cfg["model"])
            expected = expected_hashes(q, pos, visual, layouts)
            batch = [next(stream) for _ in p.ARMS]
            witness = next(extra) if audit else None
            verify_group(s, rec, native.pop(sid), batch, witness, layouts, expected)
            if sid in prior:
                old_batch, old_h = prior.pop(sid)
                assert old_batch == digest(batch)
                if audit:
                    assert old_h == digest(witness)
        assert next(stream,None) is None and next(extra,None) is None
    assert not prior and not native
    return dict(images=n, by_role=dict(roles), predictions=n*11, primary_forwards=n*(11+int(audit)),
                extra_forwards=n*12*int(audit), repeated=repeat*11, uniform_checks=n*int(audit),
                active_checked=n*(11+int(audit)), uniform_positions=n, layouts_sha=digest(layouts))
