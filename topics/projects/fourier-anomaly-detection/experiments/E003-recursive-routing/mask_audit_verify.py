"""R126. Reconcile originals, mask witnesses and historical task predictions."""
from __future__ import annotations

from control import E, get, sha, digest
from mask_checks import check_receipt, full, preflight_evidence
from mask_plan import ARMS, BASE, CLOCK, DOC, OVERLAP, PARENT, PROBES, SMALL, LOCAL, base
from runio import rows, product
from timing_verify import match
from verify_run import state_for, readlines
import overlap_verify as ov


STAGE = "mask_audit"
EXT = {OVERLAP:"overlap_path", PARENT:"simple_medoid", SMALL:"reduced", LOCAL:"fork_router"}
QUALITY = {a:{OVERLAP:"R94", PARENT:"R69", SMALL:"R03", LOCAL:"R40"}.get(a,"R01") for a in BASE}
PRIOR = list(dict.fromkeys([*QUALITY.values(), "TA05"]))
CPU = ["D01","D22","G66"]
METHOD = ["mask_plan.py", "mask_reuse.py", "mask_clock.py", "mask_checks.py", "mask_audit_verify.py",
          "stage_mask.py", "test_mask_reuse.py", "test_mask_checks.py", "MASK_REUSE.md", "records/R126.md",
          "timing_budget_evidence.py", "timing_path_budget.py", "timing_path_overlap.py", "timing_path_more.py",
          "timing_paths.py", "timing_verify.py", "online.py", "frontend.py", "timing_schedule.py",
          "overlap_check.py", "overlap_verify.py", "overlap_path.py", "study.py", "cadence.py", "health.py",
          "simple_medoid.py", "fork_router.py", "reduced.py"]
AUDIT = ["mask_audit_worker.py", "worker.py"]


def validate(cfg, frozen=None):
    clock = cfg["stage"] == "latency"
    assert cfg["arms"] == (ARMS if clock else BASE)
    assert cfg["stage"] == ("latency" if clock else STAGE)
    assert cfg["decision"] == (CLOCK if clock else DOC)
    assert set(METHOD) <= set(cfg["code"]) and "budget_clock.py" not in cfg["code"]
    assert cfg["k"] == 192 and cfg["size"] == 672 and cfg["cpu_parents"] == CPU
    assert cfg["extensions"] == EXT and not cfg["extension"]
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index"))
    prev = cfg["repeat_parent"]
    assert cfg["requires"] == PRIOR + ([prev] if prev else [])
    if clock:
        assert cfg["samples"] == ["latency_warm","latency_A"] and cfg["pool"] == "latency_A"
        assert not cfg["audit"] and cfg["cache"] == "pinned_host" and cfg["max_workers"] == 1
        assert prev and cfg["quality"] == {a:QUALITY[base(a)] for a in ARMS}
        assert cfg["passes"] == 2 and cfg["warmup"] == 10 and not cfg.get("rejected_devices")
        assert cfg["health_policy"] == "paired-events-v1" and len(set(cfg["device_priority"])) == 8
        assert cfg["device_priority"] == state_for("TA05")[1]["config"]["device_priority"]
        assert not cfg["frozen_scales"] and not cfg["targets"]
    else:
        assert cfg["round"] == "R126" and cfg["samples"] == (["regression"] if prev else ["smoke"])
        assert set(AUDIT) <= set(cfg["code"]) and cfg["audit"] and 1 <= cfg["max_workers"] <= (8 if prev else 6)
        assert cfg["quality"] == QUALITY
    for name in cfg["requires"]:
        root, f, s = state_for(name)
        assert s["status"] == "verified" and sha(root/"review.json") == s["receipt"]
        src = f["config"]
        assert all(cfg[k] == src[k] for k in ("model","backend","dtype","tf32","readout","size","k"))
        if name == prev:
            n = 72 if clock else 6
            assert src["stage"] == STAGE and src["samples"] == (["regression"] if clock else ["smoke"])
            proof = get(root/"review.json")["details"]
            assert proof["images"] == n and proof["original_matches"] == n*len(BASE)
            assert proof["audit_masks"] == 32*n*(2*len(BASE)+len(PROBES))
            for k in METHOD + ([] if clock else AUDIT):
                assert f["code"][k] == (sha(E/k) if frozen is None else frozen["code"][k]), k
        elif name != "TA05":
            assert {a for a,tag in QUALITY.items() if tag==name} <= set(src["arms"])
            assert src["samples"] == ["A","calibration"] and not src["audit"]
            assert src["stage"] in ("inference","overlap")


def references(ids):
    from study import select_paths
    result = {}
    for name in set(QUALITY.values()):
        for path in select_paths([name]):
            for r in readlines(path):
                if r["id"] in ids and QUALITY.get(r["arm"]) == name:
                    k = r["id"], r["arm"]
                    assert k not in result
                    result[k] = r
    assert len(result) == len(ids)*len(BASE)
    return result


def validate_record(row, ref, item, model, library):
    assert row["arm"] == model
    assert all(row[k] == item[k] for k in ("id","role","sha256"))
    original = row["original"]
    fields = {k:row[k] for k in ("id","role","sha256","arm")}
    assert not set(fields).intersection(original)
    view = dict(original, **fields)
    match(view, ref)
    full.check_request(view, library, product=product(item))
    full.match_path(view, ref)
    assert set(row["layer_sha"]) == {"8","16","24","32"}
    for h in [row["active_sha"], *row["layer_sha"].values()]:
        ov._hash(h)
    if model == "Full":
        assert row["active_sha"] == original["visual_hash"]
    policies = {"native","reuse"} | ({"bounds"} if model in PROBES else set())
    assert set(row["proofs"]) == policies
    for policy,proof in row["proofs"].items():
        check_receipt(proof["audit"], policy, audit=True)
        check_receipt(proof["request"], policy)
        assert digest(original) == proof["result"] == row["restored"]
    return view


def check(root, frozen):
    cfg = frozen["config"]
    validate(cfg, frozen)
    data = rows(cfg["samples"])
    ids = {s["id"] for s in data}
    assert len(data) == len(ids) == (72 if cfg["repeat_parent"] else 6)
    truth = references(ids)
    prev = {}
    if cfg["repeat_parent"]:
        for file in state_for(cfg["repeat_parent"])[0].glob("attempt-001/shard-*/witness.jsonl"):
            for row in readlines(file):
                k = row["id"],row["arm"]
                assert k not in prev
                prev[k] = row
    prior_n = len(prev)
    assert prior_n == (6*len(BASE) if cfg["repeat_parent"] else 0)
    witnesses = sorted(root.glob("attempt-001/shard-*/witness.jsonl"))
    assert len(witnesses) == len(get(root/"state.json")["workers"])
    seen, products = set(), {}
    audited = 2*len(BASE)+len(PROBES)
    cost = 2*audited+len(BASE)
    for i,file in enumerate(witnesses):
        subset = sorted(data[i::len(witnesses)],key=product)
        meta = file.parent/"products.jsonl"
        done = get(file.parent/"done.json")
        assert set(done["files"]) == {str(file),str(meta)} and done["arms"] == BASE
        assert done["id_hash"] == digest([s["id"] for s in subset]) and done["images"] == len(subset)
        assert done["rows"] == len(BASE)*len(subset) and done["primary_forwards"] == cost*len(subset)
        names = []
        for record in readlines(meta):
            preflight_evidence(record["identity"])
            key = record["product"]
            names.append(key)
            assert products.setdefault(key,record) == record
            assert set(record["library"]) == set(BASE) and record["execution_payload_bytes"] > 0
            for model,meta_arm in record["library"].items():
                full.check_library(model,key,meta_arm)
        assert names == sorted({product(s) for s in subset})
        ledger = iter(readlines(file))
        for s in subset:
            sid = s["id"]
            assert sid not in seen
            seen.add(sid)
            library = products[product(s)]["library"]
            layers = views = None
            batch = {}
            for a in BASE:
                row = next(ledger)
                v = validate_record(row, truth.pop((sid,a)), s, a, library[a])
                if layers is None:
                    layers = row["layer_sha"]
                assert layers == row["layer_sha"]
                feature = (tuple(v["selected"]), v["position_hash"])
                if views is None:
                    views = {}
                assert views.setdefault(feature,row["active_sha"]) == row["active_sha"]
                assert prev.pop((sid,a),row) == row
                batch[a] = v
            ov._same(batch[OVERLAP],batch[PARENT],ov.COMMON)
        assert next(ledger,None) is None
    assert not (truth or prev) and seen == ids
    n = len(seen)
    return dict(images=n, products=len(products), original_matches=n*len(BASE), repeated=prior_n,
                primary_forwards=n*cost, audit_masks=32*n*audited, restores=n*len(BASE),
                direct_clocks=n*len(ARMS), roster=digest(ARMS))
