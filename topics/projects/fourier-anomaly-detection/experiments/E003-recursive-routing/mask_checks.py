"""Verify all R126 model and TA10 timing records without executing the model."""
from functools import lru_cache
import hashlib

from mask_plan import ARMS, BASE, NATIVE, OVERLAP, PARENT, PROBES, base, mode, opt, step
from control import digest
import timing_budget_evidence as full
import overlap_verify as ov


SOURCE = "076a9b98955abe003ad90f9240372996bbc72d9f24e303346f23b77735106cd7"
GLOBAL = [7, 15, 23, 31]
N = 2304


@lru_cache(maxsize=1)
def signatures():
    # Byte-wise reference. No model calls or use of mask_reuse.geometry/_oracle.
    local = hashlib.sha256()
    for j in range(36):
        row = bytes(64*j) + bytes([1])*64 + bytes(N-64*(j+1))
        local.update(row*64)
    return {"local": local.hexdigest(), "global": hashlib.sha256(bytes([1])*(N*N)).hexdigest()}


def preflight_evidence(info):
    assert info == dict(source_sha=SOURCE, version="4.49.0", layers=32, global_blocks=GLOBAL,
                        width=1280, heads=16, dtype="torch.bfloat16", edges=[532,616,672])


def check_receipt(value, policy, *, audit=False):
    assert policy in ("native", "bounds", "reuse")
    if policy == "native" and not audit:
        assert value is None
        return
    count = 2 if policy == "reuse" else 32
    expected = dict(mode=policy, edge=672, patch_rows=N, layers=32, global_blocks=GLOBAL,
                    local_cu=list(range(0,N+1,64)), global_cu=[0,N], mask_shape=[1,N,N],
                    mask_builds=count, mask_bytes_each=N*N, mask_bytes_built=N*N*count,
                    mask_bytes_retained=2*N*N if count == 2 else 0, source_sha=SOURCE)
    if audit:
        expected.update(verified_calls=32, mask_sha=signatures(), visible={"local":N*64,"global":N*N})
    assert digest(value) == digest(expected) and value == expected


def strip(row):
    arm = row["arm"]
    policy = mode(arm)
    view = dict(row, arm=base(arm))
    check_receipt(view.pop("mask_record"), policy)
    return view


def check_library(arm, product, metadata):
    full.check_library(base(arm), product, metadata)


def check_request(row, metadata, *, product, split="A"):
    assert split == "A"
    full.check_request(strip(row), metadata, product=product, split=split)


def check_row(row, sample, j, arm, k):
    from timing_verify import check_row as original
    assert row["arm"] == arm
    original(strip(row), sample, j, base(arm), k)


def match_path(timed, reference, *, repeat=False, split="A"):
    assert split == "A" and repeat and timed["arm"] == reference["arm"]
    left, right = strip(timed), strip(reference)
    full.match_path(left, right, repeat=True)
    assert payload(left) == payload(right)


def payload(row):
    return {k:v for k,v in row.items() if k not in ov.TIMING}


def check_same(bykey, arms):
    assert arms == ARMS
    ids = {s for s,_ in bykey}
    assert len(bykey) == len(ids)*len(arms)
    for sid in ids:
        records = {a:payload(strip(bykey[sid,a])) for a in arms}
        assert all((row["id"],row["arm"]) == (sid,base(a)) for a,row in records.items())
        for a in NATIVE:
            assert records[a] == records[opt(a)]
        for a in PROBES:
            assert records[a] == records[step(a)]
        ov._same(records[OVERLAP], records[PARENT], ov.COMMON)


def match_quality(cfg, bykey):
    """Check every underlying arm once after exact equality of every execution variant."""
    from timing_verify import match_quality as original
    assert cfg["arms"] == ARMS and cfg["pool"] == "latency_A" and set(cfg["quality"]) == set(ARMS)
    check_same(bykey, ARMS)
    q = {a:cfg["quality"][opt(a)] for a in BASE}
    assert all(q[base(a)] == cfg["quality"][a] for a in ARMS)
    ids = {sid for sid,a in bykey}
    assert len(ids) == 200
    normalized = {(sid,a):strip(bykey[sid,opt(a)]) for sid in ids for a in BASE}
    count = original(dict(cfg,arms=BASE,quality=q), normalized, full.match_path)
    assert count == len(ids)*len(BASE)
    return len(bykey)

def check_setup(setup):
    preflight_evidence(setup["tower"])
    assert set(setup["library"]) == set(setup["resident_bytes"]) == set(ARMS)
    for arm in ARMS:
        assert setup["library"][arm] == setup["library"][opt(base(arm))]
        assert setup["resident_bytes"][arm] == setup["resident_bytes"][opt(base(arm))]
    # Physical payload is shared among aliases in this process, not one model per alias.
    assert setup["execution_payload_bytes"] >= max(setup["resident_bytes"].values()) > 0
