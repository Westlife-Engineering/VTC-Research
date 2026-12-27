"""TA11. Resolve aliases and allow different tower bytes only *between* policies."""
from control import digest
import mask_checks
import packed_plan as p
import overlap_verify as ov
import timing_budget_evidence as full


INPUT = ("id","role","sha256","position_hash_full","ids_hash","mask_hash","grid","n","text_rows")
EXTRA = ("hit","defect","coverage","active_sha","check")


def unwrap(row):
    name = row["arm"]
    view = dict(row,arm=p.base(name))
    record = view.pop("mask_record")
    if name in p.QUALITY:
        from packed_window import check_receipt
        check_receipt(record,audit=False)
    else:
        mask_checks.check_receipt(record,"reuse")
    return view


def quality_view(row):
    assert row["arm"] in p.QUALITY
    return {k:v for k,v in row.items() if k not in EXTRA}


def check_library(arm,product,metadata):
    model = p.base(arm)
    if model=="Full":
        assert metadata==dict(resident_bytes=0,tensor_bytes=0,statistic_bytes=0)
    full.check_library(model,product,metadata)


def check_setup(setup):
    mask_checks.preflight_evidence(setup["tower"])
    assert set(setup["library"])==set(setup["resident_bytes"])==set(p.ARMS)
    for model in p.BASE:
        a,b = p.packed(model), p.reuse(model)
        assert setup["library"][a] == setup["library"][b]
        assert setup["resident_bytes"][a] == setup["resident_bytes"][b]
    assert setup["execution_payload_bytes"] >= max(setup["resident_bytes"].values()) > 0


def check_request(row,metadata,*,product,split="A"):
    assert split=="A"
    full.check_request(unwrap(row),metadata,product=product,split=split)


def check_row(row,sample,j,arm,k):
    from timing_verify import check_row as original
    assert row["arm"]==arm
    original(unwrap(row),sample,j,p.base(arm),k)


def check_same(bykey,arms):
    assert arms == p.ARMS and bykey
    images = {k[0] for k in bykey}
    assert len(bykey)==len(images)*len(arms)
    for sid in images:
        expected, towers = {}, {}
        for a in arms:
            r=bykey[sid,a]
            assert (r["arm"],r["id"])==(a,sid)
            for k in INPUT:
                assert expected.setdefault(k,r[k]) == r[k],k
            policy = a.split("__")[0]
            assert towers.setdefault(policy,r["visual_hash"]) == r["visual_hash"]
        assert set(towers)=={"reuse","packed"}


def payload(row):
    return {k:v for k,v in row.items() if k not in ov.TIMING}


def match_path(timed,reference,*,repeat=False,split="A"):
    assert repeat and split=="A" and reference["arm"]==timed["arm"]
    full.match_path(unwrap(timed),unwrap(reference),repeat=True)
    assert digest(payload(timed))==digest(payload(reference))


def match_quality(cfg,bykey):
    from timing_verify import match,match_quality as previous
    from verify_run import readlines
    from study import select_paths
    assert cfg["arms"]==p.ARMS and cfg["pool"]=="latency_A"
    check_same(bykey,p.ARMS)
    labels={i for i,a in bykey}
    assert len(labels)==200 and cfg["quality"]==p.parents(cfg["repeat_parent"])
    # The dense parent remains tied to its original quality and implementation receipts.
    dense={(sid,a):unwrap(bykey[sid,p.reuse(a)]) for sid in labels for a in p.BASE}
    old=previous(dict(cfg,arms=p.BASE,quality=p.NATIVE),dense,full.match_path)
    assert old==len(dense)
    # Packed methods have independent, complete RGB quality records.
    known=set()
    for file in select_paths([cfg["repeat_parent"]]):
        for r in readlines(file):
            if r["id"] not in labels:
                continue
            key=r["id"],r["arm"]
            assert key not in known and r["arm"] in p.QUALITY and r["check"] is None
            measured=bykey[key]
            match(r,measured)
            assert digest(payload(measured))==digest(quality_view(r)),key
            known.add(key)
    assert known=={(sid,a) for sid in labels for a in p.QUALITY}
    return old+len(known)
