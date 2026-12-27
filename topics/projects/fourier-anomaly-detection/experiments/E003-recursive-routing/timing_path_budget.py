"""R123. Audit actual R109 lengths on the R94 11 schedule after the request."""
from __future__ import annotations

import math

import overlap_verify as ov


ARMS = ["b109_Hnormal","b109_short","b109_H_short","b109_L_short","b109_Lnormal"]
FULL = "r94_11"
VARIABLE = {"k","steps","tracks","selected","position_hash","score","yes","no"}
SHARED = (ov.COMMON - VARIABLE) | ov.SCHEDULE
QUALITY_ONLY = ov.QUALITY_ONLY | {"active_sha"}
CODE = ["timing_path_budget.py","test_timing_path_budget.py","TIMING_PATH_BUDGET.md"]


def expected_k(arm,branch,default=192):
    """No dependency on the data set, identity or any saved gate outcome."""
    if arm not in ARMS:
        return default
    assert branch in ("H","L")
    if arm==ARMS[0]:
        return 180
    if arm==ARMS[4]:
        return 84
    if arm==ARMS[1]:
        return 72
    short_on = "H" if arm==ARMS[2] else "L"
    return 72 if branch==short_on else 192


def _upstream():
    # Delay registry imports until provenance or the earlier arms are requested.
    import timing_path_overlap
    return timing_path_overlap


def _schedule_view(row):
    """Only identify the schedule for R94's helpers. Preserve every length and cell."""
    assert row["arm"] in ARMS
    return dict(row,arm=FULL)


def check_library(arm,product,metadata):
    """Same pinned typical bank, one FP64 cut and no per-budget fit."""
    _upstream().check_library(FULL if arm in ARMS else arm,product,metadata)


def check_fit(product,row,metadata):
    """Bind a quality or timing row to the named product and original G66 cutoff."""
    ov.check_fit(product,_schedule_view(row),metadata)
    expected = _upstream()._receipts()[1][product]["typical"]["rules"]["uen"]["mad"]["cut"]
    assert row["signals"]["cut"]==expected


def _indices(values,k):
    assert type(values) is list and len(values)==k
    assert all(type(i) is int and 0<=i<576 for i in values) and len(set(values))==k


def _quality(row,k,low):
    assert row["role"] in ("A","calibration")
    ov._expect(row,readout_arm=row["arm"])
    _indices(row["order"],k)
    assert sorted(row["order"])==row["selected"]
    for key in ov.MAPS | {"active_sha"}:
        ov._hash(row[key])
    h,d,c = row["hit"],row["defect"],row["coverage"]
    if d is None:
        assert h is c is None
    else:
        assert row["role"]=="A" and type(h) is type(d) is int
        assert 0<d<=576 and 0<=h<=min(k,d) and d-h<=576-k
        assert type(c) is float and 0.<=c<=1. and (h==0)==(c==0.) and (h==d)==(c==1.)
    if low:
        for key in ov.RESIDUAL-{"fallback"}:
            ov._hash(row[key])
        assert type(row["fallback"]) is int and 0<=row["fallback"]<=576
        if row["fallback"]==576:
            assert row["residual_sha"]==row["gram_sha"]
    else:
        assert all(row[key] is None for key in ov.RESIDUAL)


def _row(row,*,quality,split="A"):
    assert split in ("A","B") and (split=="A" or not quality)
    assert type(row) is dict and row["arm"] in ARMS
    keys = ov.COMMON | ov.SCHEDULE | {"arm"}
    if quality:
        assert set(row)==keys|QUALITY_ONLY,(row["arm"],set(row)^(keys|QUALITY_ONLY))
    else:
        assert keys<=set(row)<=keys|ov.TIMING,(row["arm"],(set(row)^keys)-ov.TIMING)
        if "pass_id" in row:
            j = row["pass_id"]
            assert type(j) is int and j in (-1,0,1)
            roles = ("latency_warm",) if j==-1 else ((split,"scale") if split=="A" else (split,))
        else:
            roles = ("A","calibration","scale","latency_warm") if split=="A" else (split,)
        assert row["role"] in roles
    ov._schedule(_schedule_view(row),quality)
    assert type(row["id"]) is str and row["id"]
    for key in ov.FIT|ov.HASHES:
        ov._hash(row[key])
    assert all(type(row[z]) is float and math.isfinite(row[z]) for z in ("yes","no","score"))
    assert max(row["yes"],row["no"])<=0. and row["position_hash"]!=row["position_hash_full"]
    assert type(row["grid"]) is list and type(row["tracks"]) is dict
    signals = ov._signals(row)
    low = signals["pool"]<signals["cut"]
    branch = "L" if low else "H"
    action = ov.LOW if low else ov.HIGH
    k = expected_k(row["arm"],branch)
    price = ov._price(row["references"])
    ov._expect(row,**price,grid=[24,24],n=576,text_rows=37,k=k,steps=k,tracks={action:k},
               branch=branch,action=action,x=None,dual=False,local_used=False,residual_used=low,
               score=row["yes"]-row["no"],bank_bytes=price["resident_bytes"]-8)
    _indices(row["selected"],k)
    assert row["selected"]==sorted(row["selected"])
    if quality:
        _quality(row,k,low)


def _bind(row,metadata):
    ov._metadata(FULL,metadata,row["references"])
    ov._same(row,metadata,ov.TRACE|ov.SWITCH)
    assert row["bank_bytes"]==metadata["tensor_bytes"]


def check_quality(row,metadata,*,audit=False):
    """All R123 quality rows use inspect=True. Audit controls the caller's extra pass."""
    assert type(audit) is bool
    _row(row,quality=True)
    _bind(row,metadata)


def check_prefix(row,full):
    """Compare one R123 quality record with the corresponding original R94 11 record."""
    _row(row,quality=True)
    assert full["arm"]==FULL
    ov._row(full,inspect=True)
    ov._same(row,full,SHARED | ov.MAPS | ov.RESIDUAL | {"defect","overlap_audit"})
    k = row["k"]
    assert row["order"]==full["order"][:k]
    assert row["selected"]==sorted(full["order"][:k])
    if k==full["k"]:
        ov._same(row,full,VARIABLE | ov.QUALITY)
    else:
        assert k<full["k"] and row["position_hash"]!=full["position_hash"]
        if row["defect"] is not None:
            added = full["hit"]-row["hit"]
            assert 0<=added<=full["k"]-k
            assert (row["coverage"]==full["coverage"] if added==0
                    else row["coverage"]<full["coverage"])


def check_request(row,metadata,*,product,split="A"):
    if row["arm"] not in ARMS:
        return _upstream().check_request(row,metadata,product=product,split=split)
    _row(row,quality=False,split=split)
    _bind(row,metadata)
    check_fit(product,row,metadata)


def match_path(timed,reference,*,repeat=False,split="A"):
    """Compare a genuine timing request with quality or the other paired pass."""
    if timed["arm"] not in ARMS:
        return _upstream().match_path(timed,reference,repeat=repeat,split=split)
    assert type(repeat) is bool and (split=="A" or repeat)
    _row(timed,quality=False,split=split)
    _row(reference,quality=not repeat,split=split)
    ov._same(timed,reference,ov.COMMON|ov.SCHEDULE|{"arm"})
    if "pass_id" in timed or "pass_id" in reference:
        assert timed.get("pass_id")==int(repeat)
        if repeat:
            assert reference.get("pass_id")==0
        else:
            assert timed["role"]=="A"


def check_same(bykey,arms):
    """Per image, require common inputs, exact equal-length outputs and nested cell sets."""
    requested = [a for a in arms if a in ARMS]
    if not requested:
        return _upstream().check_same(bykey,arms)
    assert bykey and len(set(arms))==len(arms) and {FULL,ov.PARENT}<=set(arms)
    _upstream().check_same(bykey,arms)
    for sid in {i for i,_ in bykey}:
        anchor = bykey[sid,FULL]
        ov._expect(anchor,arm=FULL,id=sid)
        ov._expect(bykey[sid,ov.PARENT],arm=ov.PARENT,id=sid)
        split = "B" if anchor["role"]=="B" else "A"
        ov._row(anchor,inspect=False,split=split)
        by_k = {anchor["k"]:anchor}
        for arm in requested:
            row = bykey[sid,arm]
            ov._expect(row,arm=arm,id=sid)
            _row(row,quality=False,split=split)
            ov._same(row,anchor,SHARED)
            if "pass_id" in anchor or "pass_id" in row:
                ov._same(row,anchor,{"pass_id"})
            peer = by_k.setdefault(row["k"],row)
            if peer is not row:
                ov._same(row,peer,VARIABLE)
        # No priority trace is timed. Strict nesting is the observable test on
        # scale images. For A the registered order is also checked via R123.
        assert len({r["position_hash"] for r in by_k.values()})==len(by_k)
        budgets = sorted(by_k)
        for i,j in zip(budgets,budgets[1:]):
            assert set(by_k[i]["selected"]) < set(by_k[j]["selected"])
