"""R94 offline checks. No routing imports, mutable registry, model state or device access."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import re


ARMS = ["r94_00","r94_10","r94_01","r94_11"]
PARENT = "r69_mad"
GATE = "r66_typical_uen_mad"
LOW,HIGH = "X_RO_2_FO","X_OO_8_FO"
TAPS = [8,16,24]
MIDDLE = ["layer8","layer16","layer24"]
PRE = [*MIDDLE,"merger"]
LATE = ["merger",*MIDDLE]
FIT = {"bank_signature","fit_sha","fits_sha"}
TRACE = FIT | set("gate_arm references middle_rows pair_count merger_bytes middle_bytes "
                  "resident_bytes statistic_bytes".split())
SWITCH = {"parent","early_upload","early_search"}
SCHEDULE = SWITCH | set("upload_order consume_order search_order hook_layers copy_waits "
                        "search_joined merger_queries upload_count".split())
HASHES = {"sha256","visual_hash","position_hash_full","ids_hash","mask_hash","position_hash"}
COMMON = HASHES | TRACE | set("id role k action steps tracks branch x dual local_used residual_used "
                             "signals bank_bytes selected score yes no grid n text_rows".split())
MAPS = {"maps_sha","merger_sha","gram_sha"}
RESIDUAL = {"nn_sha","direction_sha","residual_sha","fallback"}
QUALITY = MAPS | {"order","hit","defect","coverage"}
QUALITY_ONLY = QUALITY | RESIDUAL | {"overlap_audit","readout_arm"}
TIMING = set("pass_id request uuid pid before after start_ns end_ns ms peak_bytes reserved_bytes "
             "all_products_bytes".split())


def _json(x):
    return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)


def _same(a,b,keys):
    for k in keys:
        why = (a.get("arm"),a.get("id"),k)
        assert k in a and k in b,why
        assert _json(a[k])==_json(b[k]),why


def _expect(a,**values):
    _same(a,values,values)


def _hash(x):
    assert type(x) is str and re.fullmatch("[0-9a-f]{64}",x)


def _switch(arm):
    assert arm in ARMS
    return dict(parent=PARENT,early_upload=arm in ("r94_10","r94_11"),
                early_search=arm in ("r94_01","r94_11"))


def _price(n):
    assert type(n) is int and n in (12,32)
    rows = n*576
    merger = rows*3584*2
    middle = 3*rows*1280*2
    return dict(gate_arm=GATE,references=n,merger_bytes=merger,middle_bytes=middle,
                middle_rows=rows,pair_count=3*2304*rows,statistic_bytes=8,
                resident_bytes=merger+middle+8)


def _cold(c,n):
    p = _price(n)
    # Product.fit stores two FP64 arrays for each field, PKB and MS.
    # The generic P61 and merger-only statistics are distinct from the G66 cut.
    assert type(c) is dict and type(c.get("fits_json")) is int and c["fits_json"]>0
    expected = dict(merger=p["merger_bytes"],mapped_middle=4*p["middle_bytes"],
                    gathered_middle=p["middle_bytes"],local_indices=3*3*n*576,
                    normal=n*4*576*4,dist=n*4,legacy_stats=2*((4+2)+(1+2))*8,
                    fits_json=c["fits_json"])
    assert _json(c)==_json(expected)


def _metadata(arm,m,n):
    price = _price(n)
    extra = {"tensors","tensor_bytes","pinned","source","normal","cold","high_action"}
    assert type(m) is dict and set(m)==TRACE|SWITCH|extra
    tensors = {key:n*576*1280*2 for key in MIDDLE}
    tensors["merger"] = price["merger_bytes"]
    _expect(m,**price,**_switch(arm),high_action=HIGH,pinned=True,tensors=tensors,
            tensor_bytes=sum(tensors.values()))
    _cold(m["cold"],n)
    for k in FIT|{"source","normal"}:
        _hash(m[k])


def check_library(arm,product,metadata):
    """Check one deployable product. This does not add up aliased process storage."""
    assert type(product) is str and re.fullmatch(r"(MVTec|VisA)/[^/]+",product)
    _metadata(arm,metadata,12 if product=="MVTec/toothbrush" else 32)


def _signals(row):
    s = row.get("signals")
    assert type(s) is dict and set(s)=={"pool","cut"}
    assert all(type(x) is float and math.isfinite(x) for x in s.values())
    assert 0.<=s["pool"]<=128.
    assert s["cut"]/8.*8.==s["cut"]
    return s


def check_fit(product,row,metadata):
    """Join a manifest product to the raw FP64 threshold wrapped by the G66-scale receipt."""
    check_library(row["arm"],product,metadata)
    _same(row,metadata,TRACE|SWITCH)
    payload = dict(file=metadata["fits_sha"],product=product,normal=metadata["normal"],
                   gate=GATE,threshold=_signals(row)["cut"]/8.)
    assert sha256(_json(payload).encode("utf-8")).hexdigest()==row["fit_sha"]


def _schedule(row,inspect):
    policy = _switch(row["arm"])
    early,search = policy["early_upload"],policy["early_search"]
    consumed = PRE if search else LATE
    assert all(type(row[k]) is list for k in ("upload_order","consume_order","hook_layers","search_order"))
    _expect(row,**policy,upload_order=PRE if early else consumed,consume_order=consumed,
            hook_layers=TAPS if search else [],search_order=TAPS,copy_waits=4 if early else 0,
            search_joined=search,merger_queries=1,upload_count=4)
    if inspect:
        # Enqueue order, not a claim about the device's execution intervals.
        event = row["overlap_audit"]
        assert type(event) is dict and type(event.get("timeline")) is list
        begin = ["send_"+key for key in PRE] if early else []
        def consume(key):
            return (["send_"+key] if not early else []) + ["take_"+key]
        layers = []
        for t in TAPS:
            if search:
                layers.append(f"hook_{t}")
            layers.extend(consume(f"layer{t}"))
            layers.append(f"search_{t}")
        merge = [*consume("merger"),"merger"]
        body = [*layers,"prepared",*merge,"join"] if search else ["prepared",*merge,*layers]
        trace = [*begin,"prepare",*body,"maps_host","selected"]
        _expect(row,overlap_audit=dict(timeline=trace,remaining_uploads=0,remaining_maps=0,
                                       remaining_blocks=0,remaining_hooks=0,remaining_similarity=False))


def _ids(values):
    assert type(values) is list and len(values)==192
    assert all(type(v) is int and 0<=v<576 for v in values) and len(set(values))==192


def _quality(row):
    _expect(row,readout_arm=row["arm"])
    _ids(row["order"])
    assert sorted(row["order"])==row["selected"]
    for k in MAPS:
        _hash(row[k])
    h,d,c = row["hit"],row["defect"],row["coverage"]
    if d is None:
        assert h is c is None
    else:
        assert row["role"]=="A" and type(h) is type(d) is int
        assert 0<d<=576 and 0<=h<=min(192,d) and d-h<=384
        assert type(c) is float and 0.<=c<=1. and (h==0)==(c==0.) and (h==d)==(c==1.)


def _row(row,*,inspect,parent=False,split="A"):
    assert split in ("A","B") and (split=="A" or not inspect)
    assert type(row) is dict and type(inspect) is bool
    keys = COMMON|{"arm"}
    if parent:
        assert inspect and row.get("arm")==PARENT
        keys |= QUALITY|{"readout_arm","cold"}
        assert set(row)==keys,(PARENT,set(row)^keys)
    else:
        keys |= SCHEDULE
        if inspect:
            keys |= QUALITY_ONLY
            assert set(row)==keys,(row.get("arm"),set(row)^keys)
        else:
            assert keys<=set(row)<=keys|TIMING,(row.get("arm"),(set(row)^keys)-TIMING)
        _schedule(row,inspect)
    assert type(row["id"]) is str and row["id"]
    if inspect:
        assert row["role"] in ("A","calibration")
        _quality(row)
    elif "pass_id" in row:
        j = row["pass_id"]
        assert type(j) is int and j in (-1,0,1)
        assert row["role"] in (("latency_warm",) if j==-1 else ((split,"scale") if split=="A" else (split,)))
    else:
        # Also permit an offline projection of a quality record for a schema check.
        assert row["role"] in (("A","calibration","scale","latency_warm") if split=="A" else ("B",))
    for k in FIT|HASHES:
        _hash(row[k])
    assert all(type(row[k]) is float and math.isfinite(row[k]) for k in ("score","yes","no"))
    assert max(row["yes"],row["no"])<=0.
    assert type(row["grid"]) is list and type(row["tracks"]) is dict
    _ids(row["selected"])
    assert row["selected"]==sorted(row["selected"])
    s = _signals(row)
    low = s["pool"]<s["cut"]
    action = LOW if low else HIGH
    price = _price(row["references"])
    _expect(row,**price,grid=[24,24],n=576,text_rows=37,steps=192,k=192,x=None,
            branch="L" if low else "H",action=action,tracks={action:192},dual=False,
            residual_used=low,local_used=False,bank_bytes=price["resident_bytes"]-8,
            score=row["yes"]-row["no"])
    if parent:
        _cold(row["cold"],row["references"])
    elif inspect:
        if low:
            for k in RESIDUAL-{"fallback"}:
                _hash(row[k])
            assert type(row["fallback"]) is int and 0<=row["fallback"]<=576
            if row["fallback"]==576:
                assert row["residual_sha"]==row["gram_sha"]
        else:
            assert all(row[k] is None for k in RESIDUAL)


def check_request(row,metadata,*,audit=False,split="A"):
    """audit=True means inspect=True evidence. All four quality arms carry that evidence."""
    _row(row,inspect=audit,split=split)
    _metadata(row["arm"],metadata,row["references"])
    _same(row,metadata,TRACE|SWITCH)
    assert row["bank_bytes"]==metadata["tensor_bytes"]


def match_path(timed,reference,*,repeat=False,split="A"):
    """Same-arm timed pass versus direct quality, or pass 1 versus pass 0."""
    assert type(repeat) is bool
    assert split=="A" or repeat
    _row(timed,inspect=False,split=split)
    _row(reference,inspect=not repeat,split=split)
    _same(timed,reference,COMMON|SCHEDULE|{"arm"})
    if "pass_id" in timed or "pass_id" in reference:
        assert timed.get("pass_id")==int(repeat)
        if repeat:
            assert reference.get("pass_id")==0
        else:
            assert timed["role"]=="A"


def check_group(records,r69_reference,metadata,*,audit):
    """One image, four independently read out R94 quality arms and one accepted R69 row."""
    assert type(audit) is bool
    if isinstance(records,dict):
        rows = records
    else:
        lines = list(records)
        assert len(lines)==len(ARMS)
        rows = {r["arm"]:r for r in lines}
    assert set(rows)==set(metadata)==set(ARMS)
    _row(r69_reference,inspect=True,parent=True)
    base = ARMS[0]
    for arm in ARMS:
        row,lib = rows[arm],metadata[arm]
        assert row["arm"]==arm
        # The outer audit flag controls the independent replay, never whether
        # the actual quality path has to supply its hashes and cleanup record.
        check_request(row,lib,audit=True)
        _same(lib,metadata[base],set(lib)-SWITCH)
        _same(lib,r69_reference,{"cold"})
        _same(row,r69_reference,COMMON|QUALITY)
        _same(row,rows[base],COMMON|QUALITY|RESIDUAL)
