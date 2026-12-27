"""TA06/07. Keep the existing controls and additionally verify the actual R03 16-image control."""
from functools import lru_cache
import math

from control import digest,get
import timing_path_budget as gate
from timing_path_budget import check_same,expected_k
from timing_paths import MERGER
import overlap_verify as ov

SMALL="ag_random_16"
COMPETITOR="r35_j_local"


@lru_cache(maxsize=1)
def orders():
    from study import path_for
    from runio import grouped,rows
    order=get(path_for("D01","out/orders.json"))
    support=grouped(rows(["support"]))
    result={}
    for name,images in support.items():
        keys=[r["id"] for r in images]
        z=order[name]
        assert digest(keys)==z["ordered_id_hash"] and z["n"]==len(keys)
        ids=sorted(z["methods"]["random"]["order"][:16])
        result[name]=(ids,digest([keys[j] for j in ids]))
    assert set(result)==set(order) and len(order)==27
    return result


def check_library(arm,product,metadata):
    if arm!=SMALL:
        return gate.check_library(arm,product,metadata)
    count=12 if product=="MVTec/toothbrush" else 32
    ids,sig=orders()[product]
    n=min(count,16)
    assert len(ids)==n and len(set(ids))==n and 0<=min(ids)<=max(ids)<count
    ov._expect(metadata,product=product,base="ag",indices=ids,distribution_indices=ids,
               selected_ids_sha=sig,distribution_ids_sha=sig,pinned=True,original_n=count,
               resident_bytes=n*(MERGER+4),tensor_bytes=n*MERGER,statistic_bytes=n*4)
    for k in ("merger_sha","loo_sha"):
        ov._hash(metadata[k])


def check_request(row,metadata,*,product,split="A"):
    if row["arm"]!=SMALL:
        return gate.check_request(row,metadata,product=product,split=split)
    check_library(SMALL,product,metadata)
    n=min(metadata["original_n"],16)
    reduced=n<metadata["original_n"]
    ov._expect(row,action="ag",branch="single",k=192,steps=192,x=None,reduced=True,search_reused=False,
               search_n=n,risk_n=n,risk_reduced=reduced,search_reduced=reduced,bank_signature=digest(metadata),
               resident_bytes=metadata["resident_bytes"],bank_bytes=metadata["tensor_bytes"])
    assert not any(k in row for k in ("order","readout_arm","route_reused","maps_sha","second"))
    assert math.isfinite(row["r"]) and 0<=row["r"]==row["original_r"]<=1


def match_path(timed,reference,*,repeat=False,split="A"):
    if timed["arm"]!=SMALL:
        return gate.match_path(timed,reference,repeat=repeat,split=split)
    ov._same(timed,reference,set("arm id sha256 role visual_hash position_hash_full ids_hash mask_hash text_rows "
                                 "grid n k selected position_hash score yes no steps x action branch r original_r "
                                 "reduced search_n risk_n search_reduced risk_reduced resident_bytes bank_signature".split()))
    if repeat:
        ov._same(timed,reference,{"bank_bytes","search_reused"})
    else:
        assert type(reference["route_reused"]) is type(reference["search_reused"]) is bool
        assert not reference["route_reused"] or reference["search_reused"]
        assert reference["bank_bytes"]==(0 if reference["search_reused"] else timed["bank_bytes"])
        assert sorted(reference["order"])==timed["selected"]
