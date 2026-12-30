"""G9. Rank a cell by its worst sub-block *after* searching the whole support.

Use X's independently checked full similarity cache. No diagnostic from the
other support, opposite query, mask or target is used in the selection.
"""
import sys
import torch

from . import inc_native as native, inc_reverse as full, inc_routes as base
from .config import digest


def route(arm,x,z,seed):
    mode,ref=arm.split(".")
    if mode not in ("global16","global24") or ref!="avg64":
        raise ValueError(arm)
    record=x["all_match"]
    vi=torch.tensor(full.select(record,mode,seed),device=x["z"].device)
    assert vi.numel()==24 and bool((vi.diff()>0).all())
    q=x["z"][vi]
    r,idx,meta=base.reference(ref,z,x["z"],vi)
    assert r.dtype==q.dtype==z.dtype==torch.bfloat16 and len(r)==64
    return r,idx,q,vi,dict(query_mode=mode,query_cells=vi.tolist(),ref_mode=ref,ref_anchors=idx.tolist(),
        reference=meta,expression=None,reference_stats=base.descriptor(r),query_stats=base.descriptor(q),
        full_search_sha=record["content_sha256"],file_sha=x["full_path_sha"],
        query_deviation=record["h"+mode[-2:]]["f_global"]["dev"][vi.cpu()].tolist())


def main():
    original,old=native.load_query,native.routes
    def load(host,sample,item,sup,ref,refid,ledger,cache):
        x,path=original(host,sample,item,sup,ref,refid,ledger,cache)
        x["all_match"]=full.load_record(sample.run,item,sup,refid,cache)
        x["full_path_sha"]=digest(full.path_for(sample.run,item["view_id"],sup))
        return x,path

    try:
        native.routes=sys.modules[__name__]
        native.load_query=load
        native.run(native.arguments())
    finally:
        native.routes=old
        native.load_query=original


if __name__=="__main__":
    main()
