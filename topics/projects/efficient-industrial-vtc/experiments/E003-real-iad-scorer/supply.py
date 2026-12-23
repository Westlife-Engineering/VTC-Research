"""Precompute a disjoint suffix of frozen rows. Only the main reader can seal the index."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import torch

from s0.capture import capture_view
from s0.e001 import host_components
from s0.geometry import MODEL_REVISION
from s0.materialized import CHUNK,check_roles,identity,load_split,name,read_part,split_ids,write_part
from s0.records import canonical,read_json,real_sources


@torch.inference_mode()
def run(a):
    start = time.monotonic()
    data = a.cache.parent/"data"
    folder = a.cache/"train"
    scratch = a.cache.parent/"supply"/f"{a.left}-{a.right}"
    scratch.mkdir(parents=True,exist_ok=False)
    ids = split_ids(data/"splits.json",a.split_sha256)
    sources = real_sources(data/"sources.json",a.source_sha256,data)
    check_roles(sources.manifest,ids)
    assert len(ids["train"])==4096 and 128<=a.left<a.right<=4096
    assert a.left%CHUNK==a.right%CHUNK==0
    Host,host_sha = host_components()
    meta = identity(sources,ids,"train",host_sha,a.split_sha256)
    assert meta==read_json(folder/"identity.json")
    smoke = load_split(a.cache,"smoke",a.smoke_sha256)
    for key in ("source_sha256","host_sha256","split_sha256","code"):
        assert meta[key]==smoke[key]
    host = Host()
    host.model.requires_grad_(False)
    visual = host.vi
    assert not any(mod._forward_hooks or mod._forward_pre_hooks for b in visual.blocks for mod in b.modules())

    def capture(key):
        image,mask = sources.originals(key,"train")
        return capture_view(sources.manifest,key,"train",image,mask,visual=visual,
                            image_processor=host.processor.image_processor,model_revision=MODEL_REVISION,
                            device=host.device,release_png=True)

    # Include four foreground anchors and four background anchors on each new device.
    checked = []
    for positive in (True,False):
        chosen = [j for j,v in enumerate(smoke["visibility"]) if (v=="visible")==positive][:4]
        assert len(chosen)==4
        for j in chosen:
            item = capture(smoke["ids"][j])
            assert torch.equal(item.rows,smoke["rows"][j]) and torch.equal(item.coverage,smoke["coverage"][j])
            checked.append(j)
    from ivt.timing import Watch
    watch = Watch()
    then = time.monotonic()
    print("cross-check",watch.uid,checked,then-start,flush=True)
    published = []
    # Train reader advances up from the front. Never approach within four chunks.
    for k in range(a.right-CHUNK,a.left-1,-CHUNK):
        def available():
            return (not (folder/"index.json").exists() and not (folder/name(k)).exists()
                    and not (folder/name(k-4*CHUNK)).exists())
        if not available():
            break
        batch = [capture(key) for key in meta["ids"][k:k+CHUNK]]
        x = torch.stack([item.rows for item in batch])
        y = torch.stack([item.coverage for item in batch])
        entry = write_part(scratch,k,meta,x,y)
        xx,yy = read_part(scratch,k,meta,entry)
        assert torch.equal(xx,x) and torch.equal(yy,y)
        if not available():
            break
        for filename in (name(k),name(k)+".json"):
            os.link(scratch/filename,folder/filename)
        published.append(k)
        print("supplied",k,entry["sha256"],round(time.monotonic()-then,2),watch.read()["temp"],flush=True)
    assert not any(mod._forward_hooks or mod._forward_pre_hooks for b in visual.blocks for mod in b.modules())
    print(canonical(dict(published=published,setup_seconds=then-start,extraction_seconds=time.monotonic()-then,
        device=watch.uid,host_sha256=host_sha,anchors=checked,peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.max_memory_reserved())).decode(),end="",flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache",required=True,type=Path)
    for key in ("source","split","smoke"):
        p.add_argument("--"+key+"-sha256",required=True)
    p.add_argument("--left",type=int,required=True)
    p.add_argument("--right",type=int,required=True)
    run(p.parse_args())
