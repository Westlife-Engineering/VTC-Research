"""Extract frozen merger rows only. B1, same pixels and grid as E001, no decoded answer."""
from __future__ import annotations

import argparse
import gc
from pathlib import Path
import shutil
import time

import torch

from .capture import capture_view,load_original_rgb
from .e001 import BINARY,host_components
from .geometry import MODEL_REVISION
from .materialized import (CHUNK, SIZES, check_roles, identity, load_split, name, read_part,
                           split_ids, write_part)
from .records import atomic_bytes,canonical,real_sources,read_json,sha_file


@torch.inference_mode()
def extract(args):
    then = time.monotonic()
    data = args.cache.parent/"data"
    ids = split_ids(data/"splits.json",args.split_sha256)
    sources = real_sources(data/"sources.json",args.source_sha256,data)
    check_roles(sources.manifest,ids)
    folder = args.cache/args.role
    folder.mkdir(parents=True,exist_ok=args.resume)
    if (folder/"index.json").exists():
        raise ValueError("completed cache must be verified or reused, never replaced")
    n = len(ids[args.role])
    if shutil.disk_usage(folder).free < (48<<30)+n*4300000:
        raise RuntimeError("insufficient free space for a new feature archive on the shared host")
    Host,host_sha = host_components()
    meta = identity(sources,ids,args.role,host_sha,args.split_sha256)
    stamp = folder/"identity.json"
    if stamp.exists():
        if not args.resume or read_json(stamp)!=meta:
            raise ValueError("partial extraction is from a different split or implementation")
    else:
        atomic_bytes(stamp,canonical(meta))
    smoke,smoke_lookup = None,{}
    if args.role=="train":
        smoke = load_split(args.cache,"smoke",args.smoke_sha256)
        for key in ("host_sha256","source_sha256","split_sha256"):
            if meta[key]!=smoke[key]:
                raise ValueError("smoke and formal inputs differ")
        smoke_lookup = {i:j for j,i in enumerate(smoke["ids"])}
    host = Host()
    host.model.requires_grad_(False)
    visual = host.vi
    assert not any(mod._forward_hooks or mod._forward_pre_hooks for block in visual.blocks for mod in block.modules())
    from ivt.timing import Watch
    watch = Watch()
    first = watch.read()
    capture_start = time.monotonic()
    role = "train" if args.role=="smoke" else args.role
    parts,matched,restored = [],0,0
    print("capture",args.role,len(meta["ids"]),host_sha,"setup_seconds",capture_start-then,flush=True)
    for start in range(0,n,CHUNK):
        next_ids = meta["ids"][start:start+CHUNK]
        part = folder/(name(start)+".json")
        if part.exists():
            if not args.resume:
                raise ValueError("unexpected completed feature file")
            entry = read_json(part)
            x,y = read_part(folder,start,meta,entry)
            restored+=len(x)
        else:
            block = []
            for i in next_ids:
                image,mask = sources.originals(i,role)
                item = capture_view(sources.manifest,i,role,image,mask,visual=visual,
                                    image_processor=host.processor.image_processor,
                                    model_revision=MODEL_REVISION,device=host.device,release_png=True)
                if start==0 and len(block)<8:
                    # Check the actual E001 full query entry. No LM prefill or generation.
                    rgb = load_original_rgb(image,sources.manifest.require(i,role))
                    direct = host.prepare(rgb,BINARY,check=True)
                    assert torch.equal(item.rows,direct.query.cpu())
                    del direct
                block.append(item)
            x = torch.stack([t.rows for t in block])
            y = torch.stack([t.coverage for t in block])
            entry = write_part(folder,start,meta,x,y)
        for j,i in enumerate(next_ids):
            if i in smoke_lookup:
                q = smoke_lookup[i]
                assert torch.equal(x[j],smoke["rows"][q]) and torch.equal(y[j],smoke["coverage"][q])
                matched+=1
        parts.append(entry)
        status = watch.read()
        print("chunk",start+len(next_ids),round(time.monotonic()-capture_start,2),entry["sha256"],
              status["temp"],status["power"],status["sm"],status["reasons"],flush=True)
        del x,y
        if not (start+CHUNK)%256:
            gc.collect()
    assert matched==len(smoke_lookup)
    assert not any(mod._forward_hooks or mod._forward_pre_hooks for block in visual.blocks for mod in block.modules())
    final=watch.read()
    result=dict(role=args.role,setup_seconds=capture_start-then,extraction_seconds=time.monotonic()-capture_start,
                device=watch.uid,begin=first,end=final,restored=restored,smoke_matches=matched,
                repeated_e001_ids=meta["ids"][:8],peak_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(),feature_bytes=sum(t["bytes"] for t in parts),
                model=MODEL_REVISION,host_sha256=host_sha,source_sha256=sources.sha256)
    target = folder/"index.json"
    atomic_bytes(target,canonical(dict(metadata=meta,parts=parts)))
    result["sha256"] = sha_file(target)
    print(canonical(result).decode().strip(),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--source-sha256",required=True)
    p.add_argument("--split-sha256",required=True)
    p.add_argument("--role",choices=tuple(SIZES),required=True)
    p.add_argument("--smoke-sha256")
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    if (args.role=="train")!=bool(args.smoke_sha256):
        p.error("supply the independently verified smoke digest for train only")
    extract(args)
