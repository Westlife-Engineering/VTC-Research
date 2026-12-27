"""Validate prefix equivalence on audited examples, then inspect SDPA dispatch separately."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import torch
from common import PRODUCTS, OUT, expired, product_rows, save
from engine import Engine, tensor_hash
from roles.data import load_rgb
from vision import prefix
from vision.grid import normal_scores, neighbors


def inspect_kernels(e, im, side, k):
    from torch.profiler import profile, ProfilerActivity
    from layout.pilot import uniform
    ix,_ = uniform(k,e.device) if side == 672 else (torch.arange((side//28)**2,device=e.device),None)
    # Each case is a separate profiler scope. No timings from this process.
    p = e.prepare(im, side)
    calls={}
    for name,fn in [("vision",lambda: e.prepare(im,side)),
                    ("lm",lambda:e.read(p,p["visual"][ix],ix)),
                    ("prefix24",lambda:prefix.advance(e,prefix.start(e,im,side),24))]:
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            z=fn()
            torch.cuda.synchronize()
        lookup = {item.key: item.count for item in prof.key_averages()
                  if "scaled_dot_product" in item.key or "efficient_attention" in item.key}
        assert lookup.get("aten::scaled_dot_product_attention",0)=={"vision":32,"lm":36,"prefix24":24}[name],lookup
        calls[name] = lookup
        del z
    return calls


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--extra", action="store_true")
    args = ap.parse_args()
    e=Engine()
    info={}
    for product in PRODUCTS[:1] if args.profile else PRODUCTS:
        sample=product_rows(product)["ref"][0]
        im=load_rgb(sample)
        for side in ((504,560,588,616,1008) if args.extra else ((392,672) if args.profile else (336,392,504,560,616,672,1008))):
            expired()
            if args.profile:
                for k in ([72,192,576] if side==672 else [(side//28)**2]):
                    info[f"{side}-{k}"]=inspect_kernels(e,im,side,k)
                continue
            taps=(4,8,12,16,20,24,28,32)
            p=e.prepare(im,side,taps)
            px,g=prefix.pixels(e,im,side)
            assert torch.equal(px,p["pixels"]) and torch.equal(g,p["grid"])
            st=prefix.start(e,im,side)
            matches={}
            for i in taps:
                prefix.advance(e,st,i)
                z=st.raster()
                assert torch.equal(z,p["blocks"][i]),(product,side,i)
                assert torch.isfinite(z).all()
                matches[i]=tensor_hash(z)
            assert torch.equal(prefix.merger(e,st),p["visual"])
            z=p["blocks"][24]
            ref=z.roll(5,0)
            far=neighbors(side,e.device)
            d=normal_scores(z,ref[None],far)[0,1].amax(-1)
            fast=prefix.visual_map(z,[prefix.normalized(ref)],far)
            assert torch.equal(fast,d)
            info[f"{product}-{side}"]=dict(id=sample["id"], pixel=tensor_hash(px), taps=matches,
                                           merger=tensor_hash(p["visual"]), map=tensor_hash(d))
            print(product,side,"exact")
            del p,st
    save("summary.json",dict(profile=args.profile, audit=info, mib=torch.cuda.max_memory_allocated()/2**20))
    print("checks",len(info))


if __name__=="__main__":
    main()
