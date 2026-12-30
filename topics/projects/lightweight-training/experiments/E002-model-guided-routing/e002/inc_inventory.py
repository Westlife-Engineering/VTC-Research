"""Audit matching parameter identities. Does not import either checkpoint's Python code."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from safetensors import safe_open
import torch

from .config import QWEN_DIR, AD_DIR, load_pilot, digest
from .inc_account import table
from .runlog import write_json


def block(name):
    for prefix,label in (("visual.patch_embed.","patch"),("visual.blocks.","vision"),
                         ("visual.merger.","merger"),("visual.compare_visual_encoder.","compare"),
                         ("model.embed_tokens.","embedding"),("model.layers.","language"),
                         ("model.norm.","final_norm"),("lm_head.","head")):
        if name.startswith(prefix):
            return label
    raise KeyError(name)


def checkpoint(folder, n):
    index = folder/"model.safetensors.index.json"
    meta = json.loads(index.read_bytes())
    mapping = meta["weight_map"]
    assert len(mapping)==n
    data = {}
    for part in sorted(set(mapping.values())):
        with safe_open(folder/part, framework="pt", device="cpu") as sf:
            assert set(sf.keys())=={k for k,fn in mapping.items() if fn==part}
            for key in sf.keys():
                x = sf.get_tensor(key)
                assert x.is_contiguous() and key not in data
                sha = hashlib.sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest()
                data[key] = dict(shape=list(x.shape),elements=x.numel(),bytes=x.numel()*x.element_size(),
                                 dtype=str(x.dtype),sha256=sha)
                del x
    assert sum(t["bytes"] for t in data.values())==meta["metadata"]["total_size"]
    return data,dict(index=str(index),sha256=digest(index),size=meta["metadata"]["total_size"])


def run(out):
    assert not out.exists()
    q,iq = checkpoint(QWEN_DIR,729)
    a,ia = checkpoint(AD_DIR,765)
    assert q.keys() < a.keys() and all(block(k)=="compare" for k in a.keys()-q.keys())
    agg = defaultdict(lambda:dict(tensors=0,identical=0,elements=0,elements_in_identical_tensors=0))
    rows = []
    for k,t in sorted(a.items()):
        b=block(k)
        if b!="compare":
            assert q[k]["shape"]==t["shape"]
        same = int(q.get(k)==t)
        h = agg[b]
        h["tensors"]+=1
        h["identical"]+=same
        h["elements"]+=t["elements"]
        h["elements_in_identical_tensors"]+=same*t["elements"]
        rows.append(dict(block=b,key=k,shape="x".join(map(str,t["shape"])),equal=same if k in q else "",
                         ad_type=t["dtype"],ad=t["sha256"],qwen_type=q.get(k,{}).get("dtype",""),
                         qwen=q.get(k,{}).get("sha256","")))
    out.mkdir()
    names = ("main.csv","parameters.csv")
    table(out/names[0],[dict(block=b,**h) for b,h in sorted(agg.items())])
    table(out/names[1],rows)
    write_json(out/"audit.json",dict(revisions=load_pilot()["revisions"],ad=ia,qwen=iq,
        code=digest(__file__),sha={k:digest(out/k) for k in names}))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",required=True,type=Path)
    run(ap.parse_args().out)
