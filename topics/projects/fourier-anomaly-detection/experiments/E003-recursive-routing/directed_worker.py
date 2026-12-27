"""R105 quality worker. All arms use real LM layers. Cross-arm prefix sharing is for quality only."""
from __future__ import annotations

import base64
from types import SimpleNamespace

import torch
import numpy as np

from control import R, append, digest, get
import directed_evidence as de
import directed_model as dm
from directed_verify import ARMS, MODES, validate
from frontend import (Host, prepare, audit_preparation, prewarm, prompt_signature, read_cache)
from runio import Shard, product, rgb, rows, sha_tensor
from worker import balanced, get_cache


def encode(x):
    assert x.dtype==torch.float32 and x.shape==(576,)
    a = x.cpu().numpy()
    assert np.isfinite(a).all() and a.max()>a.min()
    return base64.b64encode(a.astype("<f4",copy=False).tobytes()).decode("ascii")


def infer(host,p,refs,audit):
    sign = prompt_signature(p)
    assert sign["n"]==576 and sign["text_rows"]==37 and sign["grid"]==[24,24]
    assert p.ref_n==0 and p.qpos.shape==(576,) and (p.qpos.diff()==1).all() and (p.mask==1).all()
    early = dm.prefix(host,p,refs,audit)
    full = dm.check_full(host,p,early) if audit else None
    proof = dict(probe={k:encode(v) for k,v in early.evidence.items()},
                 stats=early.stats,pre_hash=sha_tensor(early.state),full=full)
    preds = []
    for arm,mode in zip(ARMS,MODES,strict=True):
        s,y,n,pos,ids,x = dm.one(host,p,early,mode,audit)
        original = mode.startswith(("rewind_","pre"))
        if x is None:
            assert original
            x,expected,_ = dm.inputs(p,p.hidden,ids)
            assert torch.equal(expected,pos)
        assert pos.shape==(3,1,37+len(ids)) and x.shape==(1,37+len(ids),3584)
        assert np.isfinite((s,y,n)).all()
        if audit:
            # No state or hook may leak from the paired execution into the single-arm implementation.
            a,b,c,where = dm.online(host,p,refs,mode)
            assert (s,y,n)==(a,b,c) and torch.equal(pos,where)
        preds.append(dict(arm=arm,branch=mode,how="input" if original else "layer4",score=s,yes=y,no=n,
                          k=len(ids),position_hash=sha_tensor(pos),active_sha=sha_tensor(x),
                          readout_arm=arm,retained=ids.tolist(),selected=[],hit=None,defect=None,coverage=None,
                          probe_hash=proof["pre_hash"] if not mode.startswith("pre") else None,**sign))
    assert prompt_signature(p)==sign
    return preds,proof


def annotation(sample,ids):
    if not sample["label"]:
        return dict(contact=None,defect=None,area=None)
    cells,area = sample["target"]
    kept=set(ids)
    return dict(contact=len(kept.intersection(cells)),defect=len(cells),
                area=sum(w for j,w in zip(cells,area,strict=True) if j in kept)/sum(area))


@torch.inference_mode()
def main():
    ex = Shard()
    cfg,audit = ex.cfg,ex.cfg["audit"]
    validate(cfg)
    prewarm()
    host = Host()
    refs = de.prepare(host)
    refs_hash = sha_tensor(refs)
    data = balanced(rows(cfg["samples"]),ex.i,ex.n)
    cached = get_cache(cfg["reference_run"])
    log,archive = (ex.w/path for path in ("predictions.jsonl","evidence.jsonl"))
    meta = {}
    for i,s in enumerate(data):
        sid = s["id"]
        ident = product(s)
        rec = cached[sid]
        if ident not in meta:
            # The certified cache includes source metadata even for methods that never query a bank.
            key = get(R/"bank"/ident/"verified.json")["files"]["bank.safetensors"]["sha"]
            meta[ident] = SimpleNamespace(source_sha=key)
        assert rec["image"]==s["sha256"]
        saved,_ = read_cache(host,meta[ident],sid,rec["file"])
        assert prompt_signature(saved)==rec["signature"]
        if audit:
            with rgb(s) as image:
                p = prepare(host,image,check=True)
                audit_preparation(host,p,image)
            for k in ("hidden","inputs","query","pos","mask","qpos"):
                assert torch.equal(getattr(saved,k),getattr(p,k))
        else:
            p = saved
        pred,witness = infer(host,p,refs,audit)
        append(archive,dict(id=sid,cache_sha=rec["file"],ref_hash=refs_hash,**witness))
        for a in pred:
            append(log,dict(id=sid,role=s["role"],sha256=s["sha256"],**a,geometry=annotation(s,a["retained"])))
        if i==0 or (i+1)%10==0 or i+1==len(data):
            ex.progress(rows=i+1,total=len(data),id=sid,predictions=(i+1)*len(ARMS),
                        peak=torch.cuda.max_memory_allocated())
        del pred,witness,p,saved
    assert refs_hash==sha_tensor(refs)
    ex.finish([log,archive],images=len(data),rows=len(data)*len(ARMS),
              primary_forwards=len(data)*len(ARMS),prefix_runs=len(data),
              id_hash=digest([s["id"] for s in data]),arms=ARMS,audit=audit,refs=refs_hash)


if __name__=="__main__":
    main()
