"""R106. Same six language paths and four frozen early scores on train-origin pure normals."""
from __future__ import annotations

import base64

import numpy as np
import torch

from control import append,digest
import early_fields as ef
from frontend import Host, Product, Fields, prepare, audit_preparation, prewarm, TAP
from origin_verify import ARMS, LM, EARLY, validate
from route_arms import needs
from runio import Shard, product, rgb, rows
from worker import infer_one, balanced


@torch.inference_mode()
def main():
    ex = Shard()
    cfg = ex.cfg
    validate(cfg)
    prewarm()
    items = balanced(rows(cfg["samples"]),ex.i,ex.n)
    required = {h for arm in LM for h in needs(arm)[1]}
    assert {n for arm in LM for n in needs(arm)[0]}==set(TAP)
    host = Host()
    bank = None
    file = ex.w/"predictions.jsonl"
    archive = ex.w/"distances.jsonl"
    actual = 0
    for i,s in enumerate(items):
        key = product(s)
        if bank is None or bank.name!=key:
            bank = Product(key, required)
            fitted = ef.fit(bank.normal)
        if cfg["level"]=="complete":
            assert s["role"]=="normal_dev" and s["official"]=="train" and s["split"]=="dev"
            assert s["id"] not in bank.ids and not s["label"]
        with rgb(s) as image:
            p = prepare(host,image,TAP,check=cfg["audit"])
            if cfg["audit"]:
                audit_preparation(host,p,image)
        f = Fields(p,bank).materialize()
        scores = infer_one(host,p,f,bank,LM,cfg,None)
        maps = f.maps
        assert maps.shape==(4,576) and maps.dtype==np.float32
        vals = ef.score(maps[None],fitted)
        head = dict(id=s["id"],role=s["role"],sha256=s["sha256"])
        append(archive,dict(**head,normal=bank.normal_sha,
                            maps=base64.b64encode(maps.astype("<f4",copy=False).tobytes()).decode("ascii")))
        for result in scores:
            append(file,dict(**head,**result))
            actual+=int(result["readout_arm"]==result["arm"])
        for name in EARLY:
            append(file,dict(**head,arm=name,score=float(vals[name][0])))
        if i==0 or (i+1)%10==0 or i+1==len(items):
            ex.progress(id=s["id"],rows=i+1,total=len(items),primary_forwards=actual,
                        peak=torch.cuda.max_memory_allocated())
        del p,f,maps
    ex.finish([file,archive],images=len(items),rows=len(items)*len(ARMS),arms=ARMS,
              id_hash=digest([s["id"] for s in items]),audit=cfg["audit"],primary_forwards=actual)


if __name__=="__main__":
    main()
