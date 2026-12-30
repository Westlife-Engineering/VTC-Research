"""Summarize observed per-layer reference mass changes and nominal diagnostic cost."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from .config import digest,QWEN_DIR
from .inc_score import load
from .inc_parent import emit
from .runlog import write_json


def audit(source,out):
    meta=load(source)
    cfg=QWEN_DIR/"config.json"
    d=load(cfg)
    assert (d["hidden_size"],d["num_attention_heads"],d["num_hidden_layers"])==(3584,28,28)
    groups=defaultdict(list)
    constants={}
    hashes={}
    checked=set()
    for name,s in meta["shards"].items():
        path=Path(name)
        shard=path.parents[1]
        if not (shard/"provenance/native.json").exists() or "weight" not in load(shard/"provenance/native.json"):
            continue
        assert digest(path)==s["sha256"]
        hashes[name]=s["sha256"]
        witness=load(shard/"acceptance/replay.json")
        assert witness["passed"]
        assert all(z[-2:]==[0.,0.] for z in witness["witness"]["layers"])
        for line in path.open():
            row=json.loads(line)
            key=tuple(row["key"])
            assert key not in checked
            checked.add(key)
            arm=row["arm"]
            pred=row["input"]
            obs=row["selection"]["multiplicity"]
            n,l=pred["length"],obs["start"]
            extras=dict(L=n,first_edited=l,rows_ref=pred["rows_ref"],rows_query=pred["rows_query"],
                        text_tokens=pred["text_tokens"],post_ref=n-l,coefficient=obs["coefficient"],
                        correction_macs=2*3584*28*n*(n-l))
            assert extras==constants.setdefault(arm,extras) and obs["last"]==n-1
            assert obs["columns"]==["before","after","pred_before","pred_after","residual","max_change","changed_fraction"]
            groups[arm].append(obs["layers"])
    layer_rows=[]
    main=[]
    for arm,values in sorted(groups.items()):
        x=np.asarray(values)
        assert x.shape==(2*meta["n"],28,7)
        assert np.isfinite(x).all() and x[:,:,4].max()<2.e-5 and x[:,:,5].min()>0
        assert np.all((x[:,:,1]-x[:,:,0])*(constants[arm]["coefficient"]-1)>0)
        def stats(y):
            return dict(mass_before=y[...,0].mean(),mass_after=y[...,1].mean(),
                        pred_before=y[...,2].mean(),pred_after=y[...,3].mean(),residual_max=y[...,4].max(),
                        abs_change_max=y[...,5].max(),fraction_changed=y[...,6].mean())
        main.append(dict(arm=arm,n=len(x),**constants[arm],**stats(x)))
        for i in range(28):
            layer_rows.append(dict(arm=arm,layer=i+1,**stats(x[:,i])))
    assert len(groups)==7 and len(checked)==14*meta["n"]
    emit(out/"main.csv",main)
    emit(out/"by_layer.csv",layer_rows)
    write_json(out/"audit.json",dict(checked=len(checked),raw=hashes,config=digest(cfg),inputs=digest(source),
        implementation=digest(__file__),outputs={k.name:digest(k) for k in out.glob("*.csv")},
        note="Before/after are conditional on each layer's edited history. Extra MACs count only two FP32 batched matrix products, excluding precision witnesses."))
    print(len(checked),"rows",len(groups),"arms")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    audit(**vars(p.parse_args()))
