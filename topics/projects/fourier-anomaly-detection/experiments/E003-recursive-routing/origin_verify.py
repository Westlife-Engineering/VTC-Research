"""R106 acceptance. Match known images first and recompute all train-origin scores from the recorded maps."""
from __future__ import annotations

import base64
from collections import Counter
import math

import numpy as np

from control import R, digest, get, sha
from runio import rows, product


P = "P61-160510"
M = "merger-only"
LM = ["Full",P,M,"AP192","ag","uniform"]
EARLY = ["d8","d16","d8d16","PKB_p"]
ARMS = LM+EARLY
LEVELS = {"smoke":["smoke"],"regression":["regression"],"complete":["normal_dev"]}


def validate(cfg):
    from launch import FROZEN
    level = cfg["level"]
    ref = get(FROZEN/"R01.json")["config"]
    assert cfg["stage"]=="origin" and cfg["round"]=="R106"
    assert cfg["arms"]==ARMS and cfg["samples"]==LEVELS[level] and cfg["audit"]==(level!="complete")
    assert all(cfg[k]==ref[k] for k in ("model","size","k","seed","dtype","backend","tf32","readout"))
    assert not any(cfg.get(k) for k in ("cache_run","write_cache","reuse_index","extension"))
    assert {"worker.py","study.py","early_fields.py","gate_replay.py","paired.py",
            "test_origin.py","reserve_normal.py","origin_verify.py","stage_origin.py",
            "configs/split/normal_dev.json"}<=set(cfg["code"])
    assert cfg["cpu_parents"]==["D95","D96","D101f","D103","D102a"]
    assert {"R00c","R01"}<=set(cfg["requires"])
    prev=cfg["preflight"]
    if level=="smoke":
        assert prev is None
    else:
        assert prev in cfg["requires"]
        r=get(FROZEN/(prev+".json"))["config"]
        assert r["stage"]=="origin" and r["level"]==("smoke" if level=="regression" else "regression")


def early(maps,fitted):
    from gate_replay import old
    x = maps.astype(np.float64)
    assert x.shape==(4,576) and 0<=x.min()<=x.max()<=2
    z = old.standardize(x[None],fitted["layers"])
    raw,_ = old.pooled_risk(z.mean(1))
    def top2(v):
        a,b = sorted(v)[-2:]
        return float((a+b)/2)
    return dict(d8=top2(x[1]),d16=top2(x[2]),d8d16=top2((z[0,1]+z[0,2])/2),
                PKB_p=float(old.standardize(raw,fitted["PKB0131"])[0]/old.MAD_TO_SD))


def prior(samples,f):
    from study import path_for
    import action_matrix as am
    records,data = am.reload()
    pos = {r["id"]:i for i,r in enumerate(records)}
    fields = np.load(path_for("D101f","out/x.npy"),allow_pickle=False,mmap_mode="r")
    assert get(path_for("D101f","out/audit.json"))["axes"]["query"]["ids"]==digest(list(pos))
    with np.load(path_for("D96","out/scores.npz"),allow_pickle=False) as source:
        assert np.array_equal(source["ids"],data["ids"])
        extra = {a:source["readings"][:,j] for j,a in enumerate(source["scorers"])}
    out={}
    for r in samples:
        sid = r["id"]
        if f["config"]["level"]=="complete":
            assert sid not in pos
            continue
        i = pos[sid]
        assert records[i]["role"]==r["role"]=="A" and records[i]["sha256"]==r["sha256"]
        out[sid] = ({a:float(data["scores"][i,am.INDEX[a]]) if a in LM else float(extra[a][i])
                     for a in ARMS},fields[i])
    return out


def normal_items(data):
    assert len(data)==1541 and Counter(r["dataset"] for r in data)=={"VisA":1313,"MVTec":228}
    assert all(r["role"]=="normal_dev" and r["split"]=="dev" and r["official"]=="train"
               and not r["label"] and not r["tiny"] and r["mask"] is None for r in data)
    for key in ("id","group_id","sha256","pixel_sha"):
        assert len(set(r[key] for r in data))==len(data)


def check(root,f):
    from verify_run import readlines
    from gate_replay import old, sha_array
    from study import info
    cfg=f["config"]
    validate(cfg)
    for t in cfg["cpu_parents"]:
        parent,meta,state,_=info(t)
        assert f["cpu"][t]==dict(run_id=parent.name,receipt=state["receipt"])
        if t=="D96":
            assert all(f["code"][p]==meta["code"][p] for p in ("early_fields.py","gate_replay.py"))
    data=rows(cfg["samples"])
    if cfg["level"]=="complete":
        normal_items(data)
    previous=prior(data,f)
    raw=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(raw)==len(get(root/"state.json")["workers"])
    products=get(R/"bank/certified.json")["products"]
    fitted={}
    seen=set()
    matched=actual=count=0
    for i,file in enumerate(raw):
        subset=sorted(data[i::len(raw)],key=product)
        archive=file.parent/"distances.jsonl"
        done=get(file.parent/"done.json")
        assert done["rows"]==len(subset)*len(ARMS) and done["images"]==len(subset)
        assert done["id_hash"]==digest([s["id"] for s in subset]) and done["arms"]==ARMS
        assert done["audit"]==cfg["audit"] and set(done["files"])=={str(file),str(archive)}
        dist=readlines(archive)
        out=readlines(file)
        calls=0
        for s in subset:
            sid,key=s["id"],product(s)
            assert sid not in seen
            seen.add(sid)
            proof=next(dist)
            assert all(proof[k]==s[k] for k in ("id","role","sha256"))
            assert proof["normal"]==products[key]
            if key not in fitted:
                path=R/"bank"/key/"normal.npy"
                assert sha(path)==products[key]
                fitted[key]=old.fit(np.load(path,allow_pickle=False).astype(np.float64))
            x=np.frombuffer(base64.b64decode(proof["maps"],validate=True),dtype="<f4").reshape(4,576)
            values=early(x,fitted[key])
            present={}
            for a in ARMS:
                r=next(out)
                assert r["arm"]==a and all(r[k]==s[k] for k in ("id","role","sha256"))
                assert math.isfinite(r["score"])
                if a in LM:
                    assert r["score"]==r["yes"]-r["no"] and r["n"]==576 and r["text_rows"]==37
                    assert r["k"]==(576 if a=="Full" else 192)
                    assert r["selected"]==sorted(set(r["order"]))
                    assert len(r["selected"])==(0 if a=="Full" else 192)
                    if a in (P,M):
                        assert r["maps_sha"]==sha_array(x if a==P else x[:1])
                    if r["readout_arm"]==a:
                        calls+=1
                    else:
                        ref=present[r["readout_arm"]]
                        assert all(r[k]==ref[k] for k in ("yes","no","selected","position_hash"))
                    present[a]=r
                else:
                    assert values[a]==r["score"],a
                if cfg["audit"]:
                    assert r["score"]==previous[sid][0][a],a
                    matched+=1
                count+=1
            for r in present.values():
                assert all(r[k]==present["Full"][k] for k in
                           ("position_hash_full","visual_hash","ids_hash","mask_hash","grid","text_rows"))
            if cfg["audit"]:
                assert np.array_equal(x,previous.pop(sid)[1])
        assert next(dist,None) is None and next(out,None) is None
        assert done["primary_forwards"]==calls
        actual+=calls
    assert not previous and len(seen)==len(data)
    return dict(images=len(data),predictions=count,primary_forwards=actual,prior_matches=matched,
                fields_checked=4*len(data),products=len(fitted),scope=cfg["level"])
