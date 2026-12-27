"""A-only R144. Verify recorded treatment, actual 192 positions, prompt, endpoints and repeat."""
from collections import Counter
from hashlib import sha256

import numpy as np

from control import R,E,digest,get,sha
from runio import rows, product
import packed_swap as p


def validate(cfg):
    from stage_packed_swap import CODE
    from study import path_for
    from verify_run import state_for
    assert cfg["stage"]==p.STAGE and cfg["round"]=="R144" and cfg["decision"]==p.DOC
    level,prev,job=cfg["level"],cfg["repeat_parent"],cfg["packed_job"]
    assert cfg["arms"]==p.ARMS and cfg["seeds"]==list(p.SEEDS)
    assert cfg["samples"]==p.LEVELS[level] and cfg["audit"]==(level!="complete")
    assert cfg["k"]==192 and cfg["size"]==672 and cfg["max_workers"]<=(6 if level=="smoke" else 8)
    assert not any(cfg.get(k) for k in ("extension","extensions","write_cache","reuse_index"))
    assert set(CODE)<=set(cfg["code"]) and (level=="smoke")==(prev is None)
    assert cfg["requires"]==["R01","R94","R03",job]+([prev] if prev else [])
    assert cfg["cache_run"]==(cfg["reference_run"] if level=="complete" else None)
    index,=cfg["cpu_parents"]
    src=path_for(index,"out/index.json")
    report=get(path_for(index,"out/summary.json"))
    assert R/cfg["assignment"]==src and cfg["assignment"] in cfg["assets"]
    assert report["trigger"] and set(report["receipts"])=={"R94","R03",job}
    state=get(src.parent.parent/"study.json")
    assert state["config"]==p.config(index,job) and state["receipts"]==report["receipts"]
    for key in ("packed_swap.py",p.DOC,"runio.py","packed_drift.py","stage_packed_swap.py"):
        assert state["code"][key]==sha(E/key)
    for name in cfg["requires"]:
        root,f,s=state_for(name)
        assert s["status"]=="verified" and sha(root/"review.json")==s["receipt"]
        old=f["config"]
        assert all(cfg[k]==old[k] for k in ("size","model","dtype","backend","tf32","k","readout"))
        assert f["code"]["frontend.py"]==sha(E/"frontend.py")
        if name in report["receipts"]:
            assert report["receipts"][name]==s["receipt"]
        if name=="R01":
            assert f["run_id"]==cfg["reference_run"] and old["write_cache"]
        if name==job:
            assert old["stage"]=="packed_query" and old["level"]=="complete"
            assert all(f["code"][k]==sha(E/k) for k in ("packed_window.py","mask_reuse.py"))
        if name==prev:
            assert old["level"]=={"complete":"regression","regression":"smoke"}[level]
            assert all(old[k]==cfg[k] for k in ("stage","arms","assignment","packed_job","seeds","reference_run"))


def treatments(sid,old,new):
    """Independent permutation ranks and set arithmetic, including disjoint endpoints."""
    a,b=set(old),set(new)
    m=192-len(a&b)
    assert old==sorted(a) and new==sorted(b) and len(a)==len(b)==192 and a|b<=set(range(576))
    out=dict(OO=old,OP=new,PO=old,PP=new)
    def first(seed,mode,choices):
        raw=f"R144/{seed}/{mode}/{sid}".encode()
        key=int(sha256(raw).hexdigest(),16)
        positions=np.argsort(np.random.Generator(np.random.PCG64(key)).permutation(576))
        return set(sorted(choices,key=lambda i:positions[i])[:m])
    for j,seed in enumerate((42,314159),1):
        add=first(seed,"add",set(range(576))-a-b)
        rem=first(seed,"delete",a)
        assert len(add)==len(rem)==m
        out[f"OC{j}"]=sorted(add.union(a.intersection(b)))
        out[f"OU{j}"]=sorted(add.union(a.difference(rem)))
    return m,out


def previous(cfg,f):
    from study import info
    from verify_run import readlines
    out={}
    if cfg["repeat_parent"]:
        _,old,_,files=info(cfg["repeat_parent"])
        assert old["decision_hash"]==f["decision_hash"]
        for key in ("packed_swap.py","packed_swap_worker.py","phase_worker.py","packed_swap_verify.py",
                    "packed_window.py","frontend.py","mask_reuse.py"):
            assert old["code"][key]==f["code"][key]
        for path in files:
            stream=readlines(path)
            for row in stream:
                sid=row["id"]
                assert sid not in out
                batch=[row]+[next(stream) for _ in p.ARMS[1:]]
                assert all(z["id"]==sid for z in batch)
                out[sid]=digest(batch)
    assert len(out)=={"smoke":0,"regression":6,"complete":72}[cfg["level"]]
    return out


def group(s,source,rec,bank,model,batch):
    from phase_verify import cache_inputs,annotation,_score,FIELDS
    q,pos,visual=cache_inputs(s,rec,bank,model)
    text=sorted(set(range(613))-set(visual.tolist()))
    sid=s["id"]
    assert source["sha256"]==s["sha256"]
    assert [r["arm"] for r in batch]==p.ARMS and len(text)==37
    answers={}
    for j,(key,base) in enumerate(p.BASE.items()):
        ref=source["arms"][base]
        m,sets=treatments(sid,ref["O"]["selected"],ref["P"]["selected"])
        assert m==len(set(sets["OO"])-set(sets["PP"]))
        for c,r in zip(p.COND,batch[8*j:8*j+8],strict=True):
            assert set(r)==FIELDS|{"m","condition","base"}
            assert all(r[k]==s[k] for k in ("id","role","sha256"))
            assert r["cache_sha"]==rec["file"] and r["arm"]==r["readout_arm"]==r["action"]==p.arm(key,c)
            assert (r["k"],r["steps"],r["branch"],r["x"],r["layers"],r["projected"])==(192,0,"single",None,28,229)
            assert r["base"]==base and r["condition"]==c and r["m"]==m
            ids=sets[c]
            assert r["selected"]==r["order"]==ids and len(set(ids))==len(ids)==192
            assert all(type(i) is int for k in ("selected","order") for i in r[k])
            assert all(r[k]==v for k,v in annotation(s,ids).items())
            _score(r)
            for k,v in rec["signature"].items():
                assert r[k]==(ref[c[0]][k] if k=="visual_hash" else v)
            assert ref["O"]["visual_hash"]==rec["signature"]["visual_hash"]
            ix=sorted(text+visual[ids].tolist())
            assert r["position_hash"]==sha256(pos[:,:,ix].tobytes(order="C")).hexdigest()
            if c[0]=="O":
                assert r["active_sha"]==sha256(q[ids]).hexdigest()
            if c in ("OO","PP"):
                assert all(r[k]==ref[c[0]][k] for k in ("score","yes","no","position_hash","selected"))
            if c=="PP":
                assert r["active_sha"]==ref["P"]["active_sha"]
            assert len(r["active_sha"])==64 and int(r["active_sha"],16)>=0
            value=(r["active_sha"],r["yes"],r["no"],r["score"])
            assert answers.setdefault((r["visual_hash"],tuple(ids)),value)==value


def check(root,f):
    from packed_window import check_receipt
    from verify_run import readlines
    from worker import get_cache
    cfg=f["config"]
    validate(cfg)
    path=R/cfg["assignment"]
    assert sha(path)==f["assets"][str(path)]
    index=get(path)
    assert len(index["rows"])==2381 and p.trigger(index["rows"])==(True,index["summary"])
    data=rows(cfg["samples"])
    n=len(data)
    assert n=={"smoke":6,"regression":72,"complete":2381}[cfg["level"]]
    assert Counter(s["role"] for s in data)=={"A":n}
    if n==2381:
        assert {s["id"] for s in data}==set(index["rows"])
    cache=get_cache(cfg["reference_run"])
    prior=previous(cfg,f)
    repeated=len(prior)*16
    files=sorted(root.glob("attempt-001/shard-*/predictions.jsonl"))
    assert len(files)==len(get(root/"state.json")["workers"])>0
    banks={}
    for i,file in enumerate(files):
        assert file.parent.name==f"shard-{i:02d}"
        part=sorted(data[i::len(files)],key=product)
        proof=file.with_name("packing.jsonl")
        stamp=get(file.with_name("done.json"))
        assert set(stamp["files"])=={str(file),str(proof)}
        assert stamp["id_hash"]==digest([s["id"] for s in part]) and stamp["arms"]==p.ARMS
        assert stamp["images"]==len(part) and stamp["rows"]==stamp["primary_forwards"]==16*len(part)
        assert stamp["extra_forwards"]==16*len(part)*int(cfg["audit"])
        stream=readlines(file)
        for s,z in zip(part,readlines(proof),strict=True):
            sid,name=s["id"],product(s)
            if name not in banks:
                banks[name]=get(R/"bank"/name/"verified.json")["files"]["bank.safetensors"]["sha"]
            check_receipt(z["packing"])
            batch=[next(stream) for _ in p.ARMS]
            assert z["id"]==sid and z["outputs"]==digest(batch)
            group(s,index["rows"][sid],cache[sid],banks[name],cfg["model"],batch)
            if sid in prior:
                assert prior.pop(sid)==z["outputs"]
        assert next(stream,None) is None
    assert not prior
    return dict(images=n,predictions=n*16,repeated=repeated,primary_forwards=n*16,
                extra_forwards=n*16*int(cfg["audit"]),endpoints=n*4,packed_vision=n,active_checked=n*16,
                trigger=index["summary"])
