"""Compare native and packed inference. Compute every threshold from fit only."""
import json
import numpy as np
import torch

import common


def fit(records):
    group=[r for r in records if r["role"]=="fit"]
    assert len(group)==16
    values={str(i):np.array([r["scores"][str(i)] for r in group]) for i in (16,24)}
    cfg={"cut":float(np.sort(values["16"])[11])}
    for k,v in values.items():
        q,mid,p=np.percentile(v,[25,50,75])
        assert p>q
        cfg[k]=[float(mid),float(p-q)]
    if "risk" in group[0]:
        cfg["gate_cut"]=float(np.sort([r["risk"] for r in group])[11])
    return cfg


def scale(x,cfg,layer):
    center,spread=cfg[str(layer)]
    return (x-center)/spread


def extract(records,cfg):
    out={f"b{k}":np.array([r["scores"][k] for r in records]) for k in records[0]["scores"]}
    out["full"]=np.array([r["full"]["score"] for r in records])
    switch=out["b16"]>cfg["cut"]
    out["cascade"]=np.where(switch,scale(out["b24"],cfg,24),scale(out["b16"],cfg,16))
    decisions={"cascade":switch}
    if "gate_cut" in cfg:
        for k in ["u72","u192"]:
            out[k]=np.array([r[k]["score"] for r in records])
        decisions["gate"]=np.array([r["risk"] for r in records])>cfg["gate_cut"]
        out["gate"]=np.where(decisions["gate"],out["u192"],out["u72"])
    return out,decisions


def compare(native,packed,targets):
    n=16
    assert all(r["role"]=="fit" and not r["label"] for r in targets[:n])
    assert all(r["role"]=="dev" for r in targets[n:])
    y=np.array([r["label"] for r in targets[n:]],bool)
    tiny=np.array([r["tiny"] for r in targets[n:]],bool)
    config={"native":fit(native),"packed":fit(packed)}
    variants={"native":extract(native,config["native"]),
              "packed":extract(packed,config["packed"]),
              "frozen":extract(packed,config["native"])}
    scores={}; raw={}
    for mode,(arms,triggers) in variants.items():
        current={}
        raw[mode]=dict(ids=[r["id"] for r in targets],
                       values={k:s.tolist() for k,s in arms.items()},
                       switches={k:z.tolist() for k,z in triggers.items()})
        for k,s in arms.items():
            base=variants["native"][0][k]
            b=base[n:]
            alert=b>common.cutoff(base[:n])
            control=base[:n] if mode=="frozen" else s[:n]
            m,_=common.metrics(s[n:],y,tiny,control,alert)
            def sign(x):
                return np.sign(x[y,None]-x[~y])
            delta=np.abs(s[n:]-b)
            m.update(max_abs=float(delta.max()),mean_abs=float(delta.mean()),
                     exact=int((s[n:]==b).sum()),reversal=int((sign(b)*sign(s[n:])<0).sum()),
                     changed_tie=int(((sign(b)==0)!=(sign(s[n:])==0)).sum()),
                     pairs=int(y.sum()*(~y).sum()))
            if k in triggers:
                m["expanded"]=int(triggers[k][n:].sum())
                m["changed_gate"]=int((triggers[k][n:]!=variants["native"][1][k][n:]).sum())
            current[k]=m
        scores[mode]=current
    return dict(fit=config,scores=scores),raw


def tensors(run_a,run_b,name):
    a,b=[torch.load(common.parent_file(r,name),weights_only=True,map_location="cpu")
         for r in (run_a,run_b)]
    assert set(a)==set(b)
    result={}
    for k,x in a.items():
        y=b[k]
        assert x.shape==y.shape and x.dtype==y.dtype==torch.half
        diff=x.float()-y.float()
        result[k]=dict(max_abs=float(diff.abs().max()),mean_abs=float(diff.abs().mean()),
                       relative_l2=float(diff.norm()/x.float().norm()),changed=int((diff!=0).sum()),
                       size=x.numel())
    return result


def main():
    native,packed,e01=json.loads((common.OUT/"config.json").read_bytes())["parent_run_ids"]
    meta=[json.loads(common.parent_file(r,"summary.json").read_bytes()) for r in [native,packed]]
    assert meta[0]["mode"]=="native" and meta[1]["mode"] in ("packed","segmented","cached")
    sides={"segmented":[392],"cached":[392,672],"packed":[392,672,1008]}[meta[1]["mode"]]
    assert meta[0]["model_lock"]==meta[1]["model_lock"]
    assert [z for z in meta[0]["stats"] if z["side"] in sides]==meta[1]["stats"]
    files=[common.read_jsonl(common.parent_file(r,"predictions.jsonl")) for r in [native,packed]]
    assert all(len(x)==sum(s["n"] for s in m["stats"]) for x,m in zip(files,meta))
    report={}
    errors={}
    for side in sides:
        for prod in common.PRODUCTS:
            key=f"{prod}-{side}"
            groups=common.product_rows(prod)
            expected=groups["ref"]+groups["fit"]+groups["dev"]
            a,b=[[r for r in rs if r["side"]==side and r["product"]==prod] for rs in files]
            common.paired(a,expected); common.paired(b,expected)
            for u,v in zip(a,b):
                assert u["inputs"]==v["inputs"]
                for field in ("pos_sha256","mask_sha256","k","first_length","text"):
                    assert u["full"][field]==v["full"][field]
                if "tensors" in u:
                    assert u["tensors"]==v["tensors"]
                    errors[u["tensors"]]=tensors(native,packed,u["tensors"])
            n=len(groups["ref"])
            old=json.loads(common.parent_file(e01,f"scores-{prod}-{side}.json").read_bytes())
            assert old["ids"]==[r["id"] for r in a[n:]]
            assert old["scores"]["lm"]==[r["full"]["score"] for r in a[n:]]
            for k in meta[0]["taps"]:
                assert old["scores"][f"b{k}p.near.top2"]==[r["scores"][str(k)] for r in a[n:]]
            stats,raw=compare(a[n:],b[n:],expected[n:])
            stats["n"]=len(a)
            stats["same_tensor"]={k:sum(u["hashes"][k]==v["hashes"][k] for u,v in zip(a,b))
                                  for k in a[0]["hashes"]}
            stats["same_logits"]=sum(u["full"]["logits_sha256"]==v["full"]["logits_sha256"] for u,v in zip(a,b))
            report[key]=stats
            common.save(key+".json",raw)
            print(key,stats["same_tensor"],stats["same_logits"])
    assert len(errors)==4*len(sides)
    common.save("errors.json",errors)
    common.save("summary.json",dict(results=report,alternative=meta[1]["mode"],matched_e01=True,n_tensors=len(errors)))


if __name__=="__main__":
    main()
