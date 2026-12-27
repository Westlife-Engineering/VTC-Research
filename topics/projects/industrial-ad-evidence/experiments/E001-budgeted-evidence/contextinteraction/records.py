"""Load the registered MR02 and NZ01 factorial observations, with source checks."""
import numpy as np
from common import expired, parent_file, read_jsonl
from contextinteraction.effects import center, components, features, rms, seam
from multitask.panel import panel
from multitask.vqa import parse
from multitask.grade import TASK
from responsefield.score import join
from scorecard import read
from surround.score import check


def observation(r,i,answers,selection,side,linear=None):
    q = r["questions"][i]
    n = len(q["options"])
    expect = np.array(selection)
    assert len(set(selection))==len(selection)==(7 if side==7 else 16)
    mask = np.zeros(side**2,int)
    mask[expect]=1
    x,y,a,b,s = center([v["scores"][:n] for v in answers])
    features_ = features(x,y,a,b,s,seam(mask.reshape(side,side)))
    e,local,outer = components(x,y,a,b)
    if linear is not None:
        features_["first"] = rms(linear)
    before,after = [parse(v["raw"],n) for v in (answers[0],answers[-1])]
    # Join truth only to grade the target generation. No correctness in the predictors.
    outcomes = dict(changed=int(before!=after),gain=int(before!=q["answer"]==after),
                    loss=int(after!=q["answer"]==before),base=int(before==q["answer"]),
                    short=int(after==q["answer"]),invalid=int(None in (before,after)))
    assert outcomes["base"]-outcomes["short"]==outcomes["loss"]-outcomes["gain"]
    identity = (r["id"],q["id"],r["source"],TASK[q["task"]],r["sha256"],r["reference_sha256"])
    return dict(identity=identity,selected=expect,features=features_,y=outcomes,
                vectors=dict(even=e,local=local,outer=outer,direct=s-x))


def mr(run):
    groups,model,_ = join(read(run)["inputs"])
    routes = {k:{} for k in ("own","transfer","random")}
    for r,d,obs,_ in groups:
        for i,o in enumerate(obs.values()):
            for name,entries in routes.items():
                a = d["arms"][name]
                values = [d["base"][k][i] for k in ("query","normal")]
                values += [a[k]["answers"][i] for k in ("add","drop","short")]
                ix = a["selected"][i]
                rec = observation(r,i,values,ix,7,o["b"][ix].sum(0))
                key = rec["identity"][:2]
                assert key not in entries
                entries[key]=rec
    assert all(len(d)==80 for d in routes.values())
    return model,routes


def nz(run):
    frozen,original,*runs = read(run)["inputs"][:4]
    b = read(original)
    old = {z["id"]:z for z in read_jsonl(parent_file(original,"multi.jsonl"))}
    assert len(old)==b["n"]==144 and b["panel"]==frozen
    mixed = {}
    for rid in runs:
        h = read(rid)
        assert h["model"]==b["model"] and h["base"]==original and h["panel"]==frozen
        assert h["tokens"]==b["tokens"] and h["cap"]==8 and h["n"]==72
        for z in read_jsonl(parent_file(rid,"cases.jsonl")):
            assert z["id"] not in mixed
            mixed[z["id"]] = z
    assert mixed.keys()==old.keys()
    result = {}
    for r in panel(frozen):
        expired()
        base,d = old.pop(r["id"]),mixed.pop(r["id"])
        assert r["sha256"]==d["image"]==base["image"]
        assert r["reference_sha256"]==d["reference"]==base["reference"]
        check(d["arms"],base)
        arms = [base["arms"][k] for k in ("own.detail","own.normal")]
        arms.extend(d["arms"][k] for k in ("qr","rq","near"))
        assert all(len(a["answers"])==len(r["questions"]) for a in arms)
        for i in range(len(r["questions"])):
            rec = observation(r,i,[a["answers"][i] for a in arms],arms[-1]["selected"],14)
            key = rec["identity"][:2]
            assert key not in result
            result[key] = rec
    assert not old and not mixed and len(result)==712
    return b["model"],result
