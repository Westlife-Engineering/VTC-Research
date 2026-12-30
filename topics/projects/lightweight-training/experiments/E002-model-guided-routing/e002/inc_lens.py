"""K5. CPU-only diagnostic of the saved prediction directions on J8 SS.

The factor sqrt(width) converts a unit direction to unit RMS. It is constant
for all examples. The missing raw norms preclude exact RMSNorm or a residual
decomposition. Neither the projection nor its rounding check is a new answer.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch

from . import inc_label_stats as j8
from .config import AD_DIR, EXP, PILOT, QWEN_DIR, digest, load_pilot
from .inc_account import table
from .inc_semantic_geometry import LAYERS, load_order
from .inc_stats import bootstrap
from .main_table import LETTER_TOKENS
from .questions import NONE, body, letter, menu_for, shift_menu
from .runlog import write_json

K1 = "3bab8a0f48bcbefd7672b16501dacf839750ada8365f580ed507bd38a4803c45"
J8 = "6fb381c8ae0b83acb83f845e9d629a9b03f93a0a989faf080c014fb62cf34302"
PARAMS = "c8d1e5edb0500300236f988e47bc04bef6f14f429f08d6f70acbaa3e45d53caa"
CODES = (*j8.CODES, NONE)
LETTERS = "ABCDEFGHI"
MAPS = ("semantic", "fixed7", "fixed8_with_none")


def checked(path, expected, hashes):
    value = digest(path)
    if value != expected:
        raise ValueError(f"input changed: {path}")
    hashes[str(path)] = value
    return path


def weights(model, folder, hashes):
    """Hash both complete tensors against the frozen checkpoint inventory."""
    meta = json.loads(checked(folder/"audit.json", PARAMS, hashes).read_bytes())
    assert meta["revisions"] == load_pilot()["revisions"]
    index = (AD_DIR if model == "ad" else QWEN_DIR)/"model.safetensors.index.json"
    assert str(index) == meta[model]["index"]
    mapping = json.loads(checked(index, meta[model]["sha256"], hashes).read_bytes())["weight_map"]
    with checked(folder/"parameters.csv", meta["sha"]["parameters.csv"], hashes).open() as f:
        params = {z["key"]:z for z in csv.DictReader(f)}
    assert list(LETTER_TOKENS) == list(LETTERS) and list(LETTER_TOKENS.values()) == list(range(32,41))
    result, proof = [], {}
    for key in ("model.norm.weight", "lm_head.weight"):
        path = index.parent/mapping[key]
        with safe_open(path, framework="pt", device="cpu") as sf:
            x = sf.get_tensor(key)
            assert x.dtype == torch.bfloat16 and x.is_contiguous()
            sha = hashlib.sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest()
            assert sha == params[key][model]
            proof[key] = dict(path=str(path), sha256=sha)
            result.append(x.clone() if x.ndim == 1 else x[list(LETTER_TOKENS.values())])
            del x
    assert result[0].shape == (3584,) and result[1].shape == (9,3584)
    return *result, proof


def project(x, norm, head, rounded=False):
    if (x.ndim != 2 or x.shape[1:] != norm.shape or head.shape != (9,x.shape[1])
            or x.dtype != torch.float32 or not torch.all((x.norm(dim=1)-1).abs()<2e-6)):
        raise ValueError("expected finite unit prediction vectors")
    scale = math.sqrt(x.shape[1])
    if rounded:
        # Diagnostic only. The epsilon term and pre-normalization scale are unavailable.
        return (((x*scale).bfloat16()*norm).float() @ head.float().T).double().numpy()
    return ((x.double()*scale*norm.double()) @ head.double().T).numpy()


def permutation(base):
    """Return semantic-to-letter indices for ordinary and intentionally wrong maps."""
    actual = np.array([[LETTERS.index(letter(m,c)) for c in CODES] for m in (base,shift_menu(base))])
    assert np.array_equal(actual[1], (actual[0]-1)%9)
    fixed = np.stack([actual[0], actual[0]])
    seven = fixed.copy()
    # Retain the seven letters that denote concrete options on both menus.
    # Swap only the two slots affected by the moving none option.
    moved, = np.flatnonzero(actual[0] == actual[1,-1])
    seven[1,[moved,-1]] = seven[1,[-1,moved]]
    assert seven[1,-1] == actual[1,-1] and (seven[0,:8] == seven[1,:8]).sum() == 7
    return np.stack([actual, seven, fixed])


def endpoint(model, data, cases, ids, raw, seed):
    """Check K1 indices against J8 rows and both actual question bodies."""
    scores = np.empty((len(ids),2,2,9))
    maps = []
    for t,pid in enumerate(ids):
        base = menu_for(data[model,"SS","base",pid,"V"]["menu_pair_id"],"type",seed)
        maps.append(permutation(base))
        for r,role in enumerate(j8.ROLE):
            trace = cases[model,pid,role]
            for m,menu in enumerate(j8.MENU):
                row = data[model,"SS",menu,pid,role]
                assert row["question_id"] == trace["question_id"]
                assert row["path"] == trace["j8_path"] and row["line"] == trace["j8_"+menu]
                z = raw[row["path"],int(row["line"])]
                assert z["key"] == ["SS",menu,row["question_id"]] and z["model"] == model
                asked = base if m == 0 else shift_menu(base)
                assert hashlib.sha256(body("type",asked).encode()).hexdigest() == z["body_sha256"]
                assert letter(asked,row["truth"]) == z["truth_letter"] == row["truth_letter"]
                score = scores[t,r,m] = np.array([z["scores"][a] for a in LETTERS])
                concrete = score[maps[-1][0,m,:8]]
                np.testing.assert_allclose(concrete - np.logaddexp.reduce(concrete), row["p"], atol=1e-10,rtol=0)
    return scores,np.stack(maps)


def events(scores, target, index, labels):
    """Image and edge outcomes, shape (units, V/N, base/shift/joint)."""
    assert scores.shape == (len(target),2,2,8) and np.isfinite(scores).all()
    one = np.eye(8,dtype=bool)[target][:,None,None,:]
    wins = (scores*one).sum(-1) > np.where(one,-np.inf,scores).max(-1)
    left,right = index
    diff = scores[left]-scores[right]
    a,b = labels
    assert (a!=b).all()
    first = diff[np.arange(len(a)),:,:,a]
    second = diff[np.arange(len(b)),:,:,b]
    other = (diff.sum(-1)-first-second)/6
    u,v = first-other,other-second
    def joint(y):
        return np.concatenate((y,y.all(-1,keepdims=True)),axis=-1).astype(int)
    return dict(rank1=joint(wins),both=joint(np.minimum(u,v)>j8.EPS)),u,v


def discrepancies(ref, pred):
    """Compare within-question ranks, including exact ties and top changes."""
    i,j = np.triu_indices(ref.shape[-1],1)
    changed = np.sign(ref[...,i]-ref[...,j]) != np.sign(pred[...,i]-pred[...,j])
    top = lambda x: x == x.max(-1,keepdims=True)
    delta = pred-ref
    return dict(order_changed=changed.any(-1), pairs_changed=changed.sum(-1),
                winner_changed=(top(ref)!=top(pred)).any(-1),
                j8_tied=top(ref).sum(-1)>1, projection_tied=top(pred).sum(-1)>1,
                max_centered_error=np.abs(delta-delta.mean(-1,keepdims=True)).max(-1))


def interval(x, inv, weights, draws):
    p = np.bincount(inv,weights*x,minlength=draws.shape[1])
    z = draws @ p / len(p)
    low,high = np.quantile(z[1:],[.025,.975])
    return dict(value=z[0],lo=low,hi=high,positive=int((p>j8.EPS).sum()),negative=int((p< -j8.EPS).sum()))


def summarize(model, mapping, values, design, draws, output):
    for metric,(inv,w) in design.items():
        for r,role in enumerate((*j8.ROLE,"V-N")):
            for m,menu in enumerate((*j8.MENU,"joint")):
                group = dict(model=model,mapping=mapping,metric=metric,role=role,menu=menu)
                series = {}
                for layer,bundle in values.items():
                    z = bundle[metric][:,:,m]
                    x = z[:,r] if r < 2 else z[:,0]-z[:,1]
                    series[layer] = x
                    output["main"].append(dict(**group,layer=layer,n=len(x),count=x.sum(),
                                               raw=x.mean(),**interval(x,inv,w,draws)))
                for start,end in (("L21","L28"),("L21","J8"),("L28","J8"),("round28","J8")):
                    x,y = series[start],series[end]
                    ci = interval(x-y,inv,w,draws)
                    output["change"].append(dict(**group,start=start,end=end,n=len(x),
                        lost=int((x>y).sum()),gained=int((y>x).sum()),raw=(x-y).mean(),**ci))


def write_or_verify(out,output,verify):
    """Verify without touching an accepted result or writing temporary files."""
    if not verify:
        out.mkdir()
    hashes = {}
    for name,rows in output.items():
        path = out/(name+".csv")
        if verify:
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            assert digest(path)==hashlib.sha256(stream.getvalue().encode()).hexdigest(),path
        else:
            table(path,rows)
        hashes[path.name] = digest(path)
    return hashes


def run(root,checkpoint,out,verify=False):
    if not __debug__:
        raise RuntimeError("acceptance requires enabled assertions")
    root,checkpoint,out = root.resolve(),checkpoint.resolve(),out.resolve()
    if out.exists()!=verify or out.parent != root/"summary":
        raise ValueError("use a fresh summary directory or --verify for an existing one")
    trace = root/"summary/semtrace"
    hashes = {str(PILOT):digest(PILOT)}
    meta = json.loads(checked(trace/"audit.json",K1,hashes).read_bytes())
    parent = json.loads(checked(root/"summary/label-grid/audit.json",J8,hashes).read_bytes())
    assert meta["j8"] == J8 and meta["manifest"] == parent["manifest"]
    assert meta["source"] == parent["source"] == str(root/"dataset")
    with checked(trace/"cases.csv",meta["sha"]["cases.csv"],hashes).open() as f:
        reader = list(csv.DictReader(f))
    cases = {(z["model"],z["pair_id"],z["role"]):z for z in reader}
    assert len(cases)==len(reader)==1440
    raw = {}
    for name,evidence in parent["shards"].items():
        with checked(Path(name), evidence["sha256"],hashes).open() as f:
            for n,line in enumerate(f,1):
                z = json.loads(line)
                if z["arm"] == "SS":
                    raw[name,n] = z
    assert len(raw)==2880
    data,items,by,files = j8.load(root)
    hashes.update(files)
    edges = j8.graph(items,by,j8.binary_filter(root,hashes))
    ids = sorted(items)
    loc = {k:i for i,k in enumerate(ids)}
    target = np.array([j8.CODES.index(items[i]["code"]) for i in ids])
    idx = np.array([[loc[e[k]] for e in edges] for k in ("left","right")])
    labels = target[idx]
    products,inv,w = j8.get_weights(edges)
    ii = np.array([products.index(items[i]["product"]) for i in ids])
    assert len(products)==18 and (np.bincount(ii)==20).all()
    design = dict(both=(inv,w),rank1=(ii,np.full(len(ids),1/20)))
    draws = bootstrap(len(products),4000,42)
    output = {k:[] for k in ("main","change","cases","edges","agreement")}
    proofs = {}
    for model in j8.MODELS:
        norm,head,proofs[model] = weights(model,checkpoint,hashes)
        jscore,maps = endpoint(model,data,cases,ids,raw,load_pilot()["seed"])
        positions = {k:i for i,k in enumerate(load_order(reader,model,items))}
        order = [positions[pid,role] for pid in ids for role in j8.ROLE]
        file = checked(trace/(model+".pt"),meta["sha"][model+".pt"],hashes)
        tensors = torch.load(file,weights_only=True,map_location="cpu",mmap=True)
        scores = {}
        for layer in LAYERS:
            x = torch.stack([tensors[f"{layer}.{m}.pred"][order] for m in j8.MENU],dim=1)
            assert x.shape == (720,2,3584)
            x = x.reshape(-1,3584)
            scores[layer] = project(x,norm,head).reshape(360,2,2,9)
            if layer=="L28":
                scores["round28"] = project(x,norm,head,True).reshape(360,2,2,9)
        scores["J8"] = jscore
        for k,mapping in enumerate(MAPS):
            semantic = {name:np.take_along_axis(s,maps[:,k,None],axis=-1) for name,s in scores.items()}
            values = {}
            for layer,s in semantic.items():
                event,u,v = events(s[...,:8],target,idx,labels)
                values[layer] = event
                if k:
                    continue
                for i,e in enumerate(edges):
                    for r,role in enumerate(j8.ROLE):
                        output["edges"].append(dict(model=model,layer=layer,role=role,edge=i,
                            product=e["product"],camera=e["camera"],left=e["left"],right=e["right"],
                            A=e["A"],B=e["B"],weight=w[i],u=u[i,r,0],v=v[i,r,0],
                            shift_u=u[i,r,1],shift_v=v[i,r,1],joint=event["both"][i,r,2]))
                for i,pid in enumerate(ids):
                    for r,role in enumerate(j8.ROLE):
                        for m,menu in enumerate(j8.MENU):
                            row = data[model,"SS",menu,pid,role]
                            output["cases"].append(dict(model=model,layer=layer,role=role,menu=menu,
                                pair_id=pid,product=items[pid]["product"],code=items[pid]["code"],
                                letters="".join(LETTERS[t] for t in maps[i,0,m]),index=positions[pid,role],
                                j8_actual=row["actual"],j8_bf16_tie=row["bf16_tie"],
                                rank1=event["rank1"][i,r,m],joint=event["rank1"][i,r,2],
                                **dict(zip(CODES,s[i,r,m]))))
                if layer in ("L28","round28"):
                    for size in (8,9):
                        diff = discrepancies(semantic["J8"][...,:size],s[...,:size])
                        for i,pid in enumerate(ids):
                            for r,role in enumerate(j8.ROLE):
                                for m,menu in enumerate(j8.MENU):
                                    output["agreement"].append(dict(model=model,layer=layer,role=role,
                                        menu=menu,pair_id=pid,size=size,
                                        **{a:b[i,r,m] for a,b in diff.items()}))
            if not k:
                counts = (values["J8"]["rank1"][:,0,2].sum(),*values["J8"]["both"][:,:,2].sum(0))
                assert counts == {"ad":(122,223,54),"qwen":(87,158,51)}[model],counts
            summarize(model,mapping,values,design,draws,output)
    decision = [z for z in output["change"] if z["model"]=="qwen" and z["mapping"]=="semantic"
                and z["role"]=="V" and z["menu"]=="joint" and z["start"]=="L21" and z["end"]=="L28"]
    assert len(decision)==2
    triggered = [z["metric"] for z in decision if z["value"]>=.05-1e-12 and z["lo"]>0]
    code = {k:digest(EXP/k) for k in ("e002/inc_lens.py","tests/test_inc_lens.py","e002/inc_label_stats.py",
        "e002/inc_semantic_geometry.py","e002/inc_stats.py","e002/questions.py","e002/main_table.py",
        "e002/inc_account.py","e002/config.py","e002/runlog.py")}
    saved = write_or_verify(out,output,verify)
    audit = dict(schema="e002/lens-v1",source=str(root),inputs=hashes,code=digest(__file__),files=code,
        rows={k:len(v) for k,v in output.items()},tensors=proofs,revisions=load_pilot()["revisions"],
        letter_ids=LETTER_TOKENS,roles=j8.ROLE,codes=CODES,torch=torch.__version__,numpy=np.__version__,
        projection="sqrt(3584) * unit * final RMS weight @ letter head.T in float64. round28 uses two BF16 roundings and a float32 product. No original RMS denominator.",
        reference="J8 is original FP32 nine-letter log softmax after BF16 final state. Only within-image contrasts are comparable. No decoding changes.",
        controls="N uses paired V code. fixed7 holds 7 shared concrete letters and moves the displaced class. fixed8_with_none holds the base map, deliberately mixing in none.",
        weighting="Product > camera > image > incident edge, or equal images per product. 4000 paired whole product draws, seed 42. Changes are start minus end.",
        trigger="Qwen semantic V joint L21 minus L28 >= 0.05 with positive lower bound on either endpoint.",
        triggered=triggered,sha=saved,
        command=["-B","-m","e002.inc_lens","--root",str(root),"--checkpoint",str(checkpoint),"--out",str(out)])
    if verify:
        assert json.loads((out/"audit.json").read_bytes()) == json.loads(json.dumps(audit))
    else:
        write_json(out/"audit.json",audit)
    print(decision,triggered)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for flag in ("root","checkpoint","out"):
        ap.add_argument("--"+flag,required=True,type=Path)
    ap.add_argument("--verify",action="store_true",help="recompute and check every output in memory")
    run(**vars(ap.parse_args()))
