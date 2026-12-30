"""M7. Check every intervention and parent. Only the offline reader sees masks."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys

import numpy as np
from PIL import Image
import torch

from . import inc_gain_check as parent, inc_mlp as worker, inc_mlp_hook as mlp
from . import inc_cascade_check as common
from .cohort import Sample
from .config import digest
from .inc_account import table, verify_source
from .inc_cascade import X_MANIFEST
from .inc_counterpart_check import positions
from .inc_fuse import require, read, sha
from .inc_subcell import project
from .runlog import tensor_digest, write_json

MODELS=("ad","qwen")
TAPS=("h16","h24","h31","h32","z")
BYTES=2*576*4*4


def target(sample,pair,hashes):
    item=sample.items[pair["visible"]["view_id"]]
    path=sample.data/item["mask"]
    hashes[str(path)]=digest(path)
    require(hashes[str(path)]==item["mask_sha256"],"mask hash")
    with Image.open(path) as img:
        mass=project(np.asarray(img)>0)
    require(mass.sum()==9*item["mask_pixels"] and
            np.allclose(np.array(item["coverage"]).ravel(),mass.sum(1)/128**2,rtol=0,atol=5.01e-7),"area")
    return mass>0


def rank(affected,values):
    """Compare each touched subpatch to untouched siblings; equal cell weights."""
    require(affected.shape==(576,4) and values.shape[-2:]==affected.shape,"distance shape")
    pairs=affected[:,:,None]&~affected[:,None,:]
    n=pairs.sum((1,2))
    ok=n>0
    if not ok.any():
        return 0,[None]*len(values)
    d=values[:,ok,:,None]-values[:,ok,None,:]
    p=((d>0)+.5*(d==0))*pairs[ok]
    return int(ok.sum()),(p.sum((2,3))/n[ok]).mean(1).tolist()


def selected_mask(affected,pair,old,s):
    """V's physical cells define the diagnostic for both V and N, never their LLM inputs."""
    qid=pair["visible"]["view_id"]+"::binary"
    selected=np.zeros(576,bool)
    cells=old[s,"all28",qid][0]["selection"]["query_cells"]
    require(len(cells)==len(set(cells))==12 and 0<=min(cells) and max(cells)<576,"V coordinate mask")
    selected[cells]=True
    return affected&selected[:,None]


def coverage(pairs,masks,old):
    def mixed(touch):
        return set(np.flatnonzero(touch.any(1)&~touch.all(1)))
    for s in common.SUPPORTS:
        counts=Counter()
        for i,p in pairs.items():
            a=mixed(selected_mask(masks[i],p,old,s))
            b=mixed(selected_mask(masks[i],dict(visible=p["normal"]),old,s))
            counts.update(all_cells=len(mixed(masks[i])),all_pairs=int(bool(mixed(masks[i]))),
                visible_only=int(bool(a) and not b),normal_only=int(bool(b) and not a),
                neither=int(not a and not b),both=int(bool(a and b)),selected_cells=len(a),
                selected_pairs=int(bool(a)),changed_both=int(bool(a and b) and a!=b),different=int(a!=b))
        yield dict(support=s,n=len(pairs),**counts)


def tracecheck(trace,mode,ad):
    require([k["layer"] for k in trace]==list(mlp.LAYERS),"layers")
    for z in trace:
        h=z["sha256"]
        require(z["mode"]==mode and z["calls"]==1 and z["rows"]==2304*(1+ad) and z["support_equal"]
                and z["width"]==1280 and z["hidden"]>1280,"block")
        require(h.keys()=={"input","gate","up","product","output","gate_new","up_new","product_new","output_new"}
                and all(re.fullmatch("[0-9a-f]{64}",v) for v in h.values()),"block fingerprints")
        if mode=="a":
            require(z["rebuilt_equal"] is True and
                    all(h[k]==h[k+"_new"] for k in ("gate","up","product","output")),"reconstruction")
        require((h["gate"]!=h["gate_new"])==(mode in ("g","b","p","e")) and
                (h["up"]!=h["up_new"])==(mode in ("u","b","f")),"changed branch")
        row=dict(layer=z["layer"],rows=z["rows"],hidden=z["hidden"])
        for tag in ("product","output"):
            x=z[tag]
            require(0<=x["changed"]<=576 and all(np.isfinite(t) and t>=0 for t in x.values())
                    and (x["changed"]==0)==(x["l2"]==0)==(mode=="a")== (h[tag]==h[tag+"_new"]),"dose")
            row.update({tag+"_"+k:v for k,v in x.items()})
        require((z["balance"] is not None)==(mode in ("e","f")),"matching design")
        if z["balance"]:
            for op in ("before","after"):
                t=z["balance"][op]
                require(0<=t["within_1pct"]<=t["n"]<=576 and
                        (not t["n"] or 0<t["ratio_min"]<=t["ratio_mean"]+1.e-6<=1.00001),"matching")
                row.update({op+"_"+k:v for k,v in t.items()})
        yield row


def packet(lm,ad,q,cells):
    base,template,_,end=parent.layout(lm,"ad" if ad else "qwen",q["body"])
    pos=positions(parent.POOL,cells,base["text_tokens"],ad)
    require(int(pos.max())==end,"endpoint reference")
    base=dict(base,rows_ref=16,rows_query=12,length=base["text_tokens"]+28,
                query_index=[i+17+(676 if ad else 576) for i in cells])
    return base,template,tensor_digest(pos),end


def shard(root,folder,part,s,files,cmd,hashes,sample):
    prior=common.load(folder/"logs/latest.json",hashes)
    meta_file=folder/"provenance/mlp.json"
    meta=common.load(meta_file,hashes)
    fp=hashes[str(meta_file)]
    model=meta["model"]
    require(model in MODELS and cmd[0]=="e002.inc_mlp" and len(cmd)==9 and
            dict(zip(cmd[1::2],cmd[2::2],strict=True))=={"--source":str(root/"dataset"),
            "--pairs":str(folder/"pairs.json"),"--model":model,"--support":s},"command")
    expected=worker.provenance(sample,folder/"pairs.json",model,s)
    expected["files"]={k:files[k] for k in worker.FILES}
    require(expected==meta,"provenance")
    path=folder/"answers/mlp.jsonl"
    tape=folder/"provenance/distance.bin"
    n=len(part)*2*len(mlp.MODES)
    raw=read(path,hashes).splitlines()
    hashes[str(tape)]=digest(tape)
    end=json.loads(read(folder/"logs/timing.jsonl",hashes).splitlines()[-1])
    require(end["event"]=="end" and end["status"]=="passed" and end["name"]=="inc-mlp" and
            end["fingerprint"]==fp and end["pid"]==prior["pid"] and end["counts"]["pairs"]==len(part)
            and end["counts"]["records"]==len(raw)==n and tape.stat().st_size==n*BYTES
            and end["notes"]==dict(answers=hashes[str(path)],distance=hashes[str(tape)],n=n),"ledger")
    require(end["counts"]["paired_tower"]==(n if model=="ad" else 0) and
            end["counts"]["query_tower"]==(n if model=="qwen" else 0),"physical towers")
    return model,fp,raw,tape,end["counts"]

def validate(z,q,model,rid,s,base,ref0,lm,index,bank,fp,prior,first):
    ad=model=="ad"
    key=q["question_id"]
    a=z["arm"]
    sel=z["selection"]
    frame=q["view_id"]
    require(z["status"]=="passed" and z["test"]=="inc-mlp" and z["fingerprint"]==fp and
            z["key"]==[a,key] and z["variant"]==a and z["model"]==model and
            sel["support"]==z["support"]==s and sel["comparison"]==("off" if ad else "absent") and
            sel["support_view_id"]==rid and z["asked_id"]==key and lm.prefix==q["prefix"],"identity")
    chosen=base["selection"]["query_cells"]
    cells=sel["query_cells"]
    expected,template,pos,endpoint=packet(lm,ad,q,chosen)
    require(cells==chosen and sel["ref_anchors"]==parent.POOL and z["input"]==expected and
            sel["template_sha256"]==template and sel["pos_sha256"]==pos and sel["endpoint"]==endpoint,
            "wrong rows, positions or template")
    features=sel["query_features"]
    support=sel["ref_features"]
    check=sel["row_hashes"]
    require(set(features)==set(support)==set(TAPS) and len(check)==4 and
            all(re.fullmatch("[0-9a-f]{64}",t) for t in (*features.values(),*support.values(),*check,sel["embeds_sha256"]))
            and check[1]==tensor_digest(torch.tensor(parent.POOL)) and check[3]==tensor_digest(torch.tensor(cells)),
            "feature certificate")
    require(index[rid]["sha0"]==sel["ref_pixels"] and index[frame]["sha0"]==sel["query_pixels"],"pixels")
    require(bank.setdefault((model,rid),[support,check[0]])==[support,check[0]] and
            bank.setdefault((model,a,frame),features)==features,"reference or independent query changed")
    if a=="a":
        original=ref0["selection"]["row_hashes"]
        require(original[::2]==[support["z"],features["z"]],"original raw z")
        if not ad:
            require(base["selection"]["row_hashes"]==check,"original packed tensors")
    else:
        prev=prior["a"]["selection"]["query_features"]
        require(all(prev[k]==features[k] for k in ("h16","h24")) and
                all(prev[k]!=features[k] for k in ("h31","h32","z")),"intervention boundary")
    same=next((m for m,v in prior.items() if v["selection"]["embeds_sha256"]==sel["embeds_sha256"]),None)
    replay=not ad and a=="a" and first
    require(z["replay"]==replay and z["alias"]==same,"source type")
    prev=base if not ad and a=="a" else prior.get(same)
    if prev is not None:
        require(all(z[k]==prev[k] for k in ("answer","scores","input","margin")) and
                check==prev["selection"]["row_hashes"],"replay")
    if prev is not None and not replay:
        require(z["seconds"]==0.,"reuse")
    origin="replay" if replay else "reuse" if prev else "new"
    return parent.decode(z,q,lm),origin


def run(root,wave,out):
    assert __debug__ and not out.exists() and out.parent==root/"summary"
    hashes={}
    sample=Sample(root/"dataset")
    pairs,qs,scores=parent.baseline(root,hashes)
    index=parent.inc_gain_input.index(root)
    sig=common.load(root/"summary/gain-input/audit.json",hashes)
    require(sha(read(root/"summary/gain-input/views.jsonl",hashes))==sig["sha"]["views.jsonl"],"pixel inventory")
    old=parent.parents(root,qs,scores,hashes)
    lms={m:parent.tokenizer(m) for m in MODELS}
    spec=common.load(root/f"config/{wave}.queue.json",hashes)
    snap=verify_source(root,wave,spec)
    hashes[str(root/f"provenance/{wave}/source.tar.gz")]=snap["tar_sha256"]
    outputs,groups=defaultdict(list),defaultdict(list)
    seen=set()
    bank={}
    masks={pid:target(sample,p,hashes) for pid,p in pairs.items()}
    outputs["coverage"]=list(coverage(pairs,masks,old))
    for folder,part,s,files,cmd in common.jobs(root,wave,X_MANIFEST,hashes,"e002.inc_mlp"):
        model,fp,lines,tape,counts=shard(root,folder,part,s,files,cmd,hashes,sample)
        stream=iter(enumerate(lines,1))
        count=Counter()
        with tape.open("rb") as values:
            for pid in part:
                require((model,s,pid) not in seen,"duplicate case")
                seen.add((model,s,pid))
                pair=pairs[pid]
                rid=pair["support"][s]
                subset=selected_mask(masks[pid],pair,old,s)
                for role,item in sample.sides(pair):
                    key=item["view_id"]+"::binary"
                    q=qs[key]
                    base=old[s,"all28",key][0]
                    ref0=old[s,"ad" if model=="ad" else "full",key][0]
                    prior={}
                    for mode in mlp.MODES:
                        j,b=next(stream)
                        z=json.loads(b)
                        require(z["arm"]==mode,"mode order")
                        rec,source=validate(z,q,model,rid,s,base,ref0,lms[model],index,bank,fp,prior,pid==part[0])
                        if mode=="a" and model=="qwen":
                            require(rec["m"]==scores[s,"all28",key],"original margin")
                        count[source]+=1
                        if source!="reuse":
                            count["generated_tokens"]+=rec["steps"]
                        h=z["distance"]
                        require(h["offset"]==values.tell() and h["length"]==BYTES,"array offset")
                        bytes_=values.read(BYTES)
                        require(sha(bytes_)==h["sha"],"distance hash")
                        scores_=np.frombuffer(bytes_,dtype="<f4").reshape(2,576,4)
                        require(np.isfinite(scores_).all() and scores_.min()>=-2e-6 and scores_.max()<=2.000002,"cosine")
                        n,(h31,h32)=rank(masks[pid],scores_)
                        sn,(s31,s32)=rank(subset,scores_)
                        head=dict(model=model,support=s,mode=mode,role=role)
                        outputs["cases"].append(dict(head,pair_id=pid,view_id=item["view_id"],ref=rid,code=pair["code"],
                            product=pair["product"],camera=pair["camera"],batch=pair["batch"],bin=pair["bin"],
                            **rec,n_mixed=n,h31=h31,h32=h32,n_selected=sn,selected31=s31,selected32=s32,
                            source=source,shard=folder.name,line=j,row_sha=sha(b),array_sha=h["sha"]))
                        for row in tracecheck(z["trace"],mode,model=="ad"):
                            groups[model,s,mode,role,row["layer"]].append(row)
                        prior[mode]=z
                    # Equal initial state and projections on equivalent first blocks.
                    trace={a:t["trace"][0]["sha256"] for a,t in prior.items()}
                    for k in ("input","gate","up","product","output"):
                        require(len({h[k] for h in trace.values()})==1,"MLP baseline mismatch")
                    for a,b,k in (("g","b","gate_new"),("u","b","up_new"),("e","g","product_new"),
                                  ("f","u","product_new")):
                        require(trace[a][k]==trace[b][k],"first layer branch mismatch")
                    require(prior["e"]["trace"][0]["balance"]==prior["f"]["trace"][0]["balance"],"first layer dose")
            require(not values.read(1) and next(stream,None) is None,"trailing data")
        require(count["new"]+count["replay"]==counts["generations"] and count["replay"]==counts["replays"]
                and count["reuse"]==counts.get("reused",0) and count["generated_tokens"]==counts["generated_tokens"],
                "generation count")
    require(len(seen)==len(pairs)*4 and len(outputs["cases"])==len(seen)*14,"incomplete M7")
    for (m,s,a,role,i),rows in sorted(groups.items()):
        require(len(rows)==len(pairs) and len({tuple(z) for z in rows})==1,"layer rows incomplete")
        means={k:np.mean([z[k] for z in rows]) for k in rows[0] if k!="layer"}
        outputs["doses"].append(dict(model=m,support=s,mode=a,role=role,layer=i,n=len(rows),**means))
    out.mkdir()
    for name,rows in outputs.items():
        table(out/(name+".csv"),rows)
    counts=dict(Counter(z["source"] for z in outputs["cases"]))
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),stage=wave,inputs=hashes,module=digest(__file__),
                manifest=X_MANIFEST,counts=counts,sha={f.name:digest(f) for f in sorted(out.glob("*.csv"))},
                scope="H31/H32 compare touched slots with untreated siblings against the same support slot. "
                      "N uses the matched V mask. Selected subset uses the V consensus cells for both images. Fingerprints for hidden MLP branches sample 8 columns across all rows."))
    print(out,{k:len(v) for k,v in outputs.items()},counts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--stage",default="mlp01")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.root.resolve(),a.stage,a.out.resolve())
