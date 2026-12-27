"""D129i. Observable nearest-prefix coverage, blind to all model scores and trial labels."""
from pathlib import Path
import hashlib
import json
import math
import sys

from paired import check
from budget_source import PARENT, lookup

MODEL="cc594898137f460bfe9f0759e9844b3ce807cfb5"
FEATURES=("radius","mean","shift","risk")
DOC="records/D129.md"


def config(name="D129i"):
    return dict(name=name,kind="analysis",decision=DOC,program="prefix_features.py",
                parents=["R01","R69","D109i"],pred=["R69"],samples=["A","calibration"],
                code=["test_prefix_features.py","budget_source.py","frontend.py","paired.py","records/R109.md"],
                reserve_bytes=200_000_000,threads=2,dtype="float32",model=MODEL,features=list(FEATURES),
                outputs=["summary.json","signals.jsonl"])


def features(query,indices):
    import torch
    check(query.device.type=="cpu" and query.dtype==torch.bfloat16 and query.shape==(576,3584),"visual layout")
    check(len(indices)==len(set(indices))==72 and all(type(i) is int and 0<=i<576 for i in indices),"prefix")
    idx=torch.tensor([indices,[(i+288)%576 for i in indices]])
    x=query.float()
    norms=torch.linalg.vector_norm(x,dim=1,keepdim=True)
    check(torch.isfinite(norms).all() and torch.all(norms>0),"null or nonfinite row")
    x=x/norms
    sim=x @ x.index_select(0,idx.flatten()).T
    residual=(1-sim.view(576,2,72).amax(dim=2).T).clamp_(0,2)
    residual.scatter_(1,idx,0)
    radius,shift=residual.amax(dim=1).tolist()
    mean=residual[0].double().mean().item()
    check(0<=mean<=radius<=2 and 0<=shift<=2,"invalid cover")
    return dict(radius=radius,mean=mean,shift=shift)


def prepare(st,items):
    from verify_run import readlines
    index=lookup(st.path_for("D109i","out/choices.jsonl"),items)
    by_id={}
    for path in st.select_paths(["R69"]):
        st.check_stop()
        for r in readlines(path):
            if r["arm"]!=PARENT:
                continue
            sid=r["id"]
            s,v=items[sid],index[sid]
            b=r["branch"]
            check(sid not in by_id and b==v["branch"] and r["order"]==v[b],"R69 sequence")
            check(s["role"]==v["role"]==r["role"] and s["sha256"]==v["sha256"]==r["sha256"],"R69 image")
            z=r["signals"]["pool"]
            check(math.isfinite(z) and (z>=r["signals"]["cut"])==(b=="H"),"R69 gate")
            by_id[sid]=(r["visual_hash"],b,v[b][:72],z)
    check(by_id.keys()==items.keys(),"prefix coverage")
    return by_id


def main(path):
    import torch
    from safetensors import safe_open
    from runio import rows,sha_tensor
    import study as st
    state=st.get(path)
    cfg=state["config"]
    check(cfg==config(state["name"]),"design drift")
    torch.set_num_threads(cfg["threads"])
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    root,_,status,_=st.info("R01")
    index=root/"cache_index.json"
    receipt=st.get(root/"review.json")["cache_index"]
    check(status["receipt"]==state["receipts"]["R01"] and receipt==st.sha(index),"R01 cache provenance")
    cache=st.get(index)
    items={r["id"]:{k:r[k] for k in ("role","sha256")} for r in rows(cfg["samples"])}
    check(len(items)==len(cache)==12221 and set(cache)==set(items),"unexpected data")
    plan=prepare(st,items)
    out=path.parent/"out"
    out.mkdir()
    counts={}
    with (out/"signals.jsonl").open("x") as f,torch.inference_mode():
        for j,sid in enumerate(sorted(items)):
            if j%50==0:
                st.check_stop()
            if j%1000==0:
                print(st.now(),j,flush=True)
            s,c=items[sid],cache[sid]
            visual,b,idx,z=plan[sid]
            key=hashlib.sha256(sid.encode("utf-8")).hexdigest()
            source=st.R/"cache/prompts"/key[:2]/(key+".safetensors")
            check(c["id"]==sid and c["image"]==s["sha256"] and c["signature"]["visual_hash"]==visual
                  and st.sha(source)==c["file"],"unverified prompt")
            with safe_open(source,framework="pt",device="cpu") as data:
                meta=data.metadata()
                check(meta["id"]==sid and meta["model"]==MODEL,"model or image identity")
                q=data.get_tensor("query")
                check(sha_tensor(q)==visual,"merger mismatch")
                values=features(q,idx)
                del q
            row=dict(id=sid,role=s["role"],sha256=s["sha256"],visual=visual,branch=b,
                     prefix=st.digest(idx),risk=z,**values)
            f.write(json.dumps(row,separators=(",",":"),allow_nan=False)+"\n")
            tag=s["role"]+"-"+b
            counts[tag]=counts.get(tag,0)+1
    check(counts["A-H"]==1391 and counts["A-L"]==990 and counts["calibration-H"]==1456
          and counts["calibration-L"]==8384,"gate census")
    st.put(out/"summary.json",dict(samples=state["samples"],parents=state["receipts"],counts=counts,
             cache=receipt,signals=st.sha(out/"signals.jsonl"),features=list(FEATURES),model=MODEL),new=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
