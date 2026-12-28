"""K8 reference-only replay. CPU, B3, 384 training images, no language forward."""
from __future__ import annotations

import argparse
import ast
import gzip
from hashlib import sha256
import math
import os
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from torch.nn import functional as F

from . import depth_trace, field_order as fo, receiver_audit as src, reference_score as rs
from .control_score import digest, read
from .locks import ROOT, MODEL
from .pixel_audit import save
from .score_io import check, load_manifest
from .swap_brief import EXP, receipt

PLAN = "36532f8a19f07f8adcdb8761908e150d042127e3371d257ce4fea5945b7990aa"
TUNE = "05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d"
INIT = "ab21f9814845e98d3da57fc3b77cf0af5e1b207d428dcfc2290d48397436c2e2"
WEIGHT = "65c25caf04f75828e6a62e83606c4c6e3180fdddda14c5ddfb5ba4d2f64bc663"
VERSION = "hidden-reference-v1"
FIELDS = ("vis","type","loc")
MODES = ("short","core4","open4")
BLOCKS = (0,6,13,27)
SHAPE = (384,3,3,16,3584)
MANIFEST = ROOT/"manifests/tune.jsonl"
STATIC = dict(depth_trace.SOURCES,key_share=depth_trace.FULL_SHARE,host=src.STATIC["host"],
              routes=src.STATIC["routes"],
              routes_map="06a2c45338a4f7bf539732b92121b0e608e515f033e77b6600850454f37445b0",
              hidden_reference="71b2c91452828d8557bebf76e7a3b1fd6f69765914f31be12ab2535014d8f4e7")
FUNCTIONS = dict(frozen_init="11247f3a93b4ceec6e5d315517de3621a389c1ee7cac44303eec4ebb034cef31",
                 model_hash="62f2b93f2e0b3cb5adeed1b789863cb4b5a95522f7331c3f106df7e3da030a1d",
                 restore="fb9087ec88b514e6b1a4b82ee660a54c73f68ec619cb016098d11d7906e085c3")


def signature(x):
    check(x.device.type=="cpu" and x.is_contiguous(),"contiguous CPU tensor")
    return sha256(memoryview(x.view(torch.uint8).numpy())).hexdigest()


def source(root):
    for module,h in STATIC.items():
        check(digest(root/f"lt/{module}.py")==h,"source drift "+module)
    functions = {}
    for module in ("learn","worker"):
        txt = (root/f"lt/{module}.py").read_text()
        for node in ast.parse(txt).body:
            if isinstance(node,ast.FunctionDef) and node.name in FUNCTIONS:
                functions[node.name] = sha256(ast.get_source_segment(txt,node).encode()).hexdigest()
    check(functions==FUNCTIONS and "from .hidden_reference import prepare as fn" in txt,
          "checkpoint or prepare wiring")


def expected():
    path = EXP/"configs/k8-ref.json"
    check(digest(path)==PLAN,"K8 config")
    spec = read(path)
    job, = spec["jobs"]
    c = dict(**spec["common"],**job)
    c["parents"] = c["parents"]+[Path(c["init"]).parent.name]
    return dict(c,init_sha256=INIT,manifests={str(MANIFEST):TUNE},seed=42,taps=[16],side=448,slots=[0],
                ref_k=[16],start=0,stop=None,stride=1,attention="sdpa",precision="BF16 host / FP32 adapter",
                model_revision=rs.MODEL,dataset_revision=rs.DATA,soft_limit=1580,timeout_seconds=1740)


def protocol(c):
    exp = expected()
    extra = {"source_dir","source_hash","commit","env_hash"}
    check(set(c)==set(exp)|extra and all(c[k]==v for k,v in exp.items()) and
          c["env_hash"]==digest(ROOT/"provenance/pip.freeze"),"K8 protocol")


def registered(d):
    card = read(EXP/"results/runs"/(d.name+".json"))
    check(card["label"]=="K8-ref" and card["status"]=="passed" and card["split"]==["tune"] and
          d.resolve()==ROOT/"runs"/d.name and card["artifact_uri"]==str(d),"unregistered activation cache")
    c,ledger,ev = receipt(d,"prepare")
    protocol(c)
    path = Path(c["source_dir"])
    check(path.is_relative_to(ROOT/"provenance") and str(path)==card["snapshot_uri"] and
          c["source_hash"]==card["working_tree_hash"]==digest(path/"sha256.json") and
          c["parents"]==card["parent_run_ids"] and card["environment"]==c["env_hash"] and
          card["hardware"]["host"]=="gpu41" and "3090" in card["hardware"]["device"],"K8 snapshot")
    frozen = read(path/"sha256.json")
    for name in (*STATIC,"learn","worker"):
        f = "lt/"+name+".py"
        check(frozen[f]==digest(path/f),"source bytes "+f)
    source(path)
    check(digest(path/"configs/k8-ref.json")==PLAN,"snapshot configuration")
    for f in ("config.json","exit.json","request.json","result.json","hidden.jsonl.gz","layer14.pt"):
        check(ledger[f]["sha256"]==digest(d/f) and ledger[f]["size"]==(d/f).stat().st_size,"evidence "+f)
    check(read(d/"request.json")["config_sha256"]==ev["config"],"dispatch receipt")
    res = read(d/"result.json")
    check(res["complete"] and res["items"]==res["processed"]==384 and res["cache_hits"]==768
          and res["cache_writes"]==0 and res["weights"]==res["model_hash"]==WEIGHT
          and res["teacher_calls"]==1155 and res["blocks"]==list(BLOCKS) and res["modes"]==list(MODES)
          and res["shape"]==list(SHAPE),"activation accounting")
    state = torch.load(d/"layer14.pt",weights_only=True,map_location="cpu",mmap=True)
    h = state["hidden"]
    check(set(state)=={"version","modes","block","hidden"} and state["version"]==VERSION and
          state["modes"]==MODES and state["block"]==13 and h.dtype==torch.bfloat16 and
          tuple(h.shape)==SHAPE and signature(h)==res["tensor_sha256"],"layer14 data")
    return h,dict(**ev,files=ledger,tensor=res["tensor_sha256"])


def inputs():
    source(EXP)
    config = expected()
    p = ROOT/"runs"
    k4,k6,a2 = [p/n for n in config["parents"]]
    parents = []
    for d,label,stage in ((k4,"K4-wide-wide","eval"),(k6,"K6-cross","train"),(a2,"A2-wide","train")):
        c,ledger,ev = receipt(d,stage)
        check(ev["label"]==c["label"]==label and c["model_revision"]==rs.MODEL and
              c["dataset_revision"]==rs.DATA and ledger["result.json"]["sha256"]==digest(d/"result.json"),
              "parent identity "+label)
        parents.append(ev)
        if d!=a2:
            check(c["init"]==config["init"] and c["init_sha256"]==INIT,"A2 parent")
        if d==k6:
            check(c["core_context"]=="cross" and c["manifests"]=={str(MANIFEST):TUNE} and
                  c["fields"]==list(FIELDS) and ledger["inputs.jsonl.gz"]["sha256"]==
                  digest(d/"inputs.jsonl.gz"),"K6 parent")
    checkpoint = Path(config["init"])
    res = read(a2/"result.json")
    check(digest(checkpoint)==ledger[checkpoint.name]["sha256"]==INIT and res["complete"] and
          res["step"]==384 and res["model_hash"]==WEIGHT and res["training_routes"]=={"wide":3072}
          and c["arch"]=="m512","A2 checkpoint")
    state = torch.load(checkpoint,weights_only=False,map_location="cpu")
    weights = state["weights"]
    check(state["step"]==384 and state["stream"]==res["stream"] and state["arch"]=="m512" and
          list(weights)==["down.weight","down.bias","up.weight","up.bias"] and
          sum(x.numel() for x in weights.values())==3674112 and
          all(x.dtype==torch.float32 and torch.isfinite(x).all() for x in weights.values()),"A2 MLP")
    model = sha256()
    for key,t in weights.items():
        model.update(key.encode())
        model.update(bytes.fromhex(signature(t)))
    check(model.hexdigest()==WEIGHT and digest(MANIFEST)==TUNE and digest(fo.TOKENIZER)==rs.TOKENIZER,
          "frozen base")
    files = []
    rows,qs,info = load_manifest(MANIFEST,FIELDS,files,1)
    check(info["groups"]==info["objects"]==len(rows)==384 and len(qs)==1152 and
          all(r["role"]==r["support_role"]=="train" for r in rows) and
          {r["image_sha256"] for r in rows}.isdisjoint(r["support_sha256s"][0] for r in rows),
          "training cohort")
    with gzip.open(k6/"inputs.jsonl.gz") as stream:
        prior = [rs.parse(line) for line in stream]
    check(len(prior)==384,"K6 training coverage")
    return rows,prior,weights,dict(panel=info,parents=parents,weights=WEIGHT,files=files,plan=PLAN,
                                    source=STATIC,functions=FUNCTIONS,tokenizer=rs.TOKENIZER)


def masks(lengths,start,loc):
    """Construct B3 masks directly as BF16 words, including all right-padded positions."""
    end = start+64
    check(len(lengths)==3 and 0<start<end<min(lengths) and len(loc)==16 and
          loc==sorted(set(loc)) and 0<=loc[0]<=loc[-1]<64,"B3 anchors")
    n = max(lengths)
    causal = np.triu(np.full((n,n),0xff7f,dtype="<u2"),k=1)
    dense = np.tile(causal,(3,1,1,1))
    opened = dense.copy()
    # BF16 nearest to ln(4) is 1.3828125. Finite future exclusion differs from -inf.
    for b,length in enumerate(lengths):
        opened[b,0,end:length,start:end] = 0xff80
        opened[b,0,end:length,start+np.asarray(loc)] = 0x3fb1
    core = opened.copy()
    for j in set(range(64))-set(loc):
        core[:,:,start+j:end,start+j] = 0xff80
    return {name:sha256(x.tobytes()).hexdigest() for name,x in
            (("dense",dense),("core",core),("open",opened))}


def tokens(tok,q):
    image = "<|vision_start|><|image_pad|><|vision_end|>"
    text = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
            "Normal reference:\n"+image+"\nInspection image:\n"+image+"\n"+q["prompt"]+
            "<|im_end|>\n<|im_start|>assistant\n")
    ids = tok.encode(text,add_special_tokens=False).ids
    loc = [i for i,t in enumerate(ids) if t==151655]+[len(ids)]
    check(loc==fo.tokens(tok,q["prompt"],1),"template")
    return ids,loc


def word_table():
    key = "model.embed_tokens.weight"
    path = MODEL/read(MODEL/"model.safetensors.index.json")["weight_map"][key]
    lock = read(ROOT/"provenance/model.json")["files"][str(path)]
    check(digest(path)==lock[0],"embedding source")
    with safe_open(path,framework="pt",device="cpu") as handle:
        table = handle.get_tensor(key)
    check(table.dtype==torch.bfloat16 and table.shape==(152064,3584),"embedding shape")
    return table,lock[0]


def pack(tok,questions,slots,table,ref,adapter):
    out = dict(lengths=[],positions=[],embedded=[])
    for q in questions:
        ids,offsets = tokens(tok,q)
        a,b,_ = offsets
        spans = [[a,a+16],[b+15,b+15+len(adapter)]]
        check(out.setdefault("spans",spans)==spans,"inconsistent B3 spans")
        pos,n = fo.positions(offsets,slots,16)
        emb = torch.cat([table[ids[:a]],ref,table[ids[a+1:b]],adapter,table[ids[b+1:]]],dim=0)
        check(len(emb)==n,"assembled prompt")
        out["lengths"].append(n)
        out["positions"].append(pos)
        out["embedded"].append(signature(emb))
    return out


def slot(z,idx):
    return dict(idx=idx,sources=[[j] for j in idx],feature_sha256=signature(z[idx]),
                meta=dict(name="wide",hw=[16,16],k=len(idx)))


def linear(z,w):
    h = F.linear(z.float(),w["down.weight"],w["down.bias"])
    return (z.float()+F.linear(F.gelu(h),w["up.weight"],w["up.bias"])).bfloat16()


@torch.no_grad()
def rebuild(i,row,k6,tok,table,w):
    view,ref = row["view_id"],row["support_view_ids"][0]
    questions = [row["questions"][f] for f in FIELDS]
    ids = [q["question_id"] for q in questions]
    check(k6["view_id"]==view and k6["i"]==i and k6["qids"]==ids and
          k6["supports"]==[ref] and k6["route"]=="wide" and k6["k"]==16,"K6 training order")
    q,_,qh = src.load(view,row["image_sha256"])
    r,_,rh = src.load(ref,row["support_sha256s"][0])
    for data in (q,r):
        src._checked_data(data)
    z = q["z"]
    support = src.reference(r["z"])
    oldref,old = k6["slots"]
    extra = old["meta"]["core_context"]
    core,other = old["idx"],extra["keys"]
    full = sorted(core+other)
    check(oldref==support and len(core)==16 and len(other)==48 and
          all(x==sorted(set(x)) for x in (core,other,full)) and 0<=full[0]<=full[-1]<256
          and extra["mode"]=="cross" and extra["donor_sha256"]==signature(z[other]),"K6 donors")
    short,long = [support,slot(z,core)],[support,slot(z,full)]
    check(all(old[n]==short[-1][n] for n in ("idx","sources","feature_sha256")),"K6 query")
    # Recompute all subpatch matches. Tolerate only near-tied CPU/CUDA score boundaries.
    h = [F.normalize(data["h16"].float().view(1024,-1),dim=-1) for data in (q,r)]
    dist = (1-(h[0]@h[1].T).amax(1)).view(256,4).amax(1).numpy()
    ranked = np.argsort(-dist,kind="stable")
    stats = dict(view=view,support=ref,query_cache=qh,support_cache=rh)
    for name,idx in (("core",core),("full",full)):
        diff = sorted(set(ranked[:len(idx)].tolist())^set(idx))
        spread = float(np.ptp(dist[diff])) if diff else 0.
        check(spread<1e-5,"wide selection differs away from cutoff")
        stats["cpu_"+name+"_diff"] = len(diff)
        stats["cpu_"+name+"_spread"] = spread
    loc = [full.index(n) for n in core]
    pooled = r["z"][torch.tensor(support["sources"])].float().mean(1).bfloat16()
    a,b = linear(z[core],w),linear(z[full],w)
    small = pack(tok,questions,short,table,pooled,a)
    big = pack(tok,questions,long,table,pooled,b)
    check(small["lengths"]==k6["lengths"] and
          all(t+48==u for t,u in zip(small["lengths"],big["lengths"],strict=True)),"token lengths")
    start = big["spans"][-1][0]
    record = dict(view=view,group=row["group_id"],support=ref,qids=ids,short=short,long=long,
                  core_in_long=loc,short_pack=small,long_pack=big,replay=i==0,
                  masks=masks(big["lengths"],start,loc))
    stats.update(cpu_embedding_changed=int((a!=b[loc]).sum()),cpu_embedding_max=float((a.float()-b[loc].float()).abs().max()),
                 layout=src.signature(record),mask=src.signature(record["masks"]),
                 no_earlier_extra=sum(x==j for j,x in enumerate(loc)),start=start,
                 length_min=min(big["lengths"]),length_max=max(big["lengths"]))
    return record,stats


def check_record(record,expected):
    keys = {"embedding_max","embedding_changed","logits","blocks"}
    check(set(record)==set(expected)|keys,"record fields")
    diagnostics = {}
    for name,x in expected.items():
        v = record[name]
        if name in ("short_pack","long_pack"):
            check({**v,"embedded":x["embedded"]}==x and len(v["embedded"])==3
                  and all(src.valid_hash(h) for h in v["embedded"]),"B3 pack")
            diagnostics[name+"_cpu_matches"] = sum(a==b for a,b in zip(v["embedded"],x["embedded"]))
        else:
            check(v==x,"reference mismatch "+name)
    mx,n = record["embedding_max"],record["embedding_changed"]
    check(0<=mx<math.inf and type(n) is int and 0<=n<=16*3584 and (mx==0)==(n==0),"anchor roundoff")
    check(set(record["logits"])==set(MODES) and all(src.valid_hash(z) for z in record["logits"].values())
          and set(record["blocks"])==set(map(str,BLOCKS)),"missing mode, block or digest")
    return dict(**diagnostics,embedding_max=mx,embedding_changed=n,
                identical_logits=record["logits"]["open4"]==record["logits"]["core4"])


def diagnostic(h):
    check(h.shape==SHAPE[1:] and h.dtype==torch.bfloat16 and h.isfinite().all(),"layer14 tensor")
    x = h.double()
    length = x.square().sum(-1,keepdim=True).sqrt()
    check((length>0).all(),"zero hidden state")
    short,core,opened = (x/length).unbind()
    d = opened-core
    energy = lambda t: t.square().sum(-1).mean().item()
    e = d.square().sum(-1)
    common = energy(d.mean(1))
    return dict(effect=energy(d),length_drift=energy(core-short),common=common,
                spatial=energy(d-d.mean(1,keepdim=True)),question_spread=energy(d-d.mean(0,keepdim=True)),
                min=float(e.min()),max=float(e.max()),zero=int((e==0).sum())),e


def verify_block(info,loc,h=None):
    fields = {"effect","length_drift","common","spatial","question_spread","min","max","zero"}
    check(set(info)==fields|{"sha256"} and src.valid_hash(info["sha256"])
          and all(0<=info[k]<=4.00001 for k in fields-{"zero"}) and type(info["zero"]) is int
          and 0<=info["zero"]<=48 and info["min"]<=info["effect"]+1e-6
          and info["effect"]<=info["max"]+1e-6 and (info["min"]==0)==(info["zero"]>0)
          and info["question_spread"]<=info["effect"]+1e-7 and
          math.isclose(info["effect"],info["common"]+info["spatial"],rel_tol=1e-5,abs_tol=2e-9),
          "inconsistent hidden energy")
    stats = dict(max_error=None,questions_identical=None,no_access=None,no_access_max=None,
                 with_access=None,with_access_mean=None)
    if h is None:
        return stats
    check(signature(h)==info["sha256"],"stored hidden hash")
    truth,e = diagnostic(h)
    errors = []
    for f,v in truth.items():
        check(math.isclose(info[f],v,rel_tol=2e-5,abs_tol=2e-8),"layer14 "+f)
        errors.append(abs(info[f]-v))
    # With no preceding extra key, all earlier sites have the same allowed keys.
    unavailable = torch.tensor([j==k for j,k in enumerate(loc)])
    check(torch.equal(h[1,:,unavailable],h[2,:,unavailable]),"causally inaccessible extra keys")
    return dict(max_error=max(errors),questions_identical=torch.equal(h,h[:,0:1].expand_as(h)),
                no_access=int(unavailable.sum()),no_access_max=float(e[:,unavailable].max()) if unavailable.any() else None,
                with_access=int((~unavailable).sum()),
                with_access_mean=float(e[:,~unavailable].mean()) if (~unavailable).any() else None)


def summarize(records):
    result = []
    for block in BLOCKS:
        rows = [x for x in records if x["block"]==block]
        avg = {f:float(np.mean([r[f] for r in rows])) for f in
               ("effect","length_drift","common","spatial","question_spread")}
        check(len(rows)==384 and avg["effect"]>0,"empty block or no context signal")
        result.append(dict(block=block,n=len(rows),**avg,rms_effect=math.sqrt(avg["effect"]),
                           rms_drift=math.sqrt(avg["length_drift"]),
                           shared_fraction=avg["common"]/avg["effect"],
                           spatial_fraction=avg["spatial"]/avg["effect"],
                           zero=sum(r["zero"] for r in rows),
                           below_drift=sum(r["effect"]<=r["length_drift"] for r in rows),
                           max_spread=max(r["question_spread"] for r in rows)))
    return result


def run(d,out):
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.sched_getaffinity(0)<=set(range(28,32))
          and torch.get_num_threads()<=2 and not out.exists(),"restricted CPU and new output")
    h,run_info = registered(d) if d else (None,None)
    rows,prior,weights,meta = inputs()
    table,table_hash = word_table()
    tok = Tokenizer.from_file(str(fo.TOKENIZER))
    records = []
    if d:
        with gzip.open(d/"hidden.jsonl.gz") as stream:
            records = [rs.parse(line) for line in stream]
        check(len(records)==384,"activation count")
    grid,blocks = [],[]
    for i,row in enumerate(rows):
        rebuilt,stats = rebuild(i,row,prior[i],tok,table,weights)
        if d:
            current = records[i]
            stats.update(check_record(current,rebuilt))
            for block in BLOCKS:
                info = current["blocks"][str(block)]
                extra = verify_block(info,rebuilt["core_in_long"],h[i] if block==13 else None)
                blocks.append(dict(i=i,block=block,view=row["view_id"],**info,**extra))
        grid.append(dict(i=i,**stats))
        if (i+1)%64==0:
            print(i+1,"verified",flush=True)
    tables = dict(grid=grid)
    if d:
        tables.update(blocks=blocks,layers=summarize(blocks))
    meta.update(preflight=d is None,run=run_info,command=[sys.executable,*sys.argv],word_shard=table_hash,
                threads=torch.get_num_threads(),cpus=sorted(os.sched_getaffinity(0)),audit=digest(Path(__file__)),
                no_earlier_extra=sum(x["no_earlier_extra"] for x in grid),
                diff16=sum(x["cpu_core_diff"]>0 for x in grid),diff64=sum(x["cpu_full_diff"]>0 for x in grid),
                layout_sha256=src.signature([x["layout"] for x in grid]))
    save(out,tables,meta)
    print("passed",out,digest(out/"summary.json"),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    choose = cli.add_mutually_exclusive_group(required=True)
    choose.add_argument("--run",type=Path)
    choose.add_argument("--preflight",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    run(args.run,args.out)
