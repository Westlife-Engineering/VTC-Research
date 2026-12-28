"""V7d. Train-only fixed means for V6 v_peak map projections. No decoder or GPU."""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys

import torch
import torch.nn.functional as F

from .locks import ROOT, digest, disk, REVISION, REAL
from .score_io import FIELDS, check, load_manifest

OUT = ROOT/"scores/v7d-mean"
LOCK = "0936069ecf29cb9f0b8ec594190ee9fa37b1f17e17c2a8f05ace642d845ea429"
V3 = "20261228T042332Z-gpu41-1e5ddc72844c48b4946a8f99efc511d5"
SOURCES = {
    "manifests/tune.jsonl":"05c72685647a7a05b99b97b0e51de083bfb8ef204669fca346fa280e1f5b447d",
    f"runs/{V3}/inputs.jsonl.gz":"e02b7a8461018e50062b62ae4aba49c67f96e3c1d33762794b63843bb9e9f3ba",
    f"runs/{V3}/evidence.json":"ef392acef692d46f78e57a6d837e76c146804bedd91363a87e5898e91906d47a",
    "runs/20261228T073553Z-gpu41-74c49b0cf2784b1d982c0907ef21301b/step-00192.pt":
        "1776662cb78a9335e9569abd7ee6eaee49accf3b0a2c35ec6d465daf346d7c9b",
    "runs/20261228T073554Z-gpu41-6723ca1012e04373bde0bec8031d266c/step-00192.pt":
        "9da12651bf44e946c190135fae0a4eef231c839442e8cb5f921c0bf4bb226219",
}
KK,KD = [p for p in SOURCES if p.endswith(".pt")]
STREAM = "c2300faa5c2f16bea01944685bc73d2abb4e2dd4b281998e9171b0a2bdf6a63c"


def verify_sources():
    for name,h in SOURCES.items():
        check(digest(ROOT/name)==h,"source changed: "+name)


def _read(name):
    path = OUT/"summary.json"
    check(digest(path)==LOCK, "V7d summary")
    meta = json.loads(path.read_bytes())
    check(meta["sources"]==SOURCES and meta["kk"]==KK and meta["kd"]==KD and
          meta["tokens"]==384*64, "V7d sources")
    verify_sources()
    check(digest(OUT/name)==meta["outputs"][name],"V7d tensor digest")
    x = torch.load(OUT/name,map_location="cpu",weights_only=True)
    check(x.dtype==torch.float32 and x.shape==(3584,) and torch.isfinite(x).all(), "V7d vector")
    s = meta["s"]
    check(type(s) is float and math.isfinite(s) and s>0, "V7d scale")
    return x,s


def load():
    """Equal-token mean of KD minus KK, and global KD / KK RMS norm."""
    return _read("mean.pt")


def load_target():
    """Equal-token mean of KD."""
    return _read("target.pt")[0]


def project(x,w):
    hidden = F.gelu(F.linear(x,w["down.weight"],w["down.bias"]))
    return F.linear(hidden,w["up.weight"],w["up.bias"])


def moments(pairs):
    sums = torch.zeros(2,3584,dtype=torch.float64)
    energy = torch.zeros(2,dtype=torch.float64)
    n = 0
    for kk,kd in pairs:
        check(kk.shape==kd.shape==(64,3584),"map shape")
        both = torch.stack((kk,kd)).double()
        sums += both.sum(1)
        energy += both.square().sum((1,2))
        n += len(kk)
    check(n and torch.isfinite(sums).all() and (energy>0).all() and torch.isfinite(energy).all(),
          "invalid map projections")
    src,target = sums/n
    return (target-src).float(),target.float(),math.sqrt(float(energy[1]/energy[0])),n


def replay():
    from .host import slot_info
    from .learn import inputs
    from .routes import Routes
    from .routes_map_extract import load as cache
    from .tune_extension import shuffle
    rows,_,panel = load_manifest(ROOT/"manifests/tune.jsonl",FIELDS[:3],[])
    check(panel["role"]=="train" and panel["groups"]==panel["views"]==384
          and all(r["support_role"]=="train" for r in rows), "train-only tune")
    order = shuffle(1536,1536)
    check(sorted(order)==list(range(1536)), "mixed order")
    observed = {}
    with gzip.open(ROOT/"runs"/V3/"inputs.jsonl.gz","rt") as f:
        for j,(i,line) in enumerate(zip(order,f,strict=True)):
            if i>=384:
                continue
            x,row = json.loads(line),rows[i]
            expected = dict(i=j,step=j//8,epoch=0,view_id=row["view_id"],route="quad",k=64,
                            supports=row["support_view_ids"],qids=[row["questions"][k]["question_id"]
                            for k in FIELDS[:3]])
            check(expected.items()<=x.items(), "mixed record identity")
            observed[i] = x["slots"]
    profiles,details = [],[]
    for i,row in enumerate(rows):
        q,qid,qsha = cache(row["view_id"],row["image_sha256"])
        r,rid,rsha = cache(row["support_view_ids"][0],row["support_sha256s"][0])
        slots = inputs(Routes(q,[r]),"quad",64,dict(action="eval",ref_k=[16],feature="v_peak"))
        ref,slot = json.loads(json.dumps(slot_info(slots)))
        old_ref,old = observed[i]
        check(old_ref==ref and all(old[k]==slot[k] for k in ("idx","sources","feature_sha256"))
              and all(old["meta"][k]==slot["meta"][k] for k in ("peaks","children","name","evidence")),
              "V3 selection or feature drift")
        gpu = torch.tensor(old["meta"]["selected_wide"])
        m = slots[1]["extra"][:,:8].contiguous()
        error = (m[:,0]-gpu).abs().max().item()
        check(m.shape==(64,8) and m.dtype==torch.float32 and error<1e-5,"map input mismatch")
        profiles.append(m)
        details.append(dict(i=i,query=qid,support=rid,query_sha=qsha,support_sha=rsha,
                            extra_match=slot["extra_sha256"]==old["extra_sha256"],error=error))
    return torch.stack(profiles),details


def compute():
    from .records import read
    weights = []
    for key in (KK,KD):
        path = ROOT/key
        cfg = read(path.parent/"config.json")
        arm = "KK" if key==KK else "KD"
        check(cfg["label"]=="V6-v_peak-"+arm and cfg["projection_decay"]==arm
              and cfg["parents"][0]==V3 and cfg["model_revision"]==REVISION
              and cfg["dataset_revision"]==REAL,"V6 training source")
        state = torch.load(path,map_location="cpu",weights_only=False)
        check(state["stream"]==STREAM and state["step"]==192 and state["arch"]=="m512+v_peak",
              "V6 endpoint")
        weights.append({k:state["weights"][k] for k in ("up.weight","up.bias","down.weight","down.bias")})
    x,details = replay()
    d,t,s,n = moments((project(m,weights[0]),project(m,weights[1])) for m in x)
    check(n==384*64,"token count")
    return d,t,s,x,details


@torch.inference_mode()
def main(write):
    check(__debug__ and socket.gethostname()=="gpu41" and os.environ["CUDA_VISIBLE_DEVICES"]==""
          and len(os.sched_getaffinity(0))<=2 and torch.get_num_threads()==1,"CPU only")
    verify_sources()
    disk(8<<20)
    d,t,s,x,details = compute()
    if write:
        from .records import new
        check(LOCK=="pending" and OUT.resolve()==OUT,"locked output")
        OUT.mkdir(exist_ok=True)
        check(all(p.name.endswith(".log") for p in OUT.iterdir()),"existing mean")
        for name,tensor in (("mean.pt",d),("target.pt",t),("profiles.pt",x)):
            with (OUT/name).open("xb") as f:
                torch.save(tensor,f)
        new(OUT/"cache.json",details)
        new(OUT/"summary.json",dict(sources=SOURCES,kk=KK,kd=KD,tokens=384*64,s=s,
            mean_norm=d.norm().item(),target_norm=t.norm().item(),
            extra_match=sum(v["extra_match"] for v in details),max_error=max(v["error"] for v in details),
            outputs={p.name:digest(p) for p in OUT.iterdir() if p.suffix in (".json",".pt")},
            command=sys.argv,cpus=sorted(os.sched_getaffinity(0)),host=socket.gethostname(),gpu_hours=0,
            torch=str(torch.__version__),python=sys.version,model=REVISION,dataset=REAL,
            builder_sha256=digest(__file__)))
    else:
        a,b = load()
        check(torch.equal(a,d) and b==s and torch.equal(t,load_target()),"rebuild mismatch")
        check(torch.equal(x,torch.load(OUT/"profiles.pt",weights_only=True,map_location="cpu"))
              and details==json.loads((OUT/"cache.json").read_bytes()),"replay mismatch")
    print(digest(OUT/"summary.json"),d.norm().item(),t.norm().item(),s)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    main(parser.parse_args().write)
