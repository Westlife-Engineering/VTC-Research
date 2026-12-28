"""A13d. Run the equal-weight midpoint of two K16 specialists in both K16 deployments."""
import argparse
import os
from pathlib import Path

import torch

from . import learn, specialist_routes as sr, specialist_train as st, tune_exchange as tx
from .dispatch import EXP, new
from .host import Adapter
from .locks import digest
from .score_io import check

SPEC = "a13-blend"
PLAN = "47c840638bf1f882641c734e1224418d8ca474757f5af96f81ef3e0a54f5dbe9"
RECEIPT = "568a0bac38321ca97375d56e0eb18fabc7fde76cb19e42ed9894c29af7b67a33"
COMMON = dict(action="eval", deterministic=True, require_cache=True, fields=list(sr.FIELDS),
              k=16, micro_eval=4, panels=list(sr.nr.PANELS), routes=list(st.ROUTES),
              specialist_blend="A13d", blend_plan=PLAN)


def label(arch,mode):
    check(arch in st.ARCHES and mode in st.RATES, "unknown A13d pair")
    return f"A13d-{arch}-{mode}"


def midpoint(a,b):
    check(a and list(a)==list(b), "unaligned parameter names")
    weights = {}
    for name,x in a.items():
        y = b[name]
        check(x.device.type==y.device.type=="cpu" and x.shape==y.shape and
              x.dtype==y.dtype==torch.float32, "shape, device or precision "+name)
        # The arithmetic mean is formed before casting back, including all affine biases.
        t=((x.double()+y.double())*.5).float()
        check(torch.isfinite(t).all(), "nonfinite midpoint")
        weights[name]=t
    return weights


def locked(arch,mode):
    label(arch,mode)
    check(digest(EXP/"records/SPECIALIST-BLEND.md")==PLAN and
          digest(EXP/"records/SPECIALIST-EVAL.md")==st.PLAN_SHA and
          digest(st.TRAIN_DIR/"summary.json")==RECEIPT, "A13d or parent receipt drift")
    marks=st.accepted()
    p={r:marks[arch,r,mode,192] for r in st.ROUTES}
    check(p["wide"]["weights"]!=p["div"]["weights"] and p["wide"]["run"]!=p["div"]["run"] and
          marks[arch,"wide","start",0]==marks[arch,"div","start",0], "A13d parents")
    for r,x in p.items():
        path=Path(x["init"])
        check(path.resolve()==path==st.RUNS/x["run"]/"step-00192.pt" and
              x["owner"]==f"A13-{arch}-{r}-{mode}" and digest(path)==x["sha256"],
              "unapproved A13d checkpoint")
        receipt=st.read(st.REGISTER/(x["run"]+".json"))
        check(receipt["status"]=="passed" and receipt["label"]==x["owner"], "unregistered specialist")
    return p


@torch.no_grad()
def build(arch,mode):
    parents=locked(arch,mode)
    with torch.random.fork_rng(devices=[]):
        model=Adapter(arch).cpu().eval().requires_grad_(False)
    arms={}
    for r,ref in parents.items():
        state=torch.load(ref["init"], map_location="cpu", weights_only=False)
        check(state["arch"]==arch and state["step"]==192, "A13d endpoint mismatch")
        arms[r]=state["weights"]
        model.load_state_dict(arms[r],strict=True)
        check(learn.model_hash(model)==ref["weights"], "ingredient hash mismatch")
    model.load_state_dict(midpoint(arms["wide"],arms["div"]), strict=True)
    h=learn.model_hash(model)
    check(h not in {x["weights"] for x in parents.values()}, "collapsed midpoint")
    return model,dict(weights=h,arch=arch,mode=mode,step=192,training=RECEIPT,**parents)


def job(arch,mode,info):
    p=info["wide"]
    return dict(label=label(arch,mode),arch=arch,mode=mode,adapter=f"a13d_{arch}_{mode}",
                init=p["init"],init_sha256=p["sha256"],blend=info,
                parents=[info[r]["run"] for r in st.ROUTES])


def spec():
    jobs=[job(a,m,build(a,m)[1]) for a in st.ARCHES for m in st.RATES]
    check(len({j["blend"]["weights"] for j in jobs})==4, "duplicate A13d model")
    return dict(batch="A13d.dev",reserve_gib=8,common=COMMON,jobs=jobs)


def validate(c):
    a,m=c["arch"],c["mode"]
    model,info=build(a,m)
    expected=dict(st.COMMON,**COMMON,**job(a,m,info),seed=42,manifests=sr.MANIFESTS)
    st.exact(c,expected)
    check(all(digest(Path(f))==sha for f,sha in sr.MANIFESTS.items()),"different development panel")
    return model,info


@torch.no_grad()
def evaluate(host,rows,c,out,start):
    check(len(rows)==384 and all(r["role"]=="design" and r["support_role"]=="bank" for r in rows),
          "A13d is development only")
    model,info=validate(c)
    result=tx.replay(host,rows,c,out,start,model.to(host.device),info["weights"])
    check(result["processed"]==384 and result["complete"] and host.writes==0 and host.hits==768,
          "incomplete or uncached A13d deployment")
    return dict(result,blend=info)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write-configs",action="store_true")
    args=cli.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="", "CPU only")
    cfg=spec()
    for j in cfg["jobs"]:
        c=dict(st.COMMON,**cfg["common"],**j,seed=42,manifests=sr.MANIFESTS,
               soft_limit=1580,commit="check",source_hash="check",source_dir=str(EXP))
        _,info=validate(c)
        print(j["label"],info["weights"])
    if args.write_configs:
        file=EXP/"configs"/(SPEC+".json")
        new(file,cfg)
        print(file,digest(file))


if __name__=="__main__":
    main()
