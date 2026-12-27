"""DINO74c. Keep early-wide queries, move offline computation to the bank."""
import sys
from contextlib import ExitStack
import numpy as np
import torch
from common import expired,OUT,parent_file,save
from contrast.score import P
from fastpixels import prepare,device_rgb
from reexpand.blend import Many
from reexpand.dense import head
from reexpand.exit_depth import collect
from reexpand.folds import data
from reexpand.gallery import arm
from reexpand.native_score import compressed
from reexpand.progressive import DEPTHS,MODES,Outputs,build,key,view
from reexpand.propose import Tap
from reexpand.stage import early_values
from reexpand.streamline import switch
from roles.data import load_rgb
from scorecard import parents,read,table
from smalltower.check_peaks import Several
from smalltower.encoder import Small
from smalltower.peaks import PeakBank
from smalltower.service import upload
from subpatch.online import grid

PATHS={"HL":switch(294,98),"HH":switch(294,294)}
BANKS=(*PATHS,"M392","F")


def name(gallery,link):
    return arm("HL",gallery)+"."+compressed(link)


def bank_images(refs,models,early):
    stages={c:models[k] for k,c in PATHS.items()}
    built,rank=build(stages,early,refs)
    out={k:built[c] for k,c in PATHS.items()}
    m=models["M392"]
    m.early.copy_(early)
    for k in ("M392","F"):
        items=[]
        for j,rgb in enumerate(refs):
            if k=="M392":
                m.exclude[j]=True
                x=upload(m,rgb)[0]
                m.exclude[j]=False
            else:
                x=dict(zip(DEPTHS,upload(models[k],rgb),strict=True))
            items.append({d:x[d].clone() for d in DEPTHS})
        out[k]={d:PeakBank(torch.stack([v[d] for v in items]),784) for d in DEPTHS}
    return out,rank


def evaluate(p,jobs,cfg,models,tap,probe):
    source,old,paired=jobs
    rows,h,rest,refs=data(cfg["pool"],p,cfg["fold"])
    items=rows+h+rest
    meta=dict(ids=[r["id"] for r in rows+h],rest=[r["id"] for r in rest],refs=[r["id"] for r in refs])
    assert read(source,p+".json")==meta
    assert read(old,p+".json")==read(paired,p+".json")==dict(meta,observed=meta["ids"]+meta["rest"])
    if probe:
        items=items[:22]
    n=len(items)
    model=head(cfg["fit"],p)
    tab=grid(784)
    support=[device_rgb(load_rgb(r)) for r in refs]
    banks,order=bank_images(support,models,early_values(tap,support))
    raw={k:[] for k in BANKS}
    with np.load(parent_file(source,p+".npz")) as f:
        ranks=np.argsort(-f["aligned"][:n],axis=1,kind="stable")
    for r,rank in zip(items,ranks,strict=True):
        expired()
        z,h3,actual=upload(models["HL"],device_rgb(load_rgb(r)))
        np.testing.assert_array_equal(actual.cpu().numpy(),rank)
        for k in BANKS:
            raw[k].append(view(z,h3,banks[k],tab))
    out={"support":order}
    with ExitStack() as stack:
        base=stack.enter_context(np.load(parent_file(old,p+".npz")))
        cross=stack.enter_context(np.load(parent_file(paired,p+".npz")))
        np.testing.assert_array_equal(base["support"],order)
        for k in BANKS:
            for t in MODES:
                values=collect([v[t] for v in raw[k]],56,model)
                for a,x in values.items():
                    if t==(11,) and a!="third":
                        np.testing.assert_array_equal(x,cross[arm("HL",k)+"."+a][:n])
                    if k=="HL":
                        np.testing.assert_array_equal(x,base[key(PATHS[k],t)+"."+a][:n])
                    out[name(k,t)+"."+a]=x
    np.savez_compressed(OUT/(p+".npz"),**out)
    save(p+".json",dict(meta,observed=[r["id"] for r in items]))
    print(p,n,flush=True)
    return dict(product=p,instances=n,banks=len(banks),readouts=len(MODES),anchors=n*(len(BANKS)+len(MODES)-1))


@torch.inference_mode()
def main():
    jobs=parents()[:3]
    cfg=read(jobs[0])
    assert read(jobs[1])["source"]==read(jobs[2])["jobs"][0]==jobs[0]
    assert not any(read(j)["probe"] for j in jobs)
    probe="probe" in sys.argv
    prepare(784)
    tower=Small(cfg["asset"])
    tap=Tap(tower,3)
    stages={k:Outputs(tower,c) for k,c in PATHS.items()}
    models={**stages,"M392":Many(tower),"F":Several(tower,784,DEPTHS)}
    by=[evaluate(p,jobs,cfg,models,tap,probe) for p in (P[:1] if probe else P)]
    table("by.csv",by)
    save("summary.json",dict(jobs=jobs,asset=cfg["asset"],fit=cfg["fit"],pool=cfg["pool"],fold=cfg["fold"],
        probe=probe,banks=BANKS,readouts=MODES,anchors=sum(r["anchors"] for r in by),
        peak_mib=torch.cuda.max_memory_allocated()/2**20,
        design="HL query, fixed shallow bank, full 8x3136 offline keys per depth. Taps at 10,11,12."))


if __name__=="__main__":
    main()
