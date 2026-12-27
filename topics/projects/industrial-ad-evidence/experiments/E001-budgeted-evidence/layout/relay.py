"""C08. Hold the per-query visual share fixed while varying who reads the ROI."""
import json
import torch
from common import OUT,expired,save,paired,parent_file,read_jsonl
from evidence.verify import groups
from engine import Engine
from layout.area_weight import weights,run
from roles.data import load_rgb
from scorecard import parents,read

MODES=("keepSuffix","keepVisual")
RULES=("normalized","shuffle","roi","placebo")


@torch.inference_mode()
def main():
    base=parents()[0]
    cfg=read(base,"design.json")
    p=cfg["product"]
    rows,h,g,ref=groups(p)
    prev=read_jsonl(parent_file(base,"predictions.jsonl"))
    old=read_jsonl(parent_file(cfg["source"],"predictions.jsonl"))
    paired(prev,rows+h)
    paired(old,rows+h)
    e=Engine()
    template=e.prepare(load_rgb(ref[0]),392)["visual"]
    save("design.json",dict(product=p,base=base,side=392,k=49,rules=RULES,modes=MODES,
                            template=ref[0]["id"],replacement="same four coordinates in first normal",
                            source=cfg["source"],regression="intact C07 roi.keep and G08 replace"))
    peak=0.
    with (OUT/"predictions.jsonl").open("x") as f:
        for j,r in enumerate(rows+h):
            expired()
            q=e.prepare(load_rgb(r),392)
            z=prev[j]
            ix=z["indices"]
            hot=z["hot"]
            w=weights(ix,hot,r["id"])
            alt=q["visual"].clone()
            alt[hot]=template[hot]
            control,err=run(e,q,ix,w["roi"],"keep")
            assert z["score"]["roi.keep"]==control
            res={};errors={"control":err}
            for phase,mem in (("intact",q["visual"]),("replace",alt)):
                for mode in MODES+(() if phase=="intact" else ("keep",)):
                    for rule in (RULES if phase=="intact" else ("roi","placebo")):
                        key=f"{phase}.{rule}.{mode}"
                        res[key],errors[key]=run(e,q,ix,w[rule],mode,mem)
            res["replace.zero"],_=run(e,q,ix,w["zero"],"all",alt)
            assert res["replace.zero"]["native"]==old[j]["scores"]["replace"]
            peak=max(peak,max(errors.values()))
            log=dict(product=p,id=r["id"],role=r["role"],score=res,error=errors)
            f.write(json.dumps(log,allow_nan=False)+"\n")
            f.flush()
            if j%10==0:
                print(p,j,len(prev),peak)
    save("summary.json",dict(product=p,base=base,n=len(prev),peak_log_error=peak,
                             peak_mib=torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    main()
