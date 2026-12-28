"""Z7 CPU diagnostics. Require a sealed train-only template before any Z6/dev access."""
import argparse
from collections import defaultdict
import csv
import os
from pathlib import Path
import sys

import numpy as np
import torch

from . import context_field as field, context_probe as z6
from .control_score import read,digest
from .locks import ROOT
from .score_io import check

Z6=ROOT/"scores/context-probe-9f5418d6-6b20-447f-9b41-3ed9b111764b"
Z6SHA="0308399e1bbcca4ebc1dffe2d40afa8ad8f635f721cba31bb559c9e82bc0e4c4"


def sealed(file,checksum):
    check(file.name=="x.pt" and digest(file)==checksum,"wrong field file")
    summary=read(file.parent/"summary.json")
    check(summary["outputs"]=={"x.pt":checksum} and summary["plan"]==field.PLAN and
          summary["selected"]==field.SELECTED_SHA and summary["manifest"]==field.SHA
          and summary["run"] and len(summary["inputs"])==120 and len(summary["stability"])==96,
          "unsealed support set")
    item=torch.load(file,map_location="cpu",weights_only=True)
    check(item["manifest"]==field.SHA and item["selected"]==field.SELECTED_SHA,"panel mismatch")
    templates=item["template"]
    check(len(templates)==24 and set(templates)=={r["product"] for r in summary["inputs"]},"coverage")
    for product,x in templates.items():
        check(x.shape==(256,3584) and x.dtype==torch.float32 and x.isfinite().all() and
              field.signature(x)==summary["tensors"][product] and
              list(map(list,field.halves(templates,product)))==summary["halves"][product],"template drift")
    return templates,summary


def baseline():
    check(digest(Z6/"summary.json")==Z6SHA,"Z6 provenance")
    summary=read(Z6/"summary.json")
    for f in ("geometry.csv","by_view.csv"):
        check(digest(Z6/f)==summary["outputs"][f],"Z6 artifact drift")
    check(digest(Path(z6.__file__))==summary["source"]["context_probe"],"Z6 code drift")
    with (Z6/"by_view.csv").open() as stream:
        points={(t["view"],t["mode"],t["scope"]):t for t in csv.DictReader(stream)}
    with (Z6/"geometry.csv").open() as stream:
        checks={t["view"]:t for t in csv.DictReader(stream)}
    check(len(points)==384*2*9 and len(checks)==384,"Z6 coverage")
    return points,checks


def edits(tile,template,edit):
    """Only these two tensors and the mode are exposed to the editing boundary."""
    original=field.signature(tile),field.signature(template)
    results={mode:edit(tile,template,mode) for mode in z6.MODES}
    check(original==(field.signature(tile),field.signature(template)) and
          torch.equal(tile,results["identity"]),"mutation or identity")
    t,n=z6.vectors(tile)
    expected=torch.nn.functional.normalize(t+template.double(),dim=-1)
    check(torch.equal((n[:,None]*expected).float().bfloat16(),results["aligned"]),"aligned oracle")
    return results


def case(row,fold,idx,tile,ref,whole,variants):
    base=z6.vectors(tile)
    target=z6.vectors(whole)
    support=z6.vectors(ref)[0]
    aligned_angle=z6.angle((z6.vectors(variants["aligned"])[0]*base[0]).sum(-1))
    heads={k:z6.load_head(z6.TRAIN/"coordinate_heads.npz",z6.PACKAGE,fold=f)
           for k,f in (("held",fold),("all",None))}
    truth={k:z6.decode(whole,h) for k,h in heads.items()}
    for mode,z in {**variants,"whole":whole}.items():
        check(z.shape==tile.shape and z.dtype==torch.bfloat16,"output type")
        obs=z6.distance(z,base,target,support,aligned_angle)
        for name,head in heads.items():
            obs.update({name+"_"+k:v for k,v in z6.coords(z6.decode(z,head),truth[name]).items()})
        check(all(np.isfinite(v).all() for v in obs.values()),"nonfinite measurement")
        for scope,use in (("TW64",idx),("grid256",slice(None))):
            yield dict(group=row["group_id"],product=row["category"],state=row["visibility"],fold=fold,
                       view=row["view_id"],reference=row["support_view_ids"][0],scope=scope,mode=mode,
                       signature=field.signature(z[use]),**{k:float(v[use].mean()) for k,v in obs.items()},
                       max_norm_error=float(obs["norm_error"][use].max()),
                       max_angle_mismatch=float(obs["angle_mismatch"][use].max()))


def verify(t,old):
    check(all(t[k]==old[k] for k in ("group","view","reference","panel","product","state","scope","mode"))
          and int(old["fold"])==t["fold"],"image or panel drift")
    if t["mode"] in ("identity","whole"):
        check(t["signature"]==old["signature"],"endpoint mismatch")
        keys=list(t)[list(t).index("signature")+1:]
        # Dose mismatch compares against the active aligned arm, which differs in Z7.
        check(all(abs(t[k]-float(old[k]))<1e-10 for k in keys if "angle_mismatch" not in k),
              "Z6 metric drift")


@torch.no_grad()
def collect(templates,inputs,edit):
    old,checks=baseline()
    rows,cache,refs,folds,locks,meta=z6.registered()
    check(set(templates)==set(folds),"missing product")
    forbidden={x["group"] for x in inputs}
    blocked={x["sha256"] for x in inputs}
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        check(not forbidden.intersection((r["group_id"],r["support_group_ids"][0])) and
              not blocked.intersection((r["image_sha256"],r["support_sha256s"][0])),"input collision")
        groups[r["support_view_ids"][0]].append((i,r))
    points=[]
    for sid,members in groups.items():
        support=dict(view_id=sid,image_sha256=members[0][1]["support_sha256s"][0])
        rw=z6.replay.features(support,"whole",refs[sid])["z"]
        for i,r in members:
            vid,product=r["view_id"],r["category"]
            idx,sig,_=locks["query"][vid,"wide"]
            t=z6.replay.features(r,"tile",cache[vid])["z"]
            check(field.signature(t[idx])==sig and str(idx)==checks[vid]["idx"],"TW selection")
            variants=edits(t,templates[product],edit)
            w=z6.replay.features(r,"whole",cache[vid])["z"]
            for v in case(r,folds[product],idx,t,rw,w,variants):
                v=dict(panel="dev1" if i<192 else "dev2",**v)
                verify(v,old[vid,v["mode"],v["scope"]])
                points.append(v)
    return points,old,meta


def cross(points,old,draws,seed):
    """Z7 minus Z6, same view and same mode, allowing their doses to differ."""
    keys=("cos_whole","cos_ref","advantage","relative_error","edit_degrees","held_G_quad",
          "held_L_quad","held_prefer_G","held_whole_mse","held_G_mse","held_L_mse")
    for scope in ("TW64","grid256"):
        for mode in z6.MODES[1:]:
            selected=[t for t in points if t["scope"]==scope and t["mode"]==mode]
            for subset in ("all","dev1","dev2","normal","visible","invisible"):
                data=[t for t in selected if subset in ("all",t["panel"],t["state"])]
                products=np.array([t["product"] for t in data])
                a=np.asarray([[float(old[t["view"],mode,scope][k]) for k in keys] for t in data])
                b=np.asarray([[t[k] for k in keys] for t in data])
                d=b-a
                cats=np.array([d[products==p].mean(0) for p in np.unique(products)])
                lo,hi=np.percentile(z6.bootstrap(d,products,draws,seed),[2.5,97.5],axis=0)
                for k,name in enumerate(keys):
                    yield dict(scope=scope,mode=mode,subset=subset,n=len(data),products=len(cats),metric=name,
                              z6=a[:,k].mean(),z7=b[:,k].mean(),delta=d[:,k].mean(),low=lo[k],high=hi[k],
                              up=int((d[:,k]>0).sum()),down=int((d[:,k]<0).sum()),
                              products_up=int((cats[:,k]>0).sum()),products_down=int((cats[:,k]<0).sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file",type=Path,required=True)
    parser.add_argument("--sha256",required=True)
    parser.add_argument("--operator",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261228)
    parser.add_argument("--bootstrap",type=int,default=2000)
    a=parser.parse_args()
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="" and a.out.resolve().parent==ROOT/"scores"
          and a.out.name.startswith("context-field-") and not a.out.exists() and a.bootstrap>0,"CPU and new output")
    from . import context_template as implementation
    operator=Path(implementation.__file__)
    check(digest(operator)==a.operator and tuple(implementation.MODES)==z6.MODES,"edit version")
    templates,summary=sealed(a.file,a.sha256)
    data,old,meta=collect(templates,summary["inputs"],implementation.edit)
    effects,products=z6.tables(data,a.bootstrap,a.seed)
    comparisons=list(cross(data,old,a.bootstrap,a.seed))
    check(digest(operator)==a.operator and digest(a.file)==a.sha256,"input version changed")
    meta.update(plan=field.PLAN,groups=384,seed=a.seed,bootstrap=a.bootstrap,command=sys.argv,cluster="category",
                code=digest(Path(__file__)),operator=a.operator,field_source=digest(Path(field.__file__)),
                template=a.sha256,training_summary=digest(a.file.parent/"summary.json"),z6=Z6SHA,
                z6_plan=z6.PLAN,threads=torch.get_num_threads())
    z6.z2.px.save(a.out,dict(by_view=data,by_product=products,effects=effects,versus_z6=comparisons),meta)
    print(a.out,digest(a.out/"summary.json"))


if __name__=="__main__":
    main()
