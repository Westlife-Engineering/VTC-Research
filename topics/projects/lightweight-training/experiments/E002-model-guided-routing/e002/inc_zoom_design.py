"""Z1 pre-check: can the proposed physical window reach the failure cases?"""
import argparse
import json
from pathlib import Path
import numpy as np
from .cohort import Sample
from .config import digest
from .inc_account import table
from .inc_amplify_check import mask_mass
from .inc_label_stats import load, MENU, MODELS
from .inc_strength import checked
from .runlog import write_json


def design(order):
    assert len(set(order))==len(order)==24 and 0<=min(order)<=max(order)<576
    y,x = divmod(order[0],24)
    i,j = [min(12,max(0,k-6)) for k in (y,x)]
    area = [24*(i+a)+j+b for a in range(12) for b in range(12)]
    keep = sorted(set(area)&set(order))
    return dict(top=i,left=j,peak=order[0],clamped=int(y-6!=i or x-6!=j),
                n_window=len(keep),singleton=int(len(keep)==1)),area,keep


def run(root,out):
    sample = Sample(root/"dataset")
    data,items,by,hashes = load(root)
    src = checked(root/"summary/partition-design","routes.jsonl",hashes)
    q = {z["view_id"]:z for z in map(json.loads,src.open())}
    assert set(q)==set(sample.items) and len(q)==720
    result = []
    for p in sample.pairs:
        pid = p["pair_id"]
        for key,it in sample.sides(p):
            role = key[0].upper()
            view = it["view_id"]
            item = sample.items[view]
            if item.get("mask"):
                assert digest(sample.data/item["mask"])==item["mask_sha256"]
            mass = mask_mass(sample,item)
            order = q[view]["meta"]["h24_order"]
            info,window,changed = design(order)
            n = (mass[changed]>0).sum(1)
            flags = {}
            for model in MODELS:
                for k in ("correct","rank1"):
                    flags[model+"_"+k] = min(int(data[model,"SS",m,pid,role][k]) for m in MENU)
            frac = lambda ix:float(mass[ix].sum()/mass.sum()) if mass.sum()>0 else None
            result.append(dict(**items[pid],role=role,view_id=view,**info,**flags,
                            hit=int((n>0).any()),mixed=int(((n>0)&(n<4)).any()),
                            mixed_cells=int(((n>0)&(n<4)).sum()),touched=int((n>0).sum()),
                            window_fraction=frac(window),selected=frac(order),updated=frac(changed),
                            cut=int(0<mass[window].sum()<mass.sum())))
    report = []
    for key,group in (("all",result),("N",[z for z in result if z["role"]=="N"]),
                      ("V",[z for z in result if z["role"]=="V"])):
        groups = {"all":group}
        if key=="V":
            for code,fn in (("tiny",lambda x:x["bin"]=="tiny"),
                            ("larger",lambda x:x["bin"]=="larger"),
                            ("miss",lambda x:not x["qwen_correct"]),
                            ("ad_only",lambda x:x["ad_correct"] and not x["qwen_correct"]),
                            ("rank_miss",lambda x:not x["qwen_rank1"])):
                groups[code] = [z for z in group if fn(z)]
        for name,g in groups.items():
            report.append(dict(role=key,subset=name,n=len(g),
                   **{k:sum(z[k] for z in g) for k in ("hit","mixed","touched","mixed_cells","singleton","cut",
                                                            "clamped","ad_correct","qwen_correct")},
                   n_window=np.mean([z["n_window"] for z in g]),
                   **{k:np.mean([z[k] for z in g]) if key=="V" else None
                      for k in ("window_fraction","selected","updated")}))
    assert len(result)==720
    out.mkdir()
    table(out/"main.csv",report)
    table(out/"cases.csv",result)
    write_json(out/"audit.json",dict(code=digest(__file__),manifest=sample.manifest_sha256,inputs=hashes,
                 sha={f.name:digest(f) for f in out.glob("*.csv")}))
    for z in report:
        print(z["role"],z["subset"],*[z[k] for k in ("n","hit","mixed","cut","singleton","n_window","updated")])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    run(**vars(ap.parse_args()))
