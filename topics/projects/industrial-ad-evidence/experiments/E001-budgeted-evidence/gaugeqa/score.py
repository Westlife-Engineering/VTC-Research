"""PY01. Paired evidence about target and gauge, never pooling image replicates as new items."""
import re

import numpy as np

from common import parent_file, read_jsonl, save, sha
from gaugeqa.read import ARMS, MODES, cells, frame, prompt
from scorecard import parents, read, table


def parse(a):
    match = re.fullmatch(r"(yes|no)\.?",a["raw"].strip().lower())
    if a["stop"]!="eos" or not match:
        return -1
    return int(match[1]=="yes")


def outcomes(answers, margins):
    # [triplets, target widths, bar widths, questions]
    n = len(answers)
    assert answers.shape==margins.shape==(n,3,2,2)
    truth = np.array([[0,0],[1,0],[1,1]])
    right = answers==np.stack([truth,1-truth],axis=-1)
    double = right.all(-1)
    change = double[:,1,:].all(-1)
    constant = double[:,[0,2],:].all(-1)
    adjacent = np.stack([double[:,j,j]&double[:,j+1,j] for j in range(2)],axis=1)
    d = margins[...,0]-margins[...,1]
    gauge = d[:,:,0]-d[:,:,1]
    image = np.stack([d[:,j+1,j]-d[:,j,j] for j in range(2)],axis=1)
    return dict(right=right,dual=double,switch_bar=change,stay_bar=constant,switch_image=adjacent,
                all_six=double.all((1,2)),bar_rank=gauge>0,image_rank=image>0,
                mid_rank=gauge[:,1]>0,joint_rank=(gauge[:,1]>0)&(image>0).all(1),
                bar_diff=gauge,image_diff=image)


def main():
    ids = parents()
    info = read(ids[1])
    assert info["panel"]==ids[0] and info["prompts"]=={m:prompt(m) for m in MODES}
    gs = read_jsonl(parent_file(ids[0],"panel.jsonl"))
    rows = read_jsonl(parent_file(ids[1],"read.jsonl"))
    methods = info["methods"]
    assert list(ARMS)==methods
    n = len(gs)
    products = np.array([g["category"] for g in gs])
    data = {(m,a):[] for m in MODES for a in methods}
    for (cell,r),row in zip(cells(ids[0]),rows,strict=True):
        assert cell==row["cell"] and cell["larger"]==(cell["i"]>cell["j"])
        im = frame(r,cell["turn"],cell["bar"],cell["mode"])
        assert row["rgb"]==sha(im.tobytes())
        for a in methods:
            arm = row["arms"][a]
            assert arm["templates"]==row["arms"]["full"]["templates"]
            assert arm["selected"]==([i for i in range(196) if i//14%2==i%2==0] if a=="mean" else list(range(196)))
            answers = arm["answers"]
            assert len(answers)==2
            data[cell["mode"],a].append([(parse(x),x["scores"][0]-x["scores"][1]) for x in answers])
    summary, quality, ranking, change = [],[],[],[]
    for group in ["all",*sorted(set(products))]:
        ix = np.ones(n,dtype=bool) if group=="all" else products==group
        for mode in MODES:
            scores = {}
            for a in methods:
                z = np.array(data[mode,a]).reshape(n,3,2,2,2)[ix]
                assert np.isfinite(z).all()
                pred = z[...,0]
                s = scores[a] = outcomes(pred,z[...,1])
                meta = dict(product=group,mode=mode,method=a,groups=len(z))
                q = dict(**meta,questions=pred.size,valid=int((pred>=0).sum()),yes_long=int((pred[...,0]==1).sum()),
                         yes_short=int((pred[...,1]==1).sum()),**{k:int(s[k].sum()) for k in
                            ("right","dual","switch_bar","stay_bar","switch_image","all_six")})
                r = dict(**meta,**{k:int(s[k].sum()) for k in ("bar_rank","mid_rank","image_rank","joint_rank")})
                for label in ("image","bar"):
                    d = s[label+"_diff"]
                    r[label+"_ties"] = int((d==0).sum())
                    r[label+"_avg"] = round(float(d.mean()),5)
                quality.append(q)
                ranking.append(r)
                if group=="all":
                    summary.append({**q,**r})
            if group=="all":
                for a in methods[1:]:
                    for k,base in scores["full"].items():
                        if k.endswith("_diff"):
                            continue
                        now = scores[a][k]
                        change.append(dict(mode=mode,method=a,metric=k,n=base.size,full=int(base.sum()),
                                    current=int(now.sum()),won=int((~base & now).sum()),lost=int((base & ~now).sum())))
    table("quality.csv",quality)
    table("ranks.csv",ranking)
    table("changes.csv",change)
    save("summary.json",dict(inputs=ids,all=summary,repairs=sum(bool(r["repair"]) for r in rows),
             checks=len(info["checks"]),matches=sum(q["top_match"] for q in info["checks"]),
             max_diff=max(q["diff"] for q in info["checks"])))


if __name__=="__main__":
    main()
