"""RH01. Rank matched pairs and score every actual answer separately."""
from itertools import product
import re

import numpy as np

from common import parent_file, read_jsonl, save
from fixtureframe.panel import DIR, HALF, TASKS, answer, cohort, key, options, suite
from scorecard import parents, read, table


def parse(row,strict):
    regex = r"[AB]" if strict else r"[AB]\.?"
    if row["stop"]=="eos" and re.fullmatch(regex,row["raw"]):
        return "AB".index(row["raw"][0])
    return -1


def grouped(correct):
    """Require both orders, then both opposite rotations for each same candidate axis."""
    both = correct.all(-1)
    if both.shape[1]==1:
        return both
    assert both.shape[1]==4
    return both[:,:2] & both[:,2:]


def change(x,y):
    return dict(n=x.size,full=int(x.sum()),mean=int(y.sum()),lost=int((x&~y).sum()),gained=int((~x&y).sum()))


def collect(panel,armrows,text,task,strict):
    rotations = 1 if task=="screen" else 4
    shape = (len(panel),rotations,2)
    pred,truth = np.zeros(shape,int),np.zeros(shape,int)
    margin = np.zeros(shape,float)
    for i,u in enumerate(panel):
        a,d = u["axis"],u["d"]
        data = armrows[i] if armrows is not None else text[a+str(d)]
        for r,o in product(range(rotations),range(2)):
            z = data[key(task,r,o)]
            j = truth[i,r,o] = answer(d,a,r,o)
            pred[i,r,o] = parse(z,strict)
            margin[i,r,o] = z["scores"][j]-z["scores"][1-j]
    return pred,truth,margin


def cascade(panel,screen,text,task,strict):
    # Replay the text-only conversion with the model's own screen answer, including errors.
    out = np.full((len(panel),4,2),-1,int)
    for i,u in enumerate(panel):
        for r,o in product(range(4),range(2)):
            j = screen[i,0,o]
            if j!=-1:
                axis = u["axis"]
                d = options(axis,0,o)[j]
                out[i,r,o] = parse(text[axis+str(d)][key(task,r,o)],strict)
    return out


def checks(panel,run,src):
    h = read(run)
    assert h["inputs"][0]==src and h["n"]==len(panel) and h["cap"]==3 and h["ids"]==[32,33]
    prompts = suite()
    text = read(run,"text.json")
    assert set(text)=={k for k in prompts if len(k)>1}
    assert all(set(z)==set(prompts[k]) for k,z in text.items())
    rows = read_jsonl(parent_file(run,"read.jsonl"))
    for u,t in zip(panel,rows,strict=True):
        assert u["ticket"]==t["ticket"] and u["image"]==t["image"]
        for arm,ix in (("full",list(range(196))),("mean",list(range(196))[::2])):
            if arm=="mean":
                ix = [x for x in ix if x//14%2==0]
            z = t["arms"][arm]
            assert z["selected"]==ix and set(z["answers"])==set(prompts[u["axis"]])
    assert len({t["pixels"] for t in rows})==len(panel)
    return h,text,rows


def main():
    src,*runs = parents()
    assert read(src,"panel.json")==cohort() and read(src,"prompts.json")==suite()
    panel = read(src,"panel.json")
    quality,delta,rot,comp,control,rank,breakdown,meta = [],[],[],[],[],[],[],[]
    for run in runs:
        h,text,rows = checks(panel,run,src)
        model = h["model"]
        ck = h["checks"]
        assert len(ck)==12
        meta.append(dict(model=model,checks=len(ck),top_match=sum(c["top_match"] for c in ck),
                         native=sum(c["native"] for c in ck),max_ab=max(c["pair"] for c in ck),
                         repaired=sum(t["repair"] is not None for t in rows)))
        for strict in (False,True):
            header = dict(model=model,parser="bare" if strict else "period_ok")
            unique = [dict(axis=a,d=d) for a in HALF for d in HALF[a]]
            for task in TASKS:
                p,y,_ = collect(unique,None,text,task,strict)
                for i,u in enumerate(unique):
                    control.append(dict(**header,task=task,screen=DIR[u["d"]],valid=int((p[i]>=0).sum()),
                       hit=int((p[i]==y[i]).sum()),n=8,groups=int(grouped(p==y)[i].sum()),
                       both_orders="".join(str(int(b)) for b in (p[i]==y[i]).all(-1))))
            for group in ("all",*sorted({t["category"] for t in panel})):
                if strict and group!="all":
                    continue
                ix = [j for j,t in enumerate(panel) if group in ("all",t["category"])]
                g = [panel[j] for j in ix]
                pairs = np.array([[i for i,t in enumerate(g) if t["pair"]==v] for v in sorted({t["pair"] for t in g})])
                assert pairs.shape==(len(g)//2,2)
                comparisons = {}
                for arm in ("full","mean"):
                    info = dict(**header,group=group,arm=arm)
                    data = [rows[i]["arms"][arm]["answers"] for i in ix]
                    comparisons[arm] = {}
                    for task in ("screen",*TASKS):
                        p,y,s = collect(g,data,text,task,strict)
                        correct = p==y
                        if task=="screen":
                            screen = p
                            direct = correct
                        else:
                            gold,ty,_ = collect(g,None,text,task,strict)
                            assert np.array_equal(y,ty)
                            chain = cascade(g,screen,text,task,strict)
                            d,t = grouped(direct),grouped(gold==y)
                            eligible = d&t
                            joint = grouped(correct)
                            assert np.all((chain==y)[np.broadcast_to(d[:,:,None],y.shape)]==
                                          (gold==y)[np.broadcast_to(d[:,:,None],y.shape)])
                            comp.append(dict(**info,task=task,n=joint.size,direct=int(d.sum()*2),text=int(t.sum()),
                                both=int(eligible.sum()),joint_on_both=int((eligible&joint).sum()),
                                joint_elsewhere=int((~eligible&joint).sum()),cascade=int(grouped(chain==y).sum()),
                                cascade_hit=int((chain==y).sum())))
                        both = correct.all(-1)
                        groups = grouped(correct)
                        dual = groups[pairs].all(1)
                        comparisons[arm][task] = dict(answers=correct,both_orders=both,groups=groups,
                                                     paired_groups=dual,complete=correct.all((1,2)))
                        quality.append(dict(**info,task=task,n=p.size,valid=int((p!=-1).sum()),A=int((p==0).sum()),
                            hit=int(correct.sum()),both_orders=int(both.sum()),groups=int(groups.sum()),
                            group_n=groups.size,paired_groups=int(dual.sum()),pair_n=dual.size,
                            complete=int(correct.all((1,2)).sum()),images=len(g)))
                        if group!="all" or strict:
                            continue
                        assert (y[pairs].sum(1)==1).all()
                        sep = s[pairs].sum(1)
                        rank.append(dict(**info,task=task,comparisons=sep.size,positive=int((sep>0).sum()),
                            ties=int((sep==0).sum()),both_actual=int(correct[pairs].all(1).sum()),
                            positive_groups=int(grouped(sep>0).sum()),actual_groups=int(dual.sum()),
                            group_n=dual.size))
                        for r in range(p.shape[1]):
                            for o in range(2):
                                rot.append(dict(**info,task=task,rotation=DIR[r] if task!="screen" else "none",
                                    order=o,n=len(g),hit=int(correct[:,r,o].sum()),A=int((p[:,r,o]==0).sum())))
                full,mean = comparisons["full"],comparisons["mean"]
                for task,vs in full.items():
                    for stat,x in vs.items():
                        delta.append(dict(**header,group=group,task=task,stat=stat,**change(x,mean[task][stat])))
                stable = full["screen"]["groups"] & mean["screen"]["groups"]
                for task in TASKS:
                    gold,ty,_ = collect(g,None,text,task,strict)
                    t = grouped(gold==ty)
                    for label,mask in (("stable_screen",np.broadcast_to(stable,t.shape)),("stable_components",stable&t)):
                        breakdown.append(dict(**header,group=group,task=task,condition=label,
                            **change(full[task]["groups"][mask],mean[task]["groups"][mask])))
    for name,records in (("quality",quality),("delta",delta),("rotation",rot),("compose",comp),
                        ("text",control),("rank",rank),("stable",breakdown),("audit",meta)):
        table(name+".csv",records)
    save("summary.json",dict(inputs=parents(),models=[u["model"] for u in meta],n=len(panel),checks=meta))


if __name__=="__main__":
    main()
