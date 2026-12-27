"""RH01b. Matched opposite-side images x opposite instructions, at fixed order."""
import csv

import numpy as np

from common import parent_file, save
from fixtureframe.panel import TASKS, cohort
from fixtureframe.score import checks, collect, change, parse
from scorecard import parents, read, table


def interaction(p,y,m,pairs):
    # [image, rotation, order]. m = logit(true) - logit(other).
    # At fixed order, the desired letters on each 2 x 2 form a checkerboard.
    assert p.shape==y.shape==m.shape and p.shape[1:]==(4,2)
    assert np.array_equal(np.sort(pairs.ravel()),np.arange(len(p)))
    assert np.all(y[pairs].sum(1)==1) and np.all(y[:,:2]+y[:,2:]==1)
    assert np.all(y.sum(-1)==1)
    across = m[pairs].sum(1)
    diff = across[:,:2]+across[:,2:]
    both_ranks = (across[:,:2]>0)&(across[:,2:]>0)
    both_actual = (p==y)[pairs].all(1)
    four = both_actual[:,:2]&both_actual[:,2:]
    assert np.all(~both_ranks|(diff>0))
    return diff,both_ranks,four


def stats(diff,ranks,four):
    return dict(matrices=diff.size,positive=int((diff>0).sum()),negative=int((diff<0).sum()),
                ties=int((diff==0).sum()),rank_flip=int(ranks.sum()),four_correct=int(four.sum()),
                avg=float(diff.mean()),median=float(np.median(diff)),groups=len(diff),
                both_positive=int((diff>0).all(-1).sum()),both_negative=int((diff<0).all(-1).sum()),
                both_rank_flip=int(ranks.all(-1).sum()),eight_correct=int(four.all(-1).sum()))


def axes(p,y,pairs):
    # Each matrix contains two comparisons in each direction at each order.
    a,b = p[pairs],y[pairs]
    plans = {
        "same_image": (a[:,:,:2],a[:,:,2:],b[:,:,:2],b[:,:,2:]),
        "same_prompt": (a[:,0],a[:,1],b[:,0],b[:,1]),
        "reorder": (a[:,:,:,0],a[:,:,:,1],b[:,:,:,0],b[:,:,:,1]),
    }
    for label,(u,v,g,h) in plans.items():
        assert np.all(g!=h)
        valid = (u>=0)&(v>=0)
        yield dict(swap=label,n=u.size,valid=int(valid.sum()),
                   flipped=int(((u!=v)&valid).sum()),right=int(((u==g)&(v==h)).sum()),
                   opposite=int(((u==h)&(v==g)).sum()))


def token_audit(model,text,rows):
    answers = [r for q in text.values() for r in q.values()]
    answers.extend(r for t in rows for u in t["arms"].values() for r in u["answers"].values())
    assert len(answers)==64+72*36
    valid = 0
    for z in answers:
        j = parse(z,False)
        assert 0<len(z["tokens"])<=3
        if j>=0:
            valid+=1
            assert z["tokens"][0]==32+j and z["tokens"][-1] in (151643,151645)
            assert z["scores"][j]>=z["scores"][1-j]
    return dict(model=model,n=len(answers),valid=valid,cap=sum(z["stop"]=="cap" for z in answers))


def main():
    src,score,*runs = parents()
    assert read(score)["inputs"]==[src,*runs]
    panel = read(src,"panel.json")
    assert cohort()==panel
    audit = list(csv.DictReader(parent_file(score,"rank.csv").open()))
    sets = sorted({u["pair"] for u in panel})
    pairs = np.array([[i for i,t in enumerate(panel) if t["pair"]==name] for name in sets])
    assert pairs.shape==(36,2)
    categories = np.repeat([panel[i]["category"] for i,j in pairs],2)
    outputs,changes,swaps,formats = [],[],[],[]
    for run in runs:
        h,text,rows = checks(panel,run,src)
        model = h["model"]
        formats.append(token_audit(model,text,rows))
        for task in TASKS:
            arms = {}
            for arm in ("full","mean"):
                data = [t["arms"][arm]["answers"] for t in rows]
                p,y,m = collect(panel,data,text,task,False)
                diff,ranks,four = interaction(p,y,m,pairs)
                swaps.extend(dict(model=model,task=task,arm=arm,**x) for x in axes(p,y,pairs))
                result = tuple(u.reshape(-1,2) for u in (diff,ranks,four))
                arms[arm] = result
                old, = [u for u in audit if (u["model"],u["task"],u["arm"])==(model,task,arm)]
                assert int(old["positive_groups"])==int(ranks.all(-1).sum())
                assert int(old["actual_groups"])==int(four.all(-1).sum())
                for group in ("all","vertical_top","horizontal_top",*sorted(set(categories))):
                    mask = (np.ones(len(categories),bool) if group=="all" else
                        np.arange(len(categories))%2==int(group=="horizontal_top") if group.endswith("_top")
                        else categories==group)
                    outputs.append(dict(model=model,task=task,arm=arm,group=group,
                                        **stats(*(z[mask] for z in result))))
            for j,stat in enumerate(("positive","rank_flip","four_correct")):
                a,b = (arms[arm][j]>0 for arm in ("full","mean"))
                for both in (False,True):
                    x,y = (a.all(-1),b.all(-1)) if both else (a,b)
                    changes.append(dict(model=model,task=task,measure=stat,orders="both" if both else "each",
                                        **change(x,y)))
    table("swap.csv",swaps)
    table("cross.csv",outputs)
    table("cross_delta.csv",changes)
    save("summary.json",dict(inputs=parents(),n=len(panel),pairs=len(sets),groups=72,orders=2,parser="period_ok",
         formats=formats,method="signed sum of 4 margins, within order; ties separate; no independent trial assumption"))


if __name__=="__main__":
    main()
