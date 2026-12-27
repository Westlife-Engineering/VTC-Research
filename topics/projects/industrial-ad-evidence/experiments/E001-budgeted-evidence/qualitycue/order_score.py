"""OZ02. Audit role reversals separately from a mere change in side preferences."""
from itertools import product

import torch

from batchcode.design import restore
from common import save
from qualitycue.layout import reverse_slots
from qualitycue.score import BITS,KINDS,load,pairs,decode,label,prompts
from scorecard import parents,table

ARMS = dict(full=["full"],both=["both"],swap_both=["swap_both"],
            mean=["mean0","mean1"],swap_mean=["swap_mean0","swap_mean1"])


def verify(h,rec):
    assert h["questions"]==prompts() and h["stage"]=="swap"
    xy = {d["id"]:d["xy"] for _,d in restore(h["inputs"][0])}
    for r in rec:
        arms = r["arms"]
        assert set(arms)==set(sum(ARMS.values(),[]))
        idx = torch.tensor(arms["both"]["selected"])
        order = reverse_slots(idx,xy[r["id"]])
        for name in ("both","mean0","mean1"):
            assert arms[name]["selected"]==idx.tolist()
            assert arms["swap_"+name]["selected"]==idx[order].tolist()
    return {len(set(r["goals"])):sum(len(set(u["goals"]))==len(set(r["goals"])) for u in rec) for r in rec}


def outcomes(rec,names):
    rows = {}
    for i,r in enumerate(rec):
        for j,k in enumerate(names):
            qa = r["arms"][k]["answers"]
            rows[i,j] = {q:label(o,r["goals"]) for q,o in qa.items()}
    return rows


def address(a):
    return (a["0"],a["1"])


def effect(a,k,o):
    return tuple(a[f"{k}{o}{s}"] for s in BITS)


def main():
    outputs = []
    flips = []
    copy = []
    mixed = []
    controls = []
    audit = []
    visual = []
    for rid in parents()[:2]:
        h,rec = load(rid)
        cohort = h["stage"]
        if cohort=="swap":
            assert verify(h,rec)=={1:12,2:12}
            arms = ARMS
        else:
            assert cohort=="cue" and h["questions"]==prompts()
            arms = {"mean":ARMS["mean"]}
        bad = sum(not decode(o) for r in rec for a in r["arms"].values() for o in a["answers"].values())
        total = sum(len(a["answers"]) for r in rec for a in r["arms"].values())
        audit.append(dict(stage=cohort,n=total,bad=bad,checks=len(h["checks"]),
                          top_match=sum(c["top_match"] for c in h["checks"]),
                          n_eos=sum(o["stop"]=="eos" for r in rec for a in r["arms"].values() for o in a["answers"].values()),
                          max_pair=max(c["pair"] for c in h["checks"])))
        conflict = [r for r in rec if r["goals"][0]!=r["goals"][1]]
        redundant = [r for r in rec if r["goals"][0]==r["goals"][1]]
        if cohort=="swap":
            for mode in ("mean","both"):
                initial = outcomes(conflict,arms[mode])
                swapped = outcomes(conflict,arms["swap_"+mode])
                for task in ("forced","trust","reverse","literal","number","neutral","bare"):
                    for order in BITS:
                        if task in ("forced","bare") and order:
                            continue
                        keys = [q for q in prompts() if (q.isdigit() if task=="forced" else q=="bare" if task=="bare"
                                                        else q.startswith(task+str(order)))]
                        def success(a):
                            if task=="forced":
                                return address(a)==(0,1)
                            if task in ("bare","neutral"):
                                return a[keys[0]]==0
                            return effect(a,task,order)==((1,0) if task=="reverse" else (0,1))
                        change = [(success(v),success(swapped[i])) for i,v in initial.items()]
                        visual.append(dict(mode=mode,task=task,order=order,n=len(change),
                                           gain=change.count((False,True)),loss=change.count((True,False)),
                                           answers=len(keys)*len(change),
                                           changed=sum(v[k]!=swapped[i][k] for i,v in initial.items() for k in keys)))
        for mode,names in arms.items():
            base = dict(stage=cohort,mode=mode)
            rows = outcomes(conflict,names)
            n = len(rows)
            loc = [address(a) for a in rows.values()]
            copy.append(dict(**base,n=n,both=loc.count((0,1)),reversed=loc.count((1,0)),
                             left=sum(a==0 for a,b in loc),right=sum(b==1 for a,b in loc),
                             fine=sum(a[str(f)]==f for (_,f),a in rows.items()) if len(names)==2 else None,
                             pooled=sum(a[str(1-f)]==1-f for (_,f),a in rows.items()) if len(names)==2 else None))
            if redundant:
                for task in ("forced","trust","number","reverse","literal","neutral","bare"):
                    fields = [q for q in prompts() if (q.isdigit() if task=="forced" else q.startswith(task))]
                    hits = [decode(r["arms"][k]["answers"][q])==r["goals"][0]
                            for r,k,q in product(redundant,names,fields)]
                    controls.append(dict(**base,task=task,n=len(hits),correct=sum(hits)))
            if len(names)==2:
                for k,o in product(("bare","neutral",*KINDS),BITS):
                    if k!="bare" or o==0:
                        mixed.append(dict(**base,**pairs(rows,k,o,"all")))
            for k,o in product(KINDS,BITS):
                for group in ("all","readable"):
                    chosen = [a for a in rows.values() if group=="all" or address(a)==(0,1)]
                    states = [effect(a,k,o) for a in chosen]
                    outputs.append(dict(**base,task=k,order=o,group=group,n=len(states),
                                        follow=states.count((0,1)),oppose=states.count((1,0)),
                                        fixed_left=states.count((0,0)),fixed_right=states.count((1,1)),
                                        other=sum(min(v)<0 for v in states)))
                edits = [(effect(a,k,0),effect(a,k,1)) for a in rows.values()]
                which = (1,0) if k=="reverse" else (0,1)
                if o==0:
                    flips.append(dict(**base,task=k,n=n,same=sum(x==y for x,y in edits),
                                      gained=sum(x!=which and y==which for x,y in edits),
                                      lost=sum(x==which and y!=which for x,y in edits),
                                      kept=sum(x==which and y==which for x,y in edits)))
    for name,data in (("visual",visual),("address",copy),("follow",outputs),("equal",controls),
                      ("paired",mixed),("order",flips),("audit",audit)):
        table(name+".csv",data)
    save("summary.json",dict(inputs=parents(),checks=audit))


if __name__=="__main__":
    main()
