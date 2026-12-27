"""OX02. Keep disjoint text/image endpoints, and distinguish abstaining ties from reversals."""
from itertools import product

import numpy as np

from captiontransfer.pairs import designs, margins
from common import expired, parent_file, read_jsonl, save
from handbook.panel import CHAPTERS
from scorecard import parents, read, table

ARMS = ("full","mean","small")
LEVELS = ((1,"win"),(0,"tie"),(-1,"lose"))


def per_note(sim,tests):
    # Each note is counted once against each eligible pair of photographs,
    # even when multiple choices of the second note would give that same comparison.
    pairs = {t:set() for t in range(len(sim))}
    for i,j,k,l in tests:
        pairs[i].add((k,l))
        pairs[j].add((l,k))
    assert len(set(map(len,pairs.values())))==1
    a = np.array([[sim[t,k]-sim[t,l] for k,l in sorted(pairs[t])] for t in pairs])
    return np.sign(a).sum(1)


def main():
    ids = parents()
    switches,robust = [],[]
    all_checks = []
    for uid,phase,m in zip(ids,("pilot","rest"),(2,4),strict=True):
        expired()
        cfg = read(uid)
        assert cfg["phase"]==phase
        source = cfg["inputs"][0]
        records = read_jsonl(parent_file(source,"notes.jsonl"))
        matrices = read(uid,"similarities.json")
        assert set(matrices)==set(CHAPTERS)
        by = {r["ticket"]:r["arms"] for r in records}
        assert len(by)==m*16 and set(by)=={t for x in matrices.values() for t in x["order"]}
        for a in ARMS:
            for design,tests in designs(m).items():
                base,signs,identical,notes = [],[],[],[]
                for c in CHAPTERS:
                    row = matrices[c]
                    raw = [by[t][a]["raw"].strip() for t in row["order"]]
                    sim = np.asarray(row["sim"][a])
                    original = np.asarray(row["sim"]["full"])
                    x = margins(sim,tests)[:,0]
                    match = np.array([raw[i]==raw[j] for i,j,_,_ in tests])
                    assert np.all(x[match]==0)
                    means = [margins(sim,d)[:,0].mean() for d in designs(m).values()]
                    assert abs(means[0]-means[1]-means[2])<1e-12
                    base.append(np.sign(margins(original,tests)[:,0]))
                    signs.append(np.sign(x))
                    identical.append(match)
                    notes.append(per_note(sim,tests))
                b,z,s,n = map(np.array,(base,signs,identical,notes))
                stats = next(t for t in cfg["totals"] if t["design"]==design and t["arm"]==a)
                assert all((z==v).sum()==stats[key] for v,key in LEVELS)
                assert (n>0).sum()+(n<0).sum()+(n==0).sum()==16*m
                common = dict(phase=phase,design=design,arm=a)
                cross = {u+"_to_"+v:int(((b==i)&(z==j)).sum()) for (i,u),(j,v) in product(LEVELS,repeat=2)}
                switches.append(dict(**common,n=z.size,same=int(s.sum()),tie_other=int(((z==0)&~s).sum()),**cross))
                values = .5+.5*z.mean(1)
                lo = (values.sum()-values)/7
                delta = (z-b).mean(1)
                robust.append(dict(**common,products_above=int((values>.5).sum()),products_mid=int((values==.5).sum()),
                       products_below=int((values<.5).sum()),drop_one_min=lo.min(),drop_one_max=lo.max(),
                       products_gain=int((delta>0).sum()),products_loss=int((delta<0).sum()),
                       notes_above=int((n>0).sum()),notes_mid=int((n==0).sum()),notes_below=int((n<0).sum())))
                all_checks.append(common)
    table("switch.csv",switches)
    table("robust.csv",robust)
    save("summary.json",dict(inputs=ids,checked=len(all_checks),switches=switches,robust=robust))


if __name__=="__main__":
    main()
