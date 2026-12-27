"""OX02a. Per-description paired changes on the same set of eligible galleries."""
import numpy as np
from captiontransfer.diagnose import per_note
from captiontransfer.pairs import designs, margins
from common import save
from handbook.panel import CHAPTERS
from scorecard import parents, read, table


def main():
    ids = parents()
    diag = read(ids[0])
    assert diag["inputs"]==ids[1:]
    out = []
    for uid in ids[1:]:
        phase = read(uid)["phase"]
        data = read(uid,"similarities.json")
        for design,d in designs({"pilot":2,"rest":4}[phase]).items():
            for arm in ("mean","small"):
                rows = []
                for c in CHAPTERS:
                    sims = [np.asarray(data[c]["sim"][a]) for a in ("full",arm)]
                    prev,now = [per_note(s,d)>0 for s in sims]
                    delta = [np.sign(margins(s,d)[:,0]).mean()*.5 for s in sims]
                    rows.append(dict(before=int(prev.sum()),after=int(now.sum()),n=len(prev),
                                     gain=int((now&~prev).sum()),loss=int((prev&~now).sum()),
                                     pair_delta=delta[1]-delta[0]))
                for a,k in (("full","before"),(arm,"after")):
                    target = next(t["notes_above"] for t in diag["robust"]
                                  if (t["arm"],t["phase"],t["design"])==(a,phase,design))
                    assert sum(x[k] for x in rows)==target
                total = {k:sum(x[k] for x in rows) for k in rows[0]}
                total["pair_delta"] /= len(rows)
                for c,x in zip([*CHAPTERS,"ALL"],rows+[total],strict=True):
                    assert x["after"]-x["before"]==x["gain"]-x["loss"]
                    other = [z for z in rows if z is not x]
                    out.append(dict(phase=phase,design=design,arm=arm,product=c,**x,
                                   omit_pair_delta=float(np.mean([z["pair_delta"] for z in other])) if c!="ALL" else ""))
    table("notes.csv",out)
    save("summary.json",dict(inputs=ids,rows=len(out),totals=[x for x in out if x["product"]=="ALL"]))


if __name__=="__main__":
    main()
