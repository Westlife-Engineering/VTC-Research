"""Sensitivity of the pre-existing shape switch. Keep decisions, count and original pairs."""
import numpy as np
import pandas as pd
from actionvalue.verify import CUT
from actionvalue.opportunity import share
from actionvalue.verify import check
from reviewpath.cpu import Review
from actionvalue.signals import corpus
from dose.rise_score import quota
from common import OUT, save, parent_file
from scorecard import parents, read
from contrast.score import P


def main():
    model,replay,verify = parents()[:3]
    assert read(verify)["inputs"][:2] == [model,replay]
    jobs = read(model)["inputs"]
    arr = pd.read_csv(parent_file(replay, "events.csv"), float_precision="round_trip")
    engine = Review()
    index = []
    for p,job in zip(P,jobs[:6],strict=True):
        d = corpus(job,jobs[6])
        check(p,d,model,engine)
        with np.load(parent_file(model,p+".pred.npz")) as f:
            index.append(pd.DataFrame(f["real"].mean(0),columns=f["names"],index=f["ids"]))
    pred = pd.concat(index)
    out = []
    for mode in ("high11","high12","fused"):
        x = arr[(arr["mode"]==mode)&arr.eligible]
        assert x.id.tolist()==pred.index.tolist()
        prod = x["product"].to_numpy()
        tiny = x.tiny.to_numpy()
        pos = x.label.to_numpy()
        fixed = (x.distance.to_numpy() > CUT).astype(float)
        assert fixed.sum() == 36
        rules = dict(fixed=fixed)
        choices = {k:pred[k].to_numpy() for k in ["local_net","local_failure","coarse_net","coarse_failure","local_mismatch"]}
        choices.update(random=fixed*0, weak=-x.margin.to_numpy(), gap=-x.gap.to_numpy(), sep=x.sep.to_numpy())
        for key,score in choices.items():
            w = np.zeros_like(fixed)
            for p in P:
                active = prod == p
                w[active]=share(score[active],int(fixed[active].sum()))
            assert w.sum().round()==36
            rules[key] = w
        for lhs in ("circle","geometry"):
            for rhs in ("circle","geometry"):
                for area in (512,2048,8192):
                    u = x[f"before_{lhs}_{area}"].to_numpy()
                    v = x[f"after_{rhs}_{area}"].to_numpy()
                    net = (v>=.5).astype(int)-(u>=.5)
                    hit = (v>0).astype(int)-(u>0)
                    y = tiny * net
                    for key,w in rules.items():
                        diffs = [float((w*(prod==p))@y) for p in P]
                        tail = None
                        if not np.any((w>0)&(w<1)):
                            e,tail = quota(y,w>0,prod)
                            assert np.isclose(e,rules["random"]@y)
                        out.append(dict(mode=mode,initial=lhs,final=rhs,area=area,rule=key,
                                        fp=w@~pos,active=w@tiny,overlap=np.minimum(w,fixed).sum(),
                                        fail=w@(tiny&(u<.5)),up=w@(y>0),down=w@(y<0),gain=w@y,
                                        hit=w@(tiny*hit),delta=w@(tiny*(v-u)),all_gain=w@net,
                                        min5=sum(diffs)-max(diffs),max5=sum(diffs)-min(diffs),ge=tail))
    pd.DataFrame(out).to_csv(OUT/"cross.csv",index=False)
    save("summary.json",dict(inputs=parents(),checks=4208,early=2104,slots=36,arms=len(out)))


if __name__ == "__main__":
    main()
