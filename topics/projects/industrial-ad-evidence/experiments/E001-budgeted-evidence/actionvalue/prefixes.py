"""Frozen reports only. Post hoc comparisons of the union with the same number of calls per product."""
import numpy as np
import pandas as pd
from actionvalue.opportunity import share
from actionvalue.verify import CUT
from dose.rise_score import quota
from common import OUT, parent_file, save
from scorecard import parents, read
from contrast.score import P
from depthbudget.design import ranks


def scores(model, rows):
    pred = []
    for p in P:
        with np.load(parent_file(model,p+".pred.npz")) as z:
            pred.append(pd.DataFrame(z["real"].mean(0),index=z["ids"],columns=z["names"]))
    pred = pd.concat(pred)
    x = rows[rows.eligible]
    assert x.id.tolist()==pred.index.tolist()
    d = x.distance.to_numpy()
    far = x.sep.to_numpy()>100
    axis = d>CUT
    selected = far|axis
    assert (far.sum(),axis.sum(),selected.sum())==(53,36,69)
    alternate = dict(gap=-x.gap.to_numpy(),sep=x.sep.to_numpy(),display=d,
                     weak=-x.margin.to_numpy(),random=d*0)
    for k in ("local_net","local_failure","coarse_net","coarse_failure","local_mismatch","local_shuffle"):
        alternate[k] = pred[k].to_numpy()
    draw = []
    for p in P:
        part = rows[rows["product"]==p]
        draw.extend(-ranks(p,len(part))[0][part.eligible.to_numpy()])
    alternate["replay"] = np.array(draw)
    w = dict(all=np.ones(len(d)),never=np.zeros(len(d)),axis=axis.astype(float),far=far.astype(float),
             either=selected.astype(float),excluded=(~selected).astype(float))
    for k,v in alternate.items():
        out = np.zeros(len(x))
        for p in P:
            i = x["product"].to_numpy()==p
            out[i] = share(v[i],selected[i].sum())
        assert abs(out.sum()-69)<1.e-10
        w[k] = out
    return w


def main():
    model,replay,audit=parents()[:3]
    assert read(audit)["items"]==506
    v = pd.read_csv(parent_file(replay,"events.csv"),float_precision="round_trip")
    rows = v[v["mode"]=="high11"]
    rules = scores(model,rows)
    eligible = rows.eligible.to_numpy()
    x = rows[eligible]
    p = x["product"].to_numpy()
    tiny = x.tiny.to_numpy()
    pos = x.label.to_numpy()
    groups, by = [], []
    for style in ("geometry","circle"):
        for a in (512,2048,8192):
            src = f"before_{style}_{a}"
            target = f"after_{style}_{a}"
            u = x[src].to_numpy()
            z = x[target].to_numpy()
            net = (z>=.5).astype(int)-(u>=.5)
            hit = (z>0).astype(int)-(u>0)
            for rule,w in rules.items():
                for label,mask,idx in (("tiny",tiny,rows.tiny),("all",pos,rows.label)):
                    g = dict(area=a,style=style,rule=rule,group=label)
                    d = net * mask
                    h = hit * mask
                    before = rows[idx][src].to_numpy()
                    probabilities = w * mask
                    exp,tail = None,None
                    if np.all((w==0)|(w==1)):
                        exp,tail = quota(d,w>0,p)
                    diffs = []
                    for product in P:
                        i = p==product
                        delta = w[i]@d[i]
                        diffs.append(delta)
                        if style=="geometry" and a==2048:
                            by.append(dict(**g,product=product,n=w[i].sum(),fp=w[i]@~pos[i],k=probabilities[i].sum(),
                                           up=w[i]@(d[i]>0),down=w[i]@(d[i]<0),gain=delta))
                    groups.append(dict(**g,n=w.sum(),fp=w@~pos,k=probabilities.sum(),base=(before>=.5).sum(),
                        up=w@(d>0),down=w@(d<0),gain=w@d,final=(before>=.5).sum()+w@d,hit_gain=w@h,
                        hit=(before>0).sum()+w@h,delta=probabilities@(z-u),mean=(before.sum()+probabilities@(z-u))/len(before),
                        min5=sum(diffs)-max(diffs),max5=sum(diffs)-min(diffs),expected=exp,tail=tail,
                        overlap=np.minimum(w,rules["either"]).sum()))
    g = pd.DataFrame(groups)
    h = g.query("style=='geometry' & area==2048 & group=='tiny'").set_index('rule')
    assert h.loc["either","up"]==12 and h.loc["either","down"]==1
    assert h.loc["excluded","up"]==h.loc["excluded","down"]==7
    g.to_csv(OUT/"prefixes.csv",index=False)
    pd.DataFrame(by).to_csv(OUT/"prefixes_by.csv",index=False)
    save("summary.json",dict(inputs=parents(),plans=list(rules),n=len(x),rows=len(g)))


if __name__=="__main__":
    main()
