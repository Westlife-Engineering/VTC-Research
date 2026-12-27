"""RK02. Contrast changes of language, model, or both on identical OQ rest tickets."""
from pathlib import Path
import unittest

import numpy as np

from common import parent_file, read_jsonl, save
from languageshift.score import center, collect, details, gap, pearson, transfer
from scorecard import parents, table


def diagnostics(x,y):
    # A change score can be shared because native separability is shared.
    # Remove the linear effect of both native gaps as a retrospective check.
    a,b = [center(gap(v[0])) for v in (x,y)]
    u,v = [center(gap(w[0]-w[1])) for w in (x,y)]
    A = np.stack([a.ravel(),b.ravel()],axis=1)
    B = np.stack([u.ravel(),v.ravel()],axis=1)
    residual = B-A@np.linalg.lstsq(A,B,rcond=None)[0]
    # Rank pairs within each product, counting ties separately.
    i,j = np.triu_indices(u.shape[1]*u.shape[2],1)
    p,q = [w.reshape(len(w),-1) for w in (u,v)]
    sign = (p[:,i]-p[:,j])*(q[:,i]-q[:,j])
    return dict(full_full=pearson(a,b),full_loss=pearson(a,v),partial=pearson(*residual.T),
                comparisons=sign.size,agree=(sign>0).sum(),reverse=(sign<0).sum(),ties=(sign==0).sum())


def prioritization(score,initial,retained):
    """Among originally qualified pairs, do larger source losses flag target failures?"""
    lost = initial & ~retained
    kept = initial & retained
    i,j = np.nonzero(lost.ravel()[:,None] & kept.ravel()[None,:])
    d = score.ravel()[i]-score.ravel()[j]
    width = score.shape[-1]*score.shape[-2]
    same = i//width==j//width
    def auc(z):
        return ((z>0).sum()+.5*(z==0).sum())/len(z) if len(z) else None
    return dict(base=initial.sum(),lost=lost.sum(),comparisons=len(d),auc=auc(d),
        within=same.sum(),within_auc=auc(d[same]),products=len(set(i[same]//width)))


def translation(data,model):
    rows = []
    for a,b in (("1EE","1ZZ"),("1EE","1ZE"),("1EE","1EZ"),("1EE","2EE"),("1ZZ","2ZZ")):
        for arm in ("full","mean","blind"):
            x,y = [details(data,arm,k)[1] for k in (a,b)]
            for k in x:
                rows.append(dict(model=model,arm=arm,source=a,target=b,unit=k,n=x[k].size,
                    both=(x[k]&y[k]).sum(),lost=(x[k]&~y[k]).sum(),gained=(~x[k]&y[k]).sum()))
    return rows


def main():
    tests = unittest.defaultTestLoader.discover(str(Path(__file__).resolve().parents[1]/"tests"),
                                                pattern="test_languageshift*.py")
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    assert result.wasSuccessful() and result.testsRun>=5
    design,pilot,small,big = parents()
    logs,changes,inputs = [],[],{}
    for uid,phase in ((pilot,"pilot"),(small,"rest"),(big,"rest")):
        data,h = collect(design,uid,phase)
        answers = read_jsonl(parent_file(uid,"answers.jsonl"))
        model = h["model"]
        checks = h["checks"]
        logs.append(dict(model=model,phase=phase,n=len(answers),checks=len(checks),
            match=sum(x["top_match"] for x in checks),native=sum(x["native"] for x in checks),
            max_ab=max(x["pair"] for x in checks),max_vocab=max(x["diff"] for x in checks),
            repairs=sum(bool(x["repair"]) for x in answers),peak_bytes=max(h["peak"])))
        if phase=="rest":
            changes.extend(translation(data,model))
            inputs[model] = data
    rows,risk = [],[]
    for lhs,rhs in (("3B","3B"),("7B","7B"),("3B","7B")):
        for a,b in (("1EE","1ZZ"),("1ZZ","1EE"),("1EE","1EE"),("1ZZ","1ZZ"),("2EE","2ZZ")):
            if lhs==rhs and a==b:
                continue
            x,y = [tuple(inputs[m][arm,s][0].mean(-1) for arm in ("full","mean"))
                   for m,s in ((lhs,a),(rhs,b))]
            dx,dy = x[0]-x[1],y[0]-y[1]
            measures = transfer(dx,dy)
            base,retained = [details(inputs[rhs],a0,b)[1] for a0 in ("full","mean")]
            for label in ("four","direction"):
                risk.append(dict(lhs=lhs,rhs=rhs,source=a,target=b,unit=label,
                    **prioritization(gap(dx),base[label],retained[label])))
            # Independently rederive centered pair correlation without ever forming image pairs.
            simple = np.corrcoef(*[(z-z.mean(2,keepdims=True)).ravel() for z in (dx,dy)])[0,1]
            assert abs(simple-measures["centered_r"])<1e-10
            rows.append(dict(lhs=lhs,rhs=rhs,source=a,target=b,**measures,**diagnostics(x,y)))
    table("cross.csv",rows)
    table("translation.csv",changes)
    table("audit.csv",logs)
    table("risk.csv",risk)
    save("summary.json",dict(inputs=parents(),tests=result.testsRun,checks=len(rows)))


if __name__=="__main__":
    main()
