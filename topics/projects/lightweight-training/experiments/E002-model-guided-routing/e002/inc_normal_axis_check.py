"""C3. Accept the U coordinates, three normal donors, matched doses and language endpoints."""
import argparse
from collections import defaultdict
from pathlib import Path
import shlex
import sys

import numpy as np

from . import inc_normalaxis as w, inc_recipient_check as c
from .config import digest
from .inc_account import table
from .inc_fuse import require
from .runlog import write_json


class Shared(w.NormalAxis):
    """Match eligible rows for both receivers using the archived FP32 audit copies."""
    def __init__(self,root):
        super().__init__(root)
        self.first = {}
        self.common = []

    def validate(self,witness,cells,x,y,q,m,s,region):
        value = super().validate(witness,cells,x,y,q,m,s,region)
        key = q["pair_id"],m,s,region
        row = w.op.unpack_rows(witness,cells)
        data = {k:row[k] for k in ("eligible",*(a+"_natural_cos" for a in w.op.AXES))}
        if q["role"]=="normal":
            require(key not in self.first,"order")
            self.first[key] = cells,data
        else:
            ids,before = self.first.pop(key)
            require(q["role"]=="visible" and cells==ids,"shared U layout")
            self.common.append(dict(pair_id=key[0],model=m,support=s,region=region,product=q["product"],
                                    **overlap(before,data)))
        return value


def overlap(normal,visible):
    n,v = [x["eligible"].astype(bool) for x in (normal,visible)]
    shared = n&v
    z = dict(n=len(n),common=int(shared.sum()),normal_only=int((n&~v).sum()),
             visible_only=int((v&~n).sum()),neither=int((~v&~n).sum()))
    for a in w.op.AXES:
        key = a+"_natural_cos"
        d = normal[key].astype(float)-visible[key].astype(float)
        z[a] = float(d[shared].mean()) if shared.any() else None
    return z


def sensitivity(rows):
    from .inc_fuse_stats import bootstrap
    products = sorted({z["product"] for z in rows})
    weights = bootstrap(len(products),4000,42)
    index = {(z["model"],z["support"],z["region"],z["pair_id"]):z for z in rows}
    ids = sorted({z["pair_id"] for z in rows})
    require(len(index)==len(rows)==len(ids)*8,"joint coverage")
    for m in ("ad","qwen"):
        for s in ("R1","R2"):
            sides = [[index[m,s,g,i] for i in ids] for g in ("t","p")]
            include = np.array([all(side[j]["common"]>0 for side in sides) for j in range(len(ids))])
            g = np.array([products.index(z["product"]) for z in sides[0]])
            wgt = weights[:,g[include]]
            for a in w.op.AXES:
                t,p = [np.array([z[a] for z,ok in zip(side,include,strict=True) if ok]) for side in sides]
                for term,u in (("T",t),("P",p),("E",t-p)):
                    den = wgt.sum(1)
                    estimates = wgt[den>0]@u/den[den>0]
                    lo,hi = np.quantile(estimates[1:],[.025,.975]) if len(estimates)>1 else (None,None)
                    yield dict(model=m,support=s,axis=a,term=term,n=len(u),omitted=len(ids)-len(u),
                        draws=max(0,len(estimates)-1),value=estimates[0] if len(u) else None,lo=lo,hi=hi,
                        **{k:sum(z[k] for side in sides for z in side)
                           for k in ("common","normal_only","visible_only","neither")})


def geometry(doses,n):
    group = defaultdict(list)
    for z in doses:
        if z["arm"] not in ("x","r"):
            group[tuple(z[k] for k in ("model","support","region","role","arm"))].append(z)
    for (m,s,g,role,a),data in sorted(group.items()):
        require(len(data)==len({z["pair_id"] for z in data})==n and a in w.op.ARMS,"dose cohort")
        row = dict(model=m,support=s,region=g,role=role,arm=a,n=n)
        def values(k):
            x = np.array([z[k] for z in data],dtype=float)
            require(np.isfinite(x).all(),"finite dose")
            return x
        counts,eligible = values("rows"),values("eligible_rows")
        def mean(k,weights):
            return float(np.average(values(k),weights=weights)) if weights.sum() else None
        row.update(total=int(counts.sum()),pending=int((counts-eligible).sum()))
        for k in ("eligible","effective","defined","changed","changed_x"):
            row[k+"_fraction"] = float(values(k+"_rows").sum()/counts.sum())
        for k in ("natural_cos_mean","residual_ratio_mean","cos_delta_mean","turn_mean"):
            row[k] = mean(k,eligible)
        for k in ("l2_mean","target_l2_mean","x_l2_mean","target_x_l2_mean"):
            row[k] = mean(k,counts)
        for k in ("norm_error_max","angle_error_max","turn_error_max","l2_error_max","x_l2_error_max"):
            row[k] = float(values(k).max())
        target = row["target_l2_mean"]
        row["ratio"] = row["l2_mean"]/target if target else None
        row["passed"] = int(row["eligible_fraction"]>=.95 and row["effective_fraction"]>=.90 and
            target>0 and .90<=row["ratio"]<=1.10 and max(row["norm_error_max"],row["angle_error_max"])<=.005)
        yield row


def save(root,stage,out):
    require(__debug__ and stage=="normalaxis01" and out==root/"summary/normal-axis" and not out.exists(),"fresh C3")
    study = Shared(root)
    proof,total,outputs,parsers,doses = c.audit(root,stage,study,parent=w.history(root))
    for rid,obj in study.sample.support_rows.items():
        f = study.sample.support_image(rid)
        proof[str(f)] = digest(f)
        require(proof[str(f)]==obj["image_sha256"],"reference content")
    graph = w.base.design.index(w.history(root))
    pairs = {z["pair_id"] for z in outputs}
    same = {i:int(graph[i,"R1"][0]["placebo"]==graph[i,"R2"][0]["placebo"]) for i in pairs}
    for z in outputs:
        z["same_p"] = same[z["pair_id"]]
    summary = list(geometry(doses,351))
    passed = all(z["passed"] for z in summary)
    require(study.previous is None and len(outputs)==33696 and len(parsers)==192 and len(doses)==67392
            and len(summary)==160 and sum(same.values())==227,"C3 coverage")
    require(not study.first and len(study.common)==2808,"paired witnesses")
    out.mkdir()
    table(out/"joint-cases.csv",study.common)
    table(out/"joint.csv",list(sensitivity(study.common)))
    for k,rows in (("cases",outputs),("parsers",parsers),("geometry",summary),("doses",doses)):
        table(out/(k+".csv"),rows)
    write_json(out/"audit.json",dict(command=shlex.join(sys.orig_argv),root=str(root),manifest=w.base.X_MANIFEST,
        stage=stage,n=351,geometry_pass=passed,counts=dict(total),inputs=proof,module=digest(__file__),
        modules={str(m.__file__):digest(m.__file__) for m in
                 (w,w.op,w.base,w.views,c,c.prior,c.iso,c.b8,c.gain,c.c,w.base.design,w.base.vision)},
        sha={p.name:digest(p) for p in out.glob("*.csv")},unique_donors=len(study.digest_index),
        scope="C3. Same full U and same direct language support. Healthy probe a is that support, "
              "o the other at the same camera, w is adjacent camera on the same object a. "
              "f,b move the a direction across windows or channels. Signs p,m change the tangent "
              "by plus/minus thirty degrees about the observed unsplit tangent. All directions use "
              "the same eligible rows. V_cos and N_cos mean the natural cosine over eligible U rows."))
    print(out,len(outputs),len(summary),passed,dict(total))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--stage",default="normalaxis01")
    p.add_argument("--out",required=True,type=Path)
    save(**vars(p.parse_args()))
