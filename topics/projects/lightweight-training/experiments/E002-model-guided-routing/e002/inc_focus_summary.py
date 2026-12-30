"""Compare type answers and fixed-location joint outcomes under H2.

Keep all samples, even when the location question is absent. The geometric
vote and binary detector are the same for every type arm. Scores of concrete
classes on a normal query use its paired defect code only in diagnostics.
"""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .config import digest
from .inc_account import table
from .inc_diagnosis import rows
from .inc_diagnosis_stats import index
from .inc_fuse_stats import decisions
from .inc_qs import choose, CODES
from .inc_stats import bootstrap
from .questions import NONE
from .runlog import write_json


def endpoints(base, geometry, alert, fp, labels):
    v = [z["visible"] for z in base]
    n = [z["normal"] for z in base]
    def values(stream,k):
        return np.array([float(z[k]) for z in stream])
    loc = np.array(geometry,dtype=float)
    correct = values(v,"correct")
    flags = {"V_type":correct,"V_rank1":values(v,"rank1"),"V_E":values(v,"E"),
             "E_diff":values(v,"E")-values(n,"E"),"V_gate":values(v,"gate"),
             "N_type":values(n,"correct"),"N_specific":values(n,"specific"),
             "V_specific":values(v,"specific"),"V_invalid":values(v,"invalid"),
             "V_yes_type":correct*alert,"N_fp_specific":fp*values(n,"specific"),
             "V_joint":correct*alert*loc}
    for key,mask in labels.items():
        flags["V_type_"+key] = np.where(mask,correct,np.nan)
    return flags


def read(root, folder, hashes):
    records = defaultdict(lambda:defaultdict(dict))
    src,meta = rows(folder/"cases.csv",hashes)
    support = set()
    for z in src:
        i,s,a = z["pair_id"],z["role"],z["arm"]
        support.add(z["support"])
        assert s not in records[a][i]
        assert int(z["correct"]) == (z["truth"]==z["actual"])
        records[a][i][s] = z
        if a=="base":
            pred = choose({k:float(z["logp_"+k]) for k in CODES},z["actual"],"plus_1")
            assert (z["actual"] not in CODES)==(pred not in CODES)
            records["plus_1"][i][s] = dict(z,correct=int(pred==z["truth"]),actual=pred)
    sup, = support
    ids = sorted(records["base"])
    for a,by in records.items():
        assert sorted(by)==ids
        for i,sides in by.items():
            assert set(sides)=={"normal","visible"}
            for side,z in sides.items():
                assert all(records["base"][i][side][k]==z[k] for k in
                           ("code","camera","quadrant","support","product","truth","batch"))
    assert len(ids)==360
    raw,diag = rows(root/"summary/diagnosis/location.csv",hashes)
    assert diag["manifest"]==meta["manifest"]
    geometry = {}
    for z in raw:
        if (z["support"],z["arm"],z["role"])!=(sup,"late24.avg64","visible"):
            continue
        i = z["pair_id"]
        assert z["forced"]==records["base"][i]["visible"]["quadrant"] and i not in geometry
        geometry[i] = int(z["forced"]==z["truth"])
    assert len(geometry)==328
    return records,sup,ids,np.array([geometry.get(i,np.nan) for i in ids]),meta["manifest"]

def run(root, folder, out):
    hashes = {}
    data,sup,ids,loc,manifest = read(root,folder,hashes)
    ref = [data["base"][i]["visible"] for i in ids]
    prod,g = np.unique([z["product"] for z in ref],return_inverse=True)
    assert len(prod)==18
    weights = bootstrap(len(prod),4000,42)
    mult = weights[:,g]
    f = root/"summary/geom-fuse"
    arm = "late24.avg64"
    key = ("batch",arm,"m+g16",sup)
    scores,sm = index(f/"cases.csv",hashes,[arm])
    folds,fm = index(f/"folds.csv",hashes,[arm],folds=True)
    assert sm==fm==manifest
    signals = [scores[key][i] for i in ids]
    assert all(x["product"]==y["product"] for x,y in zip(signals,ref))
    masks,ok = decisions(signals,folds[key],g,weights,"z","batch")
    assert ok.all()
    alert,fp = masks[:,:,0],masks[:,:,1]
    labels = dict(vote_ok=loc==1,vote_wrong=loc==0,absent=np.isnan(loc),
                  QS=np.array([z["code"]=="QS" for z in ref]))
    for b in set(z["batch"] for z in ref):
        labels[b] = np.array([z["batch"]==b for z in ref])
    outcomes = {a:endpoints([by[i] for i in ids],loc,alert,fp,labels) for a,by in data.items()}
    old,oldmeta = rows(root/"summary/diagnosis/cases.csv",hashes)
    assert oldmeta["manifest"]==sm
    lookup = {z["pair_id"]:z for z in old if z["arm"]==arm and z["support"]==sup
                and z["policy"]=="batch" and z["target"]=="10" and z["method"]=="m+g16"}
    assert set(lookup)==set(ids)
    for j,i in enumerate(ids):
        z = lookup[i]
        assert int(z["alarm"])==alert[0,j] and int(z["fp"])==fp[0,j]
        assert int(z["type_correct"])==outcomes["base"]["V_yes_type"][0,j]
        if np.isfinite(loc[j]):
            assert int(z["located"])==alert[0,j]*loc[j]
            if ref[j]["variant"]!="shift":
                assert int(z["located_joint"])==outcomes["base"]["V_joint"][0,j]
    def arrays(z):
        raw = z if z.ndim==1 else z[0]
        good = np.isfinite(raw)
        values = np.nan_to_num(z)
        num = mult@values if z.ndim==1 else (mult*values).sum(1)
        den = mult@good.astype(float)
        return raw,good,np.divide(num,den,out=np.full(len(den),np.nan),where=den>0)
    stats = {a:{k:arrays(v) for k,v in row.items()} for a,row in outcomes.items()}
    summary = []
    for a,tests in stats.items():
        for b in ("base","top","blind","opposite","shuffle","plus_1"):
            if b==a or (a!="vote" and b!="base"):
                continue
            for k,(x,use,val) in tests.items():
                if "plus_1" in (a,b) and not (k.startswith("V_type") or k in ("V_yes_type","V_joint","N_type")):
                    continue
                y,valid,oldval = stats[b][k]
                assert np.array_equal(use,valid)
                n = use.sum()
                if not n:
                    continue
                d = val-oldval
                lo,hi = np.nanquantile(d[1:],[.025,.975])
                binary = k not in ("V_E","E_diff","V_gate")
                summary.append(dict(arm=a,reference=b,support=sup,metric=k,n=int(n),
                    value=val[0],ref_value=oldval[0],change=d[0],lo=lo,hi=hi,
                    added=int((x>y).sum()) if binary else "",dropped=int((x<y).sum()) if binary else "",
                    total=int(x[use].sum()) if binary else "",ref_total=int(y[use].sum()) if binary else "",
                    valid=int(np.isfinite(d[1:]).sum())))
    cases = []
    for a,by in data.items():
        for j,i in enumerate(ids):
            z = by[i]["visible"]
            cases.append(dict(pair_id=i,arm=a,support=sup,product=z["product"],camera=z["camera"],
                code=z["code"],answer=z["actual"],type_ok=z["correct"],vote_ok=int(loc[j]) if np.isfinite(loc[j]) else "",
                alarm=int(alert[0,j]),fp=int(fp[0,j]),normal_answer=by[i]["normal"]["actual"]))
    assert not out.exists()
    out.mkdir()
    table(out/"main.csv",summary)
    table(out/"cases.csv",cases)
    write_json(out/"audit.json",dict(module=digest(__file__),inputs=hashes,manifest=manifest,seed=42,
        sha={p.name:digest(p) for p in out.glob("*.csv")},draws=4000,
        definition="Fixed geometry. Refit the type-independent alarm within each batch and product draw."))
    print(len(summary),"estimates",len(cases),"cases")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root","folder","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    run(**vars(cli.parse_args()))
