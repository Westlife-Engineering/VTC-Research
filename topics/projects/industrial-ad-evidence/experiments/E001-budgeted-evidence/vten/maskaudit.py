"""V10d. Matched mask variation, distinct from switching the support distance."""
import csv
from pathlib import Path
from io import BytesIO
import numpy as np
from PIL import Image
from common import expired,parent_file,save,sha
from crossdata.records import CATS,V03,LOCK,samples
from scorecard import parents,read,table
from vten.geometry import Frame,budgets


def masks(r):
    raw = Path(r["mask_path"]).read_bytes()
    assert sha(raw)==r["mask_sha256"]
    with Image.open(BytesIO(raw)) as im:
        ids = np.flatnonzero(np.asarray(im.convert("L")))
    assert len(ids)==r["mask_pixels"]
    return ids


def evaluate(p,src,pay,info,truth):
    _,records = samples(p)
    dev = records[16:]
    assert read(pay,p+".json")["ids"]==[r["id"] for r in dev]
    (h,w), = {(r["height"],r["width"]) for r in dev}
    frame = Frame(h,w,"native",(budgets(h,w)[1],))
    with np.load(parent_file(pay,p+".npz")) as raw:
        original = raw["cover"][0,:,:,:,1]
    new = original.copy()
    regular = {r["group"]:masks(r) for r in dev if r["label"] and r["source_lighting"]=="regular"}
    changes = []
    alt = np.array([r["mask_pixels"] for r in dev])
    pixels = alt.copy()
    maps = []
    for low,high in info["scales"]:
        with np.load(parent_file(src,f"{p}.{low}.npz")) as z:
            maps.append({k:z[k][16:] for k in ("first","high","shape25","shape50","need","flag")})
    for j,r in enumerate(dev):
        if not r["label"] or r["source_lighting"]=="regular":
            continue
        expired()
        q = regular[r["group"]]
        m = masks(r)
        alt[j] = len(q)
        common = np.intersect1d(m,q,assume_unique=True).size
        same = np.array_equal(m,q)
        changes.append(dict(product=p,light=r["source_lighting"],tiny=r["tiny"],group=r["group"],
                       same=same,iou=common/(len(q)+len(m)-common),original=len(m),alternative=len(q)))
        if same:
            continue
        y,x = np.divmod(q,w)
        for s,(low,high) in enumerate(info["scales"]):
            for k in ("first","high","shape25","shape50"):
                n = (low if k=="first" else high)//14
                new[s,j,info["outputs"].index(k)] = frame.covered(n,maps[s][k][j],y,x)[0]
    frame.clear()
    summary,details = [],[]
    for subset in ("all","tiny"):
        rr = [v for v in changes if subset=="all" or v["tiny"]]
        summary.append(dict(product=p,subset=subset,pairs=len(rr),changed=sum(not v["same"] for v in rr),
                           minimum=min(v["iou"] for v in rr),mean=np.mean([v["iou"] for v in rr])))
        for light in sorted({v["light"] for v in rr}):
            ix = np.array([j for j,r in enumerate(dev) if r["source_lighting"]==light and
                           r["label"] and (subset=="all" or r["tiny"])])
            for s,(low,high) in enumerate(info["scales"]):
                flag = maps[s]["flag"][ix]
                for report in ("high","shape25","shape50"):
                    for mode in ("never","need","positive"):
                        if mode=="never" and report!="high":
                            continue
                        use = maps[s]["need"][ix]
                        if mode=="never":
                            use = np.zeros_like(use)
                        if mode=="positive":
                            use = use|flag
                        loc = np.where(use,info["outputs"].index(report),0)
                        ref = truth[p,light,subset,str(low),mode,report]
                        vals = []
                        for hits,counts in ((original,pixels),(new,alt)):
                            v = hits[s,ix,loc]
                            hit = v>0
                            major = 2*v>=counts[ix]
                            vals.append(dict(hit=hit,joint=hit&flag,major=major,half=major&flag))
                        row = dict(product=p,light=light,subset=subset,low=low,mode=mode,report=report)
                        for key,val in vals[0].items():
                            assert val.sum()==float(ref[key])
                            v = vals[1][key]
                            row[key] = val.sum()
                            row[key+"_gain"] = (v&~val).sum()
                            row[key+"_loss"] = (~v&val).sum()
                        details.append(row)
    return changes,summary,details


def main():
    src,pay,score,manifest = parents()[:4]
    assert manifest==V03 and read(score)["masks"]==pay
    info = read(pay)
    assert info["manifest"]==LOCK and info["source"]==src
    truth = {(r["product"],r["light"],r["subset"],r["low"],r["mode"],r["report"]):r
             for r in csv.DictReader(parent_file(score,"lights.csv").open())
             if r["geom"]=="native" and r["area"]=="2048"}
    a,b,c = [],[],[]
    for p in CATS:
        x,y,z = evaluate(p,src,pay,info,truth)
        a.extend(x)
        b.extend(y)
        c.extend(z)
    table("pairs.csv",a)
    table("iou.csv",b)
    table("changes.csv",c)
    fields = "product low geom condition subset mode report hit major joint half m4_joint m4_half".split()
    table("aspect.csv",[{k:r[k] for k in fields} for r in csv.DictReader(parent_file(score,"products.csv").open())
          if r["area"]=="2048" and r["mode"] in ("need","positive") and r["report"] in ("high","shape25","shape50")])
    save("summary.json",dict(score=score,manifest=LOCK,photopairs=len(a),cells=len(c),iou=b,
         count_changed={q:int(sum(r[q+"_gain"]+r[q+"_loss"] for r in c)) for q in ("hit","joint","major","half")},
         notice="Multiple report arms and subsets include each same scene repeatedly. No independent trials."))


if __name__=="__main__":
    main()
