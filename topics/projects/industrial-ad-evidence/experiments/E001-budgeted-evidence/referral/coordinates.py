"""RF07. Diagnostic only, allow the original sheet size when interpreting an otherwise invalid range."""
from collections import Counter
import numpy as np
from common import expired,save
from pointqa.boxrules import parse_box,center,evaluate,area
from referral.detail import detail
from referral.panel import SIDE,TILE
from referral.score import load,place
from scorecard import parents,table


def score(d,out,arm,j):
    truth=d["items"][j]["boxes"]
    p=[]
    for side in (0,1):
        item=out["layouts"][j^side]["arms"][arm]["answers"][j]
        small,sbox=parse_box(item["raw"],item["stop"],TILE)
        large,lbox=parse_box(item["raw"],item["stop"],SIDE)
        x,y=center(lbox) if lbox is not None else (np.nan,np.nan)
        a,b=center(sbox) if sbox is not None else (np.nan,np.nan)
        old=place(truth,side)
        wrong=place(truth,1-side)
        r=dict(small=small,large=large,valid=int(sbox is not None),ext=int(lbox is not None),x=x,y=y,
            tile=int(lbox is not None and int(x>=.5)==side and .25<=y<.75),
            lc=evaluate(sbox,truth)[0],gc=evaluate(lbox,old)[0],other=evaluate(lbox,wrong)[0],
            area=area(sbox),whole=int(area(sbox)>.8),
            near=int(.4<=a<.6 and .4<=b<.6),
            center_hit=evaluate((.45,.45,.55,.55),truth)[0])
        p.append(r)
    return p


def group(arm,data):
    pairs=[score(d,z,arm,j) for d,z in data for j in (0,1)]
    rows=[]
    for g in ("all","left","right"):
        flat=[x for lr in pairs for s,x in enumerate(lr) if g=="all" or g==("left","right")[s]]
        counts=Counter(x["small"] for x in flat)
        cols={k:sum(x[k] for x in flat) for k in
               ("valid","ext","tile","lc","gc","other","center_hit","whole","near")}
        dx=np.array([r["x"]-l["x"] for l,r in pairs if l["ext"] and r["ext"]])*SIDE
        one=[x for x in flat if x["ext"]]
        rows.append(dict(arm=arm,group=g,n=len(flat),**cols,range_bad=counts["range"],
            schema_bad=counts["schema"]+counts["syntax"]+counts["non_json"],cap=counts["cap"],
            x=np.mean([t["x"] for t in one])*SIDE,y=np.mean([t["y"] for t in one])*SIDE,
            pairs=len(dx),dx_mean=dx.mean(),dx_median=np.median(dx),
            right=(dx>0).sum(),equal=(dx==0).sum(),left=(dx<0).sum(),over_half=(dx>TILE/2).sum()))
    return rows


def main():
    ids=parents()
    rows=[]
    collected=[]
    for part,raw,detail_ids in (("pilot",ids[1:2],ids[4:5]),("rest",ids[2:4],ids[5:7])):
        a=load([ids[0],*raw],part)
        z=detail(detail_ids,a,part)
        collected.append((part,[(d,z[d["uid"]]) for d,_ in a]))
    collected.append(("all",[v for _,t in collected for v in t]))
    for g,items in collected:
        for arm in ("local","repeat","coarse","fresh","global"):
            expired()
            rows.extend(dict(part=g,**t) for t in group(arm,items))
    table("coordinate.csv",rows)
    save("summary.json",dict(inputs=ids,n=len(collected[-1][1])))


if __name__=="__main__":
    main()
