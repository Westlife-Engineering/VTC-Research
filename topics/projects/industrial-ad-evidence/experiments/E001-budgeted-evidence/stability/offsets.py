"""W08. Compute displacements independently of tower readouts and label values."""
import math
import cv2 as cv
import numpy as np
from common import EXPAND,expired,save,product_rows
from evidence.verify import groups
from roles.data import load_rgb
from frontend.probe import gray,blur
from scorecard import parents,read,table


def population(p):
    assert p in EXPAND
    rows,_,_,refs=groups(p)
    old=product_rows(p,"extension",roles=("fit",))["fit"]
    assert len(refs)==8 and len(old)==16
    samples=old+rows
    assert len({r["group"] for r in refs+samples})==len(refs+samples)
    return refs,samples


def field(row):
    return blur(gray(np.asarray(load_rgb(row)),192),1)


def nearest(x):
    return int(math.copysign(math.floor(abs(x)+.5),x))


def moves(dx,dy,q=1):
    return [min(56,max(-56,q*nearest(t*3.5/q))) for t in (dx,dy)]


def displacement(field,refs):
    crop=field[32:160,32:160]
    options=[]
    for i,ref in enumerate(refs):
        m=cv.matchTemplate(ref,crop,cv.TM_CCOEFF_NORMED)
        _,v,_,(u,w)=cv.minMaxLoc(m)
        options.append((v,-np.hypot(u-32,w-32),-i,u-32,w-32))
    v,_,k,x,y=max(options)
    return dict(target=-k,peak=v,xy=[x,y],aligned=moves(x,y),grid=moves(x,y,28),
                canonical=moves(*options[0][-2:]))


def main():
    checks=[]
    for p in EXPAND:
        bank,queries=population(p)
        refs=[field(r) for r in bank]
        base={r["id"]:r for r in read(parents()[0],p+".json")}
        rows=[]
        for row in bank+queries:
            expired()
            data=displacement(field(row),refs)
            if row["id"] in base:
                ref=base[row["id"]]
                assert abs(ref["misfit_shift"]-(1-data["peak"]))<1e-7
                if p=="end_cap":
                    assert data["xy"]==[ref["x"],ref["y"]]
            rows.append(dict(id=row["id"],**data))
        assert rows[0]["canonical"]==[0,0]
        assert set(base)=={r["id"] for r in queries if not r["label"]}
        save(p+".json",rows)
        checks.append(dict(product=p,n=len(queries),normal_same=len(base),
                  queries_moved=sum(q["aligned"]!=[0,0] for q in rows[8:]),
                  queries_clipped=sum(max(map(abs,q["xy"]))>16 for q in rows[8:])))
    table("offsets.csv",checks)
    save("summary.json",dict(audit=checks,model="W06 centered NCC, translation only"))


if __name__=="__main__":
    main()
