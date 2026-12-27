"""PP02. Which edges change, which states match and where does the digit preference shift?"""
import torch
from statistics import mean
from batchisolate.mask import MODES, mask
from batchisolate.score import panels, margin, digit, gain
from batchlogic.design import edges
from batchlogic.swap import ARMS, ORDERS
from common import save
from scorecard import parents, read, table
from temporalqa.freeze import COLORS, restore


def count(width):
    n = 3*(width+2)+55
    x = torch.arange(n)
    start = 5
    i = x-start
    group = i//(width+2)
    image = (group>=0)&(group<3)
    boundary = image & ((i%(width+2)==0) | (i%(width+2)==width+1))
    picture = image & ~boundary
    joint, partial, separate = [mask(n,start,width,m) for m in MODES]
    assert (joint >= partial).all() and (partial >= separate).all()
    def earlier(q,k):
        return q[:,None]&k[None,:]&(group[:,None]>group[None,:])
    assert torch.equal(joint!=partial,earlier(picture,picture))
    added = [earlier(q,k) for q,k in ((boundary,picture),(picture,boundary),(boundary,boundary))]
    assert torch.equal(partial!=separate,torch.stack(added).any(0))
    return dict(width=width, vv=int((joint!=partial).sum()), bv=int(added[0].sum()),
                vb=int(added[1].sum()), bb=int(added[2].sum()))


def shifts(panel, prev):
    for j in range(3):
        pairs = []
        for c in COLORS:
            for x,y,i in edges():
                for order in ORDERS:
                    if order.index(str(i+1)) == j:
                        pairs.append(tuple((p[c,x][order][j],p[c,y][order][j]) for p in (prev,panel)))
        assert len(pairs) == 36
        d1,d2 = [[margin(b[t])-margin(a[t]) for a,b in pairs] for t in (0,1)]
        changes = [(digit(u),digit(v)) for a,b in pairs for u,v in zip(a,b,strict=True)]
        assert all(None not in pair for pair in changes)
        yield dict(position=j+1, **gain([tuple(digit(u)=="1" and digit(v)=="2" for u,v in pair) for pair in pairs]),
                   one=sum(v=="1" for u,v in changes),to_one=changes.count(("2","1")),to_two=changes.count(("1","2")),
                   one_delta=round(mean(d1),4),two_delta=round(mean(d2),4),
                   common=round((mean(d2)+mean(d1))/2,4),response=round(mean(d2)-mean(d1),4))


def main():
    ids = parents()
    freeze,swap,uid,score = ids[:4]
    assert read(score)["inputs"][:3] == ids[:3]
    panel = panels(freeze,swap,uid)
    data = restore(uid,"outputs")
    targets = restore(freeze,"targets")
    states = {(t["color"],t["record"]):r["states"] for t,r in zip(targets,data,strict=True)}
    changed = []
    for a in ARMS:
        assert all(len({s[a][m][0] for m in MODES})==1 for s in states.values())
        for m in MODES:
            for which in ("earlier","self","later"):
                ds = [states[c,x][a][m][j] != states[c,y][a][m][j] for c in COLORS for x,y,i in edges()
                      for j in range(3) if ("earlier" if i<j else "self" if i==j else "later")==which]
                assert len(ds)==36
                if which=="later" or (which=="earlier" and m=="segment"):
                    assert not any(ds)
                changed.append(dict(arm=a,mode=m,replaced=which,n=len(ds),changed=sum(ds)))
    table("shifts.csv",[dict(arm=a,prev=p,mode=m,**row) for a in ARMS
          for p,m in (("joint","visual"),("visual","segment"),("joint","segment"))
          for row in shifts(panel[a,m],panel[a,p])])
    save("summary.json",dict(inputs=ids,first_match=48,states=changed,blocked=[count(w) for w in (49,196)]))


if __name__ == "__main__":
    main()
