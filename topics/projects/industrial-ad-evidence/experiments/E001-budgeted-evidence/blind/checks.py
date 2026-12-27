"""Label-free acceptance checks for the two anonymous prediction receipts."""
import math
import numpy as np
from blind.guard import require,stable,SIZES,check_panel


def real(v):
    return type(v) is float and math.isfinite(v)


def anchors(proof):
    require(set(proof)=={"train","history","cuts"},"anchor fields")
    blocks = []
    for label in ("train","history"):
        rows = proof[label]
        require(len(rows)==16 and all(len(q)==2 and all(real(x) and 0<=x<=65025 for x in q)
                                    for q in rows),"malformed normal scores")
        blocks.append(np.array(rows))
    train,history = blocks
    z = (history-train.mean(0))/np.maximum(1e-8,train.std(0))
    expected = [float(z[:,1].max()),float(np.clip(z.mean(1),z[:,0]-1.5,z[:,0]+1.5).max())]
    require(stable(proof["cuts"])==stable(expected),"anchor mismatch")
    return expected


def prediction(a,b,cuts,code):
    require(set(a)=={"ticket","fixed","adaptive"} and set(b)==set(a)|{"oracle"},"prediction fields")
    require(a["ticket"]==b["ticket"]==code,"wrong anonymous order")
    require(all(stable(a[k])==stable(b[k]) for k in a),"inconsistent reverse replay")
    f,u,o = a["fixed"],a["adaptive"],b["oracle"]
    require(set(f)=={"y","alert"} and set(u)==set(o)=={"x","y","call","alert"},"model fields")
    x,y = o["x"],o["y"]
    require(real(x) and real(y) and real(f["y"]) and real(u["x"]) and
            all(type(v["alert"]) is bool for v in (f,u,o)) and
            type(u["call"]) is type(o["call"]) is bool,"prediction types")
    t0,t = cuts
    called = not (x+1.5<=t or x-1.5>t)
    require(o["call"]==u["call"]==called and f["y"]==y and u["x"]==x,"action mismatch")
    require((real(u["y"]) and u["y"]==y) if called else u["y"] is None,"unexpected unobserved score")
    full = max(x-1.5,min((x+y)/2,x+1.5))
    require(f["alert"]==(y>t0) and o["alert"]==u["alert"]==(full>t),"alarm mismatch")


def validate(panel,online,reverse):
    check_panel(panel)
    n = sum(SIZES)
    merged = {}
    for batch,one,two in zip(panel,online,reversed(reverse),strict=True):
        require(set(one)==set(two)=={"batch","anchors","predictions"},"bundle fields")
        require(batch["batch"]==one["batch"]==two["batch"],"wrong batch")
        require(stable(one["anchors"])==stable(two["anchors"]),"order-dependent anchors")
        cuts = anchors(one["anchors"])
        for code,a,b in zip(batch["items"][n:],one["predictions"],reversed(two["predictions"]),strict=True):
            prediction(a,b,cuts,code)
            merged[code] = dict(fixed=a["fixed"]["alert"],adaptive=a["adaptive"]["alert"],
                                call=a["adaptive"]["call"])
    require(len(merged)==506,"incomplete score set")
    return merged
