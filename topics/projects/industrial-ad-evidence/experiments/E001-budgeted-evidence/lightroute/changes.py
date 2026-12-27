"""Paired answer and logit contrasts. One key per scene and question."""
import numpy as np
from lightroute.design import LIGHTS


def match(rows,light,arm):
    subset = [r for r in rows if r["light"]==light and r["arm"]==arm]
    index = {(r["product"],r["group"],r["task"]):r for r in subset}
    assert len(index)==len(subset)
    return index


def effect(rows,old,new):
    a,b = match(rows,*old),match(rows,*new)
    assert set(a)==set(b)
    assert all(a[key]["y"]==b[key]["y"] for key in a)
    for target in ("side","positive","normal"):
        keys = [k for k,r in a.items() if target==
                ("side" if r["task"]!="D" else ("positive" if r["label"] else "normal"))]
        delta = np.array([(2*a[k]["y"]-1)*(b[k]["diff"]-a[k]["diff"]) for k in keys])
        yield dict(before_light=old[0],before=old[1],after_light=new[0],after=new[1],
                   task=target,n=len(keys),scenes=len({k[:2] for k in keys}),
                   gain=sum(a[k]["ok"]<b[k]["ok"] for k in keys),
                   loss=sum(a[k]["ok"]>b[k]["ok"] for k in keys),
                   flipped=sum(a[k]["choice"]!=b[k]["choice"] for k in keys),
                   margin_gain=int((delta>0).sum()),margin_loss=int((delta<0).sum()),
                   margin_delta=round(float(delta.mean()),5) if len(keys) else None,
                   absolute_delta=round(float(abs(delta).mean()),5) if len(keys) else None)


def contrasts(rows):
    for light in LIGHTS:
        for ref in ("full","mean","cross","other","repeat"):
            yield from effect(rows,(light,ref),(light,"own"))
    # Same plan as the image changes in the last two contrasts.
    for reg,shift in (("full","full"),("mean","mean"),("own","own"),("own","cross"),("cross","own")):
        yield from effect(rows,("regular",reg),("shift_2",shift))


def factorial(rows):
    # A,B,C,D in row-major order: illumination of RGB, then illumination of selector.
    a,b,c,d = [match(rows,*source) for source in
               (("regular","own"),("regular","cross"),("shift_2","cross"),("shift_2","own"))]
    assert a.keys()==b.keys()==c.keys()==d.keys()
    for target in ("side","positive","normal"):
        keys = [k for k,r in a.items() if target==
                ("side" if r["task"]!="D" else ("positive" if r["label"] else "normal"))]
        assert all(a[k]["y"]==b[k]["y"]==c[k]["y"]==d[k]["y"] for k in keys)
        values = np.array([[(2*t[k]["y"]-1)*t[k]["diff"] for k in keys] for t in (a,b,c,d)])
        A,B,C,D = values
        layout = (B-A+D-C)/2
        light = (C-A+D-B)/2
        own = (A+D-B-C)/2
        np.testing.assert_allclose(layout+light,D-A,atol=1e-10)
        u,v,w,z = np.array([[t[k]["choice"] for k in keys] for t in (a,b,c,d)])
        valid = (np.stack((u,v,w,z))>=0).all(0)
        def avg(x):
            return round(float(np.mean(x)),5)
        scenes = sorted({k[:2] for k in keys})
        def by_scene(x):
            return avg([np.mean([value for k,value in zip(keys,x,strict=True) if k[:2]==s]) for s in scenes])
        yield dict(task=target,n=len(keys),scenes=len(scenes),all_valid=int(valid.sum()),
                   same=int((valid & (u==v) & (w==z) & (u==w)).sum()),
                   layout_only=int((valid & (u!=v) & (u==w) & (v==z)).sum()),
                   light_only=int((valid & (u!=w) & (u==v) & (w==z)).sum()),
                   layout_abs=avg(abs(layout)),light_abs=avg(abs(light)),
                   layout_larger=int((abs(layout)>abs(light)).sum()),
                   light_larger=int((abs(layout)<abs(light)).sum()),
                   own_delta=avg(own),own_abs=avg(abs(own)),
                   scene_layout_abs=by_scene(abs(layout)),scene_light_abs=by_scene(abs(light)),
                   scene_own_delta=by_scene(own),
                   own_better=int((own>0).sum()),own_worse=int((own<0).sum()))
