"""MB05: with two independent rows, a single row has no RGB information about agreement."""
from itertools import product
from PIL import Image
import numpy as np
from binding.panel import SIDE,CS,cells,stencil

XY=((3,3),(11,3),(3,11),(11,11))
FILL=((5,3),(9,3),(5,11),(9,11))
INK=((247,28,28),(28,68,247))
ROUTES={"both":(0,1,2,3),"top":(0,1),"bottom":(2,3),"left":(0,2),"right":(1,3),
        "diag":(0,3),"cross":(1,2),"outer":(),"single":(0,)}


def questions():
    qs=[]
    for task in ("top","bottom","same","different"):
        for col in ("red","blue"):
            if task in ("top","bottom"):
                stem=f"Which side of the {task} row has the {col} dot?"
                ans=["Left","Right"]
            else:
                relation="the same column" if task=="same" else "different columns"
                stem=f"Are the two {col} dots in {relation}?"
                ans=["Yes","No"]
            for order in (1,-1):
                qs.append(dict(task=task,color=col,order=order,answers=ans,
                            prompt=stem+" Answer "+" or ".join(ans[::order])+" only."))
    return qs


def label(q,u,v):
    red=1 if q["color"]=="red" else -1
    return dict(top=red*u,bottom=red*v,same=u*v,different=-u*v)[q["task"]]


def draw(rgb,u,v):
    out=rgb.copy()
    ink=stencil("large",1)
    assert out.shape==(SIDE,SIDE,3) and ink.sum()==400
    for (x,y),s in zip(XY,(u,-u,v,-v),strict=True):
        tile=out[(y-1)*28:(y+1)*28,(x-1)*28:(x+1)*28]
        tile[ink]=INK[int(s<0)]
    return Image.fromarray(out)


def layouts():
    actual=[cells(x,y) for x,y in XY]
    blank=[cells(x,y) for x,y in FILL]
    blocked=np.concatenate(actual+blank)
    assert len(set(blocked))==32
    grid=np.arange(196).reshape(14,14)[::2,::2].ravel()
    outer=np.setdiff1d(grid,blocked)
    assert len(outer)==41
    background=outer[np.linspace(0,len(outer)-1,33).round().astype(int)]
    out=dict(full=np.arange(196),grid=grid)
    for name,ids in ROUTES.items():
        actions=[actual[k] if k in ids else blank[k] for k in range(4)]
        out[name]=np.sort(np.concatenate([background]+actions))
        assert len(set(out[name]))==49
    return out
