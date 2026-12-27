"""NI02. Position-only changes to the exact same 144 input vectors."""
import numpy as np

ARMS=("mean","linear","left","middle","right","tight_mean","shift_all")
TASKS=("loc","class")
EFFECTS={
    "joint":("tight_mean","mean"),"visual":("left","mean"),"after":("tight_mean","left"),
    "before":("right","shift_all"),"translate":("shift_all","tight_mean"),
    "right_left":("right","left"),"middle_left":("middle","left"),"right_middle":("right","middle"),
    "row_gap":("linear","mean"),"centered":("middle","mean")}


def pilot(d):
    return d["rank"]%4==0


def positions(name,prefix,text):
    assert name in ARMS and prefix>0 and text>prefix
    full=np.arange(576).reshape(24,24)[::2,::2].reshape(-1)
    offsets=dict(left=0,middle=216,right=432,tight_mean=0,shift_all=432)
    if name=="mean":
        body=full
    elif name=="linear":
        body=np.rint(np.arange(144)*550/143).astype(int)
    else:
        body=np.arange(144)+offsets[name]
    before=np.arange(prefix)+(432 if name=="shift_all" else 0)
    after=np.arange(prefix,text)+(144 if name=="tight_mean" else 576)
    out=np.concatenate((before,prefix+body,after))
    assert len(out)==text+144 and (np.diff(out)>0).all()
    return out
