"""PK00a. Keep the actual emitted prefix and exclude coordinate tokens from the score."""
import json
import re

import numpy as np
from PIL import Image
from pointqa.boxrules import unique,parse_box,center

SIDE = 392
WIDTH = 112
EDGE = 14
GENERIC = "a visible defect"


def parse(answer):
    raw = answer["raw"]
    if answer["stop"]!="eos":
        return None
    fenced = re.fullmatch(r"\s*```(?:json)?\s*([\s\S]*?)\s*```\s*",raw)
    try:
        data = json.loads(fenced[1] if fenced else raw,object_pairs_hook=unique)
    except ValueError:
        return None
    if not (type(data)==list and len(data)==1 and type(data[0])==dict and
            list(data[0])==["label","bbox_2d"]):
        return None
    label = data[0]["label"]
    if not (type(label)==str and label.strip()):
        return None
    data[0]["label"] = "defect"
    _,box = parse_box(json.dumps(data),"eos")
    match = re.search(r'"label"\s*:\s*"([^"\\]+)"',raw)
    if not box or not match or match[1]!=label:
        return None
    return dict(label=label,box=box,prefix=raw[:match.start(1)],center=center(box))


def window(xy):
    x,y = [min(SIDE-WIDTH,max(0,round(v*SIDE-WIDTH/2))) for v in xy]
    return (x,y,x+WIDTH,y+WIDTH)


def cover(rect,box):
    x,y,u,v = rect
    a,b,c,d = [w*SIDE for w in box]
    return max(0,min(u,c)-max(x,a))*max(0,min(v,d)-max(y,b))/((c-a)*(d-b))


def paste(im,normal,rect,ring=False):
    assert im.size==normal.size==(SIDE,SIDE) and im.mode==normal.mode=="RGB"
    assert rect[2]-rect[0]==rect[3]-rect[1]==WIDTH
    i = np.arange(WIDTH)
    dist = np.minimum(i,WIDTH-1-i)
    depth = np.minimum.outer(dist,dist)
    a = np.minimum(1,(depth+.5)/EDGE)
    if ring:
        # Same exterior, then fade back to the original over the next 14 px.
        a = np.minimum(a,np.clip((2*EDGE-depth-.5)/EDGE,0,1))
    alpha = Image.fromarray(np.rint(a*255).astype("uint8"))
    result = im.copy()
    result.paste(normal.crop(rect),rect,alpha)
    return result


def tokenize(tokenizer,report):
    def encode(x):
        return tokenizer.encode(x,add_special_tokens=False)
    p = encode(report["prefix"])
    tails = []
    for phrase in (report["label"],GENERIC):
        seq = encode(report["prefix"]+phrase)
        assert seq[:len(p)]==p and len(seq)>len(p)
        tails.append(seq[len(p):])
    assert report["tokens"][:len(p)+len(tails[0])]==p+tails[0]
    return p,tails
