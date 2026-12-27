"""C11. One native rectangular RGB card, two independent side-by-side patches."""
import numpy as np
from PIL import Image

SIDES = (112,224)
AMPS = (1,3,6)
CODES = ("AB","BA","LR")
COLOUR = ("red","blue")
QUALITY = ("defective","normal")
LABELS = {"AB":("A","B"),"BA":("A","B"),"LR":("Left","Right")}
SIGN = {"AB":1,"BA":-1,"LR":1}
TEMP = (.5,1.,2.)


def prompt(word,code):
    assert word in COLOUR+QUALITY and code in CODES
    instruction = "Answer Left or Right only." if code=="LR" else (
        f"Answer {code[0]} for the left patch or {code[1]} for the right patch. Respond with A or B only.")
    return ("The two photos show surface patches side by side. Which patch looks more "+word+"? "+instruction)


def crop(rgb,ix):
    row,col = divmod(ix[0],14)
    assert row<13 and col<13 and ix==[ix[0]+j for j in (0,1,14,15)]
    small = rgb.convert("RGB").resize((392,392),Image.Resampling.BICUBIC)
    return small.crop((col*28,row*28,(col+2)*28,(row+2)*28))


def large(patch,side):
    assert patch.size==(56,56) and side in SIDES
    return np.asarray(patch.resize((side,side),Image.Resampling.BICUBIC)).astype(np.int16)


def render(x,offset):
    if offset is None:
        return x.astype(np.uint8)
    assert abs(offset)<=6 and x.min()>=0 and x.max()<=255
    # Gamut compression leaves 30 code values of room at either end.
    m = 30+(x.astype(np.int32)*195+127)//255
    z = m+offset*np.array([5,-1,-5])
    assert z.min()>=0 and z.max()<=255
    return z.astype(np.uint8)


def pair(a,b,offset,side):
    """offset refers to the first source, never to its side on the card."""
    x,y = large(a,side),large(b,side)
    u = render(x,offset)
    v = render(y,None if offset is None else -offset)
    return u,v


def card(u,v,order):
    assert order in (-1,1) and u.shape==v.shape and u.dtype==v.dtype==np.uint8
    return Image.fromarray(np.hstack((u,v) if order==1 else (v,u)))


def features(u,v):
    a = u.astype(np.float64)
    b = v.astype(np.float64)
    rgb = (a-b).mean((0,1))
    return dict(delta_rgb=rgb.tolist(),redblue=rgb[0]-rgb[2],
                y_code=float(rgb@np.array([.2126,.7152,.0722])),rms=float(np.sqrt(((a-b)**2).mean())))
