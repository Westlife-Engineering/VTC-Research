import json
import numpy as np
from PIL import Image
from phrasebox.rules import parse,window,cover,paste,tokenize,GENERIC


def test_parse():
    text = json.dumps([dict(label="small blue stain",bbox_2d=[0,0,392,392])])
    def check(raw,stop="eos"):
        return parse(dict(raw=raw,stop=stop))
    for wrong in (text+text,text.replace("392","393"),text.replace("392","0"),
                  text.replace('"label"','"label":"other","label"'),text[1:-1],
                  '[{"bbox_2d":[0,0,392,392],"label":"spot"}]'):
        assert not check(wrong)
    assert not check(text,"cap")
    raw = "```json\n"+text+"\n```"
    r = check(raw)
    assert r["center"]==(.5,.5) and r["label"]=="small blue stain"
    assert raw.startswith(r["prefix"]+r["label"])
    class Char:
        def encode(self,x,**kw):
            return list(x)
    prefix,tails = tokenize(Char(),dict(**r,tokens=list(raw)))
    assert tails==[list(r["label"]),list(GENERIC)] and prefix==list(r["prefix"])


def test_paste():
    rect = window((0,1))
    assert rect==(0,280,112,392) and window((.5,.5))==(140,140,252,252)
    assert cover(rect,(0,.8,.2,1))==1 and cover(rect,(.5,.5,1,1))==0
    a,b = [Image.new("RGB",(392,392),v) for v in ("black","white")]
    normal,ring = [np.asarray(paste(a,b,rect,flag))[:,:,0] for flag in (False,True)]
    assert not normal[:280].any() and not normal[:,112:].any()
    assert normal[336,56]==255 and not ring[336,56]
    assert np.array_equal(normal[:294],ring[:294]) and (normal>=ring).all()
    assert paste(b,b,rect).tobytes()==b.tobytes()


def test_measure():
    from phrasebox.score import measure
    def row(v,g):
        return dict(original=v,generic=g,pred=[1]*len(v))
    m = measure({"base":row([-1,-2],[-2]),"mask":row([-4,-3],[-1]),"same":row([-2,-3],[-3])})
    assert m["mask"]==dict(orig=2.,generic=-1.,net=3.)
    assert m["same"]["net"]==m["base"]["net"]==0.
