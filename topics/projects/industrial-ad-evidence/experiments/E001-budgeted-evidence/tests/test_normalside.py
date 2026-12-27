"""PE01a. Run from E001 via ./run. No model needed."""
from PIL import Image
import numpy as np

from common import OUT,save,sha
from scorecard import parents,read,table
from amend.panel import SETS
from normalside.panel import base
from normalside.edits import pair_set,center


def test_geometry():
    for axis in "xy":
        for phase in range(2):
            a,b = [center(axis,phase,s) for s in range(2)]
            d = int(axis=="y")
            assert a[d]+b[d]==392 and a[1-d]==b[1-d] and a[1-d]%28==phase*14


def test_polarity():
    for sign in (1,-1):
        im = Image.new("RGB",(392,392),"black" if sign==1 else "white")
        g = list(pair_set(im,"x"))
        assert len(g)==8 and all(r["amplitude"]*sign>0 for _,r in g)


def main():
    test_geometry()
    test_polarity()
    uid, = parents()
    rows = read(uid)["rows"]
    board = Image.new("RGB",(8*128,6*128))
    records = []
    for i,r in enumerate(rows):
        im = base(r)
        assert sha(im.tobytes())==r["resized"]
        g = list(pair_set(im,SETS[r["source"]][0]))
        assert len(g)==8 and len({x["digest"] for _,x in g})==8
        for j,(v,x) in enumerate(g):
            if not i%4:
                board.paste(v.resize((128,128)),(j*128,i//4*128))
            records.append(dict(i=i,source=r["source"],**x))
    assert len(records)==192
    board.save(OUT/"board.jpg",quality=96)
    table("edits.csv",records)
    save("summary.json",dict(inputs=[uid],records=records,
        error=max(abs(r["l2"]/r["target"]-1) for r in records)))


if __name__=="__main__":
    main()
