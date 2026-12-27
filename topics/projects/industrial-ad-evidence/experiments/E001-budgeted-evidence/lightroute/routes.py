"""RC01. Fixed NH01 layout optimizer on D45a co-located B3 scores."""
import numpy as np

from attentionqa.mass import representation
from common import parent_file
from crossdata.records import CATS,LOCK,samples
from lightroute.design import D45,LIGHTS,groups
from reallocateqa.automatic import BLOCKS,decide
from reallocateqa.measure import pooling
from reallocateqa.plan import pieces
from scorecard import read


def layout(scores):
    assert scores.shape==(784,) and np.isfinite(scores).all()
    gain = scores.reshape(7,4,7,4).max((1,3)).astype(np.float64).ravel()
    return decide(gain,gain[BLOCKS].sum(1))


def routes(part):
    assert read(D45)["manifest"]==LOCK
    output = {}
    for product in CATS:
        _,rows = samples(product)
        assert read(D45,product+".json")["ids"]==[r["id"] for r in rows]
        with np.load(parent_file(D45,product+".npz")) as z:
            scores = z["b3"]
            assert scores.shape==(len(rows),784)
            np.testing.assert_array_equal(z["live98.cells"],np.argsort(-scores,axis=1,kind="stable")[:,:98])
        def one(source):
            i,r = source
            assert i>=16 and rows[i]==r
            return dict(source=r["id"],**layout(scores[i]))
        for split,pair,donor in groups(product):
            if split!=part:
                continue
            for i,l in enumerate(LIGHTS):
                output[pair[l][1]["id"]] = dict(own=one(pair[l]),cross=one(pair[LIGHTS[1-i]]),other=one(donor[l]))
    return output


def compress(v,plans):
    out = {"mean":representation(v,"mean")}
    for name in ("own","cross","other"):
        (detail,repeat),ix,area = pooling(v,pieces(plans[name],"hot"))
        assert sorted(area.tolist())==[1]*16+[4]*29+[16]*4
        out[name] = (detail,ix)
        if name=="own":
            control = repeat,ix
    out["repeat"] = control
    return out
