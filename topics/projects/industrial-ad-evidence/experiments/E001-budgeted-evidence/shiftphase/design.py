"""D71. Six-product development-only source selection under fixed manifests."""
from blind.guard import COUNTS,PRODUCTS,PIN,selected
from common import ROOT
from scorecard import read

MODES=("mean","672","784")
SHIFTS=[("mirror",0,0)]+[("mirror",0,d) for size in (7,14,1,28) for d in (size,-size)]+[
    ("mirror",d,0) for d in (7,-7)]+[("edge",0,d) for d in (7,-7)]+[("frame",0,d) for d in (0,7,14,28)]

def sources(main):
    locked={}
    for stem in PIN:
        for row in selected(stem,(ROOT/"roles"/(stem+".jsonl")).read_bytes()):
            if row["role"] in ("dev","trainfit","extra"):
                locked[row["id"]]=row
    assert len(locked)==650
    bins={}
    for p,n in zip(PRODUCTS,COUNTS,strict=True):
        old=read(main,p+".json")
        ref=[locked[v] for v in old["refs"]]
        rows=[locked[v] for v in old["ids"][:16+n]]
        assert all(v["product"]==p for v in rows+ref)
        assert [v["role"] for v in ref+rows]==["extra"]*8+["trainfit"]*16+["dev"]*n
        bins[p]=(rows,ref)
    return bins
