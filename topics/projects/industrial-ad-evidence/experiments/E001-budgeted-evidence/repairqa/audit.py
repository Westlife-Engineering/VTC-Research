"""NQ01. Unlabelled visual inventory review first, then join back mask fields and MMAD words."""
from collections import Counter
from itertools import product

from PIL import Image
from common import OUT,expired,save,sha
from identical.count import split
from locofields.data import fields,queries,index,load_rgb
from locofields.freeze import dump
from scorecard import parents

PARTS=("long_screw","short_screw","nut","washer")


def select(run):
    bag=[d for d in fields(run) if d["category"]=="screw_bag"]
    keep=[d for d in bag if d["attributes"].get("part") in PARTS and abs(d["attributes"]["delta"])==1]
    assert len(keep)==48 and Counter((r["attributes"]["part"],r["attributes"]["delta"]) for r in keep)==Counter(
                 {k:6 for k in product(PARTS,(-1,1))})
    assert all(d["kind"]=="logical_anomalies" and d["status"]=="abnormal" and
               len(d["names"])==len(d["masks"])==1 for d in keep)
    standard=[d for d in bag if d["kind"]=="good"][:4]
    assert len(standard)==4 and all(d["status"]=="normal" for d in standard)
    return standard,keep


def main():
    ids=parents()
    normals,keep=select(ids[0])
    q={d["ticket"]:d for d in queries(ids[0])}
    context=[]
    for j,d in enumerate(normals+keep):
        expired()
        row=q[d["ticket"]]
        if j%4==0:
            page=Image.new("RGB",(1200,1000),(225,225,225))
        with load_rgb(row) as im:
            im.thumbnail((596,496),Image.Resampling.LANCZOS)
            page.paste(im,((j%2)*600+(600-im.width)//2,(j//2%2)*500+(500-im.height)//2))
        if j%4==3:
            page.save(OUT/f"view{j//4:02d}.jpg",quality=94)
        if j<4:
            continue
        side=index()[d["ticket"]]
        qs=side["questions"]
        txt=split(qs[3]) if len(qs)>3 else ("",(),"")
        m,=d["masks"][0]["labels"]
        assert m["name"]==d["name"] and m["name"]=="1_"+("additional_" if d["attributes"]["delta"]==1 else "missing_")+d["attributes"]["part"]
        context.append(dict(sequence=j-3,ticket=d["ticket"],part=d["attributes"]["part"],delta=d["attributes"]["delta"],
                      code=m["value"],mf=d["mf"],mu=d["mu"],stem=txt[0],answer=txt[2],
                      task=qs[3]["task"] if len(qs)>3 else ""))
    truth=dump("context",context)
    save("summary.json",dict(inputs=ids,panels=13,n=len(keep),normal=[r["ticket"] for r in normals],
                       digest=dump("inputs",[q[d["ticket"]] for d in keep]),context=truth))


if __name__=="__main__":
    main()
