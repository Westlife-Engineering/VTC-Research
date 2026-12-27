"""OA00. Review natural images in anonymous ticket order before joining per-bag counts."""
from PIL import Image
from common import OUT,expired,save
from locofields.data import fields,queries,load_rgb
from locofields.freeze import dump
from scorecard import parents


def members(panel):
    rows=[d for d in fields(panel) if d["category"]=="screw_bag" and len(d["names"])==2]
    assert len(rows)==24 and len({d["sha256"] for d in rows})==24
    assert all(d["kind"]=="logical_anomalies" and d["status"]=="abnormal" for d in rows)
    return rows


def main():
    ids=parents()
    cases=members(ids[0])
    q={d["ticket"]:d for d in queries(ids[0])}
    rows=[q[d["ticket"]] for d in cases]
    assert list(x["ticket"] for x in rows)==sorted(x["ticket"] for x in rows)
    for i,r in enumerate(rows):
        expired()
        if i%4==0:
            canvas=Image.new("RGB",(1200,1000),(225,225,225))
        with load_rgb(r) as im:
            im.thumbnail((596,496),Image.Resampling.LANCZOS)
            canvas.paste(im,(600*(i%2)+(600-im.width)//2,500*(i//2%2)+(500-im.height)//2))
        if i%4==3:
            canvas.save(OUT/f"sheet{i//4}.jpg",quality=96)
    save("summary.json",dict(inputs=ids,n=len(rows),digest=dump("inputs",rows)))


if __name__=="__main__":
    main()
