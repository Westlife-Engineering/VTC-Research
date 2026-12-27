"""OF00. Freeze six sets of independently varied defect name and frame half."""
from collections import Counter
from itertools import product
import json

from PIL import Image,ImageDraw

from amend.inventory import AXES,SEED,THRESHOLD,side
from common import OUT,expired,save,parent_file,read_jsonl,sha
from multitask.panel import rgb
from multitask.release import BOX,load,manifest
from scorecard import parents,read,table

SETS = {
    "bottle":("x","bottle rim",("broken_small","contamination"),("small break","contamination")),
    "metal_nut":("x","metal nut",("bent","color"),("bending","discoloration")),
    "tile":("x","tile",("glue_strip","gray_stroke"),("strip of glue","gray stroke")),
    "capsule":("y","capsule",("crack","squeeze"),("crack","squeezing deformation")),
    "carpet":("y","carpet",("hole","color"),("hole","discoloration")),
    "leather":("y","leather",("cut","fold"),("cut","fold"))
}
NUM = 3


def select(uid):
    h = read(uid)
    assert h["seed"]==SEED and h["threshold"]==THRESHOLD
    candidates = read_jsonl(parent_file(uid,"candidates.jsonl"))
    pool = [r for r in candidates if r["boxes"]==1 and not r["mf"] and not r["mu"]]
    out = []
    for c,(axis,obj,types,names) in SETS.items():
        for t,d in product((0,1),(0,1)):
            g = [r for r in pool if r["category"]==c and r["type"]==types[t] and r[axis]==d*2-1]
            assert len(g)>=NUM
            for i,u in enumerate(sorted(g,key=lambda z:z["ticket"])[:NUM]):
                out.append(dict(category=c,axis=axis,defect=t,where=d,order=i,ticket=u["ticket"],
                  area=u["largest"],gap=u["gap"+axis],word=u["word"],uid=u["id"],image=u["digest"]))
    assert len(out)==len({r["image"] for r in out})==len(SETS)*4*NUM
    return out


def export(selected):
    by = {r["id"]:r for r in manifest()}
    rows = []
    for r in selected:
        row = by[r["uid"]]
        assert row["sha256"]==r["image"]
        rows.append(dict(ticket=r["ticket"],category=r["category"],image=row["image"],reference=row["reference"],
            sha256=row["sha256"],reference_sha256=row["reference_sha256"]))
    return sorted(rows,key=lambda r:r["ticket"])


def queries(uid):
    h = read(uid)
    p = parent_file(uid,"queries.jsonl")
    assert h["inputs"] and h["queries"]==sha(p.read_bytes())
    items = read_jsonl(p)
    assert items==export(select(h["inputs"][0]))
    return items


def main():
    ids = parents()
    data = select(ids[0])
    jobs = export(data)
    by = {r["ticket"]:r for r in jobs}
    bbox = load("mmad_bbox.json",BOX)
    inventory = []
    for i,c in enumerate(SETS):
        g = [r for r in data if r["category"]==c]
        assert len(g)==4*NUM
        board = Image.new("RGB",(4*280,NUM*304),"white")
        draw = ImageDraw.Draw(board)
        for t in g:
            expired()
            z = bbox[t["uid"]]
            assert len(z["gt_boxes"])==1 and side(z,t["axis"])[0]==2*t["where"]-1
            im = rgb(by[t["ticket"]])
            assert im.size==(z["width"],z["height"])
            j = 2*t["defect"]+t["where"]
            a,b = 280*j,t["order"]*304
            im.thumbnail((276,276),Image.Resampling.LANCZOS)
            board.paste(im,(a+(280-im.width)//2,b+(280-im.height)//2))
            box = z["gt_boxes"][0]
            xy = [round((box[k]+box[k+2])*.5/imsize,2) for k,imsize in enumerate((z["width"],z["height"]))]
            draw.text((a+6,b+282),f"{c[:4]} {j}-{t['order']} loc={xy}",fill="black")
        board.save(OUT/(c+".jpg"),quality=90)
        inventory.append(dict(category=c,axis=g[0]["axis"],n=len(g),classes="/".join(SETS[c][2]),
                min_gap=min(r["gap"] for r in g),min_area=min(r["area"] for r in g),
                mean_area=sum(r["area"] for r in g)/len(g),max_area=max(r["area"] for r in g),
                words=sum(bool(r["word"]) for r in g)))
    table("panel.csv",inventory)
    for name,rows in (("queries",jobs),("labels",data)):
        with (OUT/(name+".jsonl")).open("x") as f:
            for v in rows:
                print(json.dumps(v,separators=(",",":"),allow_nan=False,ensure_ascii=False),file=f)
    save("summary.json",dict(inputs=ids,n=len(jobs),sets=SETS,seed=SEED,limit=NUM,threshold=THRESHOLD,
        queries=sha((OUT/"queries.jsonl").read_bytes()),labels=sha((OUT/"labels.jsonl").read_bytes())))


if __name__=="__main__":
    main()
