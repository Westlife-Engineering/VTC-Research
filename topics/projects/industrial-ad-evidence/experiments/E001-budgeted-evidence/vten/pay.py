"""V10b. Count true pixels only after all coordinates have been archived."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
from pathlib import Path
import numpy as np
from PIL import Image
from common import OUT,expired,parent_file,save,sha
from crossdata.records import CATS,LOCK,V03,samples
from scorecard import parents,read,table
from vten.geometry import GEOMS,BUDGETS,Frame,budgets


def worker(p):
    src,check,manifest = parents()[:3]
    assert manifest==V03 and read(check)["source"]==src
    info = read(src)
    assert info["manifest"]==LOCK
    names,scales = info["outputs"],info["scales"]
    _,rows = samples(p)
    assert read(src,p+".json")["ids"]==[r["id"] for r in rows]
    dev = rows[16:]
    (h,w), = {(r["height"],r["width"]) for r in dev}
    masks = {}
    for r in dev:
        if not r["label"]:
            assert not r["mask_path"] and not r["mask_pixels"]
            continue
        raw = Path(r["mask_path"]).read_bytes()
        key = r["mask_sha256"]
        assert sha(raw)==key
        if key not in masks:
            with Image.open(BytesIO(raw)) as image:
                assert image.size==(w,h)
                masks[key] = np.nonzero(np.asarray(image.convert("L")))
        y,x = masks[key]
        assert len(y)==r["mask_pixels"]>0 and (len(y)*400<w*h)==bool(r["tiny"])
    locs = []
    for low,high in scales:
        with np.load(parent_file(src,f"{p}.{low}.npz"),allow_pickle=False) as val:
            locs.append([(low//14 if q=="first" else high//14,val[q][16:]) for q in names])
    cover = np.zeros((len(GEOMS),len(scales),len(dev),len(names),len(BUDGETS)),np.int32)
    for g,how in enumerate(GEOMS):
        frame = Frame(h,w,how)
        cache = {}
        for i,r in enumerate(dev):
            expired()
            if not r["label"]:
                continue
            key = r["mask_sha256"]
            y,x = masks[key]
            for s,loc in enumerate(locs):
                for j,(n,points) in enumerate(loc):
                    k = (key,n,*sorted(map(int,points[i])))
                    if k not in cache:
                        cache[k] = frame.covered(n,points[i],y,x)
                    cover[g,s,i,j] = cache[k]
        frame.clear()
    pixels = np.array([r["mask_pixels"] for r in dev],np.int64)
    assert (np.diff(cover,axis=-1)>=0).all() and (cover<=pixels[:,None,None]).all()
    assert (cover<=budgets(h,w)).all()
    np.savez_compressed(OUT/(p+".npz"),cover=cover,pixels=pixels)
    save(p+".json",dict(ids=[r["id"] for r in dev]))
    return dict(product=p,h=h,w=w,frames=len(dev),scenes=len({r["group"] for r in dev}),
                positives=int((pixels>0).sum()),unique_masks=len(masks),pairs=len(cache),
                **{f"area{a}":v for a,v in zip(BUDGETS,budgets(h,w),strict=True)})


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        stats = list(pool.map(worker,CATS))
    table("areas.csv",stats)
    src,check = parents()[:2]
    summary = read(src)
    save("summary.json",dict(source=src,check=check,outputs=summary["outputs"],scales=summary["scales"],
         axes=["geometry","scales","dev","outputs","budget"],geometry=GEOMS,budget=BUDGETS,
         manifest=LOCK,stats=stats))


if __name__=="__main__":
    main()
