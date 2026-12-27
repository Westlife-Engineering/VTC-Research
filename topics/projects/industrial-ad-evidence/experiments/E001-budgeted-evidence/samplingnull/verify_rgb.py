"""ALIAS1. Verify collisions against the actual PIL RGB bytes and retain edit plans."""
from itertools import product
import sys
import numpy as np
import PIL
from common import PRODUCTS, EXPAND, OUT, expired, product_rows, save, sha
from roles.data import load_rgb
from scorecard import parents, read, table
from samplingnull.geometry import CAPS, HALF, LENGTH, MODES, SIDE, TEMPLATES, edit, plan, resize

HIGH = 784
DESIGN = tuple(product(range(len(TEMPLATES)),CAPS))


def main():
    resize_check = parents()[0]
    assert read(resize_check)["different"][str(SIDE)]["gpu"]==0
    p = sys.argv[1]
    assert p in PRODUCTS+EXPAND
    rows = product_rows(p,"trainfit",("trainfit",))["trainfit"]
    assert len(rows)==16
    logs = []
    plans = []
    count = 0
    for i,row in enumerate(rows):
        expired()
        im = load_rgb(row)
        image = np.asarray(im)
        lo = resize(im,SIDE).tobytes()
        hi = np.asarray(resize(im,HIGH)).astype(np.int16)
        plans.append([])
        for k,(template,cap) in enumerate(DESIGN):
            patch = plan(image,template,cap)
            plans[-1].append(patch)
            y,x,d = patch.astype(np.int64)
            meta = dict(product=p,id=row["id"],base=i,problem=k,template=template,cap=cap,
                support=(d!=0).sum(),length=(d[:,HALF]>0).sum(),mean=d[:,HALF].mean(),
                source_energy=3*(d**2).sum(),plan=sha(patch.tobytes()),low=sha(lo))
            assert (d.sum(1)==0).all()
            for mode,new in zip(MODES,edit(image,patch,template),strict=True):
                a = resize(new,SIDE).tobytes()
                assert a==lo
                count+=len(a)
                b = resize(new,HIGH)
                diff = np.asarray(b).astype(np.int16)-hi
                energy = (diff.astype(np.int64)**2).sum()
                logs.append(dict(**meta,mode=mode,image=sha(new.tobytes()),high=sha(b.tobytes()),
                    high_energy=energy,changed=np.count_nonzero(np.any(diff!=0,axis=-1)),
                    high_peak=np.max(abs(diff)),residual=int(np.sum(diff))))
        print(p,i+1,len(logs),count,flush=True)
    arr = np.stack(plans)
    assert arr.shape==(16,len(DESIGN),3,LENGTH,2*HALF+1) and arr.dtype==np.int16
    assert count==len(rows)*len(DESIGN)*len(MODES)*3*SIDE**2
    np.save(OUT/"plans.npy",arr)
    table("cases.csv",logs)
    save("summary.json",dict(product=p,pillow=PIL.__version__,resize=resize_check,bases=len(rows),
        ids=[r["id"] for r in rows],templates=TEMPLATES,design=DESIGN,modes=MODES,low=SIDE,high=HIGH,
        bytes_compared=count,errors=0,plans=len(rows)*len(DESIGN),variants=len(logs),
        inactive=sum(int(r["length"]==0) for r in logs if r["mode"]=="line"),
        fully_active=sum(int(r["length"]==LENGTH) for r in logs if r["mode"]=="line"),
        scope="All 16 trainfit normals, fixed sites. Never use dev, cal, or defect labels."))


if __name__=="__main__":
    main()
