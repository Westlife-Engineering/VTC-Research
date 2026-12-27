"""ALIAS3a. Reference-selected sites and signed edit controls."""
import numpy as np
import PIL
from common import PRODUCTS, EXPAND, OUT, expired, product_rows, save, sha
from roles.data import load_rgb
from scorecard import parents, read, table
from samplingnull.geometry import HALF, LENGTH, SIDE, feasible, resize
from samplingnull.verify_rgb import HIGH
from samplingnull.signed import PLANS, MODES3, choose, generate, signed_images, signs3


def main():
    old = parents()[0]
    p = read(old)["product"]
    assert p in PRODUCTS+EXPAND
    rows = product_rows(p,"trainfit",("trainfit",))["trainfit"]
    refs = product_rows(p,"extra",("extra",))["extra"]
    assert len({r["id"] for r in rows+refs})==24
    assert read(old)["ids"]==[r["id"] for r in rows]
    sites = choose([load_rgb(r) for r in refs])
    print(p,sites,flush=True)
    plans = []
    data = []
    tests = []
    compared = 0
    for i,row in enumerate(rows):
        expired()
        clean = load_rgb(row)
        image = np.asarray(clean)
        low = resize(clean,SIDE).tobytes()
        high = np.asarray(resize(clean,HIGH)).astype(int)
        patchlist = []
        for j,(site,cap) in enumerate(PLANS):
            expired()
            patch = generate(image,sites[site],cap)
            y,x,d = patch.astype(int)
            y0,x0,m = feasible(image,*sites[site][:3],cap)
            assert np.array_equal(y0,y[:,0]) and np.array_equal(x,x0)
            assert (d[:,HALF]>=m[:,HALF]).all()
            patchlist.append(patch)
            nums = dict(product=p,base=i,id=row["id"],site=site,cap=cap,problem=j,plan=sha(patch.tobytes()),
                        low=sha(low),source_energy=3*(d**2).sum(),source_l1=3*abs(d).sum(),
                        length=(d[:,HALF]>0).sum(),old_length=(m[:,HALF]>0).sum(),cap_rows=(d[:,HALF]==cap).sum(),
                        center=d[:,HALF].mean(),old_center=m[:,HALF].mean(),area=(d!=0).sum())
            tests.append(nums)
            for (mode,rgb),sign in zip(signed_images(image,patch,site),signs3(site),strict=True):
                b = resize(rgb,SIDE).tobytes()
                assert b==low
                compared+=len(b)
                a = resize(rgb,HIGH)
                diff = np.asarray(a).astype(int)-high
                data.append(dict(**nums,mode=mode,image=sha(rgb.tobytes()),high=sha(a.tobytes()),
                    high_energy=(diff**2).sum(),high_l1=abs(diff).sum(),high_peak=abs(diff).max(),
                    signed_center=sign@d[:,HALF],center_energy=3*(d[:,HALF]**2).sum(),
                    signed_pixels=3*(sign[:,None]*d).sum(),changed=np.any(diff!=0,axis=-1).sum()))
        plans.append(patchlist)
        print(p,i+1,len(data),sum(int(r["length"]==LENGTH) for r in tests),flush=True)
    assert compared==len(rows)*len(PLANS)*len(MODES3)*SIDE**2*3
    assert all(r["signed_pixels"]==0 for r in data)
    np.save(OUT/"plans.npy",np.stack(plans))
    table("cases.csv",data)
    table("tests.csv",tests)
    save("summary.json",dict(product=p,old=old,pillow=PIL.__version__,bases=len(rows),sites=sites,
        ids=[r["id"] for r in rows],refs=[r["id"] for r in refs],design=PLANS,modes=MODES3,
        low=SIDE,high=HIGH,bytes_compared=compared,errors=0,plans=len(tests),variants=len(data),
        inactive=sum(int(r["length"]==0) for r in tests),fully_active=sum(int(r["length"]==LENGTH) for r in tests),
        old_full=sum(int(r["old_length"]==LENGTH) for r in tests),
        scope="Four fixed sites per product from maximum usable code range in reference images only."))


if __name__=="__main__":
    main()
