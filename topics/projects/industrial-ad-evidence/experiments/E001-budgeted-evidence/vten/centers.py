"""V11a. Apply DINO26a offsets at unchanged low peaks. Do not use masks."""
import numpy as np
from common import OUT,expired,parent_file,save
from crossdata.records import CATS,LOCK,V03,samples
from mapfusion.subpixel import displacement,move,SUB
from scorecard import parents,read,table
from vten.read_maps import view,SCALES


def main():
    src,manifest,prior,*maps = parents()[:7]
    info = read(src)
    assert manifest==V03 and info["manifest"]==LOCK
    assert read(prior)["sub"]==SUB==15
    assert set(maps)==set(info["index"].values())
    output = []
    for p in CATS:
        _,rows = samples(p)
        assert [r["id"] for r in rows]==read(src,p+".json")["ids"]
        for low,high in SCALES:
            expired()
            a,x,first = view(info["index"][p],low,rows,"g2")
            with np.load(parent_file(src,f"{p}.{low}.npz")) as z:
                assert np.array_equal(x,z["x"]) and np.array_equal(first,z["first"])
            n = low//14
            positions = {}
            for key,delta in displacement(a,first):
                if key not in ("zero","median","warm"):
                    continue
                positions[key] = move(first,n,delta)
                if key!="zero":
                    positions[key+"_away"] = move(first,n,-delta)
                d = delta[16:]
                output.append(dict(product=p,low=low,move=key,dev_peaks=2*len(d),
                    unchanged=(np.abs(d).sum(2)==0).sum(),mean_patch=np.linalg.norm(d,axis=2).mean()/SUB))
            for k in ("median","warm"):
                assert np.array_equal(positions[k]+positions[k+"_away"],2*positions["zero"])
            np.savez_compressed(OUT/f"{p}.{low}.npz",**positions)
    table("motion.csv",output)
    save("summary.json",dict(source=src,prior=prior,manifest=LOCK,sub=SUB,
         scales=SCALES,keys=list(positions),scope="First low patch positions only. No new scores."))


if __name__=="__main__":
    main()
