"""C13c. Freeze the crossed centres and shapes before examining masks."""
import json
import numpy as np
from common import OUT,save,expired,PRODUCTS,EXPAND,parent_file,read_jsonl
from scorecard import parents,read
from semanticpair.box import boxes,free,SHAPES,SIZE
from semanticpair.geometry import MAIN


def main():
    run=parents()[0]
    source=read(run)["source"]
    cfg=read(source)
    items={r["uid"]:r for r in read_jsonl(parent_file(run,"predictions.jsonl"))}
    assert len(items)==506
    with (OUT/"predictions.jsonl").open("x") as f:
        for p,h01 in zip(PRODUCTS+EXPAND,cfg["sources"],strict=True):
            expired()
            setup=read(h01,"protocol.json")
            assert setup["product"]==p
            raw=np.load(parent_file(h01,"maps.npy"),allow_pickle=False)
            for ix,uid in enumerate(setup["ids"]):
                if uid not in items:
                    continue
                r=items.pop(uid)
                assert r["product"]==p
                z=r["options"]["free20"]
                k=z["best"]
                rect=np.array(z["rect"])
                assert r["coords"]["free20.dynamic"]==rect[k].tolist()
                centres={}
                interior=True
                for anchor,i in (("Q",0),("A",k)):
                    u=rect[i]
                    c=(u[:2]+u[2:])*.5
                    alt,border=boxes(c)
                    assert np.array_equal(alt[i],u)
                    if not border:
                        assert np.abs((alt[:,:2]+alt[:,2:])*.5-c).max()<=.5
                    centres[anchor]=alt.tolist()
                    interior&=not border
                x=raw[ix,setup["channels"].index("20.raw.eight")].astype(float).reshape(14,14)
                other,l=free(x)
                extra=dict(raw_square=other[0].tolist(),raw_dynamic=other[l].tolist(),
                           peak_square=r["coords"][MAIN+".square"],peak_dynamic=r["coords"][MAIN+".dynamic"])
                entry=dict(id=uid,product=p,k=k,interior=bool(interior),centres=centres,extra=extra)
                print(json.dumps(entry,allow_nan=False),file=f)
    assert not items
    save("summary.json",dict(run=run,source=source,shape=SHAPES,size=SIZE,area=21316,n=506,
        interpretation="Q best square centre, A best joint centre. Cross with all shapes. Extra raw prior uses linear input."))
if __name__=="__main__":
    main()
