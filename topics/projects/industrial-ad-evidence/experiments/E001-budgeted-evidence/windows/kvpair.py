"""L14: reconcile compressed and full context controls at object level."""
import numpy as np
from common import EXPAND, PRODUCTS, parent_file, save
from evidence.verify import groups
from scorecard import parents,read,table
from windows.ablate_score import sensitivity
from vision.analyze import reduce


def main():
    run,=parents()
    results=[]
    for p,source in read(run)["index"].items():
        meta=read(source)
        assert p==meta["product"] and not meta["pilot"]
        c=read(source,"protocol.json")
        old=read(c["match"],p+".json")
        new=read(run,p+".json")
        rows,h,g,ref=groups(p)
        assert new["ids"]==old["ids"]==[r["id"] for r in rows+h]
        assert [r["id"] for r in ref]==c["references"]
        delta=np.load(parent_file(source,"maps.npy"),allow_pickle=False)
        v=dict(zip(c["channels"],delta.transpose(1,0,2),strict=True))
        assert all(reduce(x,6).tolist()==new["values"][a] for a,x in v.items())
        pos,neg=g["pos"],g["neg"]
        dev=np.r_[pos,neg]
        def alerts(z):
            return z[dev]>z[:16].max()
        def g02(z):
            return np.sign(z[g["ix"]]-z[len(rows):])
        def picks(z):
            return np.sort(np.argsort(-z,axis=1,kind="stable")[:,:6])
        for arm in ("cache","compress"):
            base=old["values"]["normal.23.mix"] if arm=="cache" else new["values"]["repeat"]
            a=np.array(new["values"][arm])
            b=np.array(base)
            info=sensitivity(a,b,g)
            entry=dict(product=p,n=meta["n"],arm=arm,peak_raw=meta["max_abs"][arm],**info,
                       changed_g02=int((g02(a)!=g02(b)).sum()),changed_refit=int((alerts(a)!=alerts(b)).sum()),
                       peak_all=float(np.max(abs(a-b))),changed_top6=None)
            if arm=="compress":
                entry["changed_top6"]=int(np.any(picks(v["repeat"][dev])!=picks(v[arm][dev]),axis=1).sum())
            else:
                assert entry["peak_all"]<1e-12
            results.append(entry)
    total=[]
    for arm in ("cache","compress"):
        data=[r for r in results if r["arm"]==arm]
        assert {r["product"] for r in data}==set(PRODUCTS+EXPAND)
        record=dict(arm=arm)
        for k in "n n_dev reversal ties alert_changes changed_g02 changed_refit".split():
            record[k]=sum(d[k] for d in data)
        for k in "peak_raw peak_all".split():
            record[k]=max(d[k] for d in data)
        record["changed_top6"]=sum(d["changed_top6"] for d in data) if arm=="compress" else None
        total.append(record)
    table("products.csv",results)
    table("all.csv",total)
    save("summary.json",dict(source=run,rows=total))


if __name__=="__main__":
    main()
