"""V13a: frozen D26b3 heads. Confirm the exact input construction on prior development rows."""
from zipfile import ZipFile
import numpy as np
from common import OUT,parent_file,save,sha
from mapfusion.subpixel import move
from subpatch.features import quantize
from subpatch.transfer import combine
from subpatch.online import neighborhoods
from scorecard import parents,read,table
from vten.source12 import COUNTS,dev

METHODS = ("joined.near","joined.all_shuffled")


def first16(z,k):
    with z.open(k+".npy") as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,order,dtype = np.lib.format.read_array_header_1_0(f)
        assert not order and not dtype.hasobject
        buf = f.read(16*int(np.prod(shape[1:]))*dtype.itemsize)
    return np.frombuffer(buf,dtype).reshape((16,*shape[1:]))


def stack(values,rgb,z,sites,n):
    tab = neighborhoods(n)
    v = z.reshape(len(z),-1)[np.arange(len(z))[:,None,None],tab[sites]]
    return combine(values,rgb,v)


def main():
    models,prior = parents()[:2]
    assert read(models)["source"]==prior
    index = read(prior)["index"]
    assert set(index.values())==set(parents()[2:8])
    saved = {k:[] for k in ("weight","bias")}
    stats = []
    for p,n in COUNTS.items():
        with ZipFile(parent_file(index[p],"real.npz")) as z:
            fit = first16(z,"field")
            pos = first16(z,"sites")
            s = np.take_along_axis(fit,pos,axis=1).astype(float).mean(1)
            raw = dev(z,"field",n)
            x = dev(z,"values",n)[:,:,0]
            rgb = dev(z,"rgb",n)
            where = dev(z,"sites",n)
        field = (raw.astype(float)-s.mean())/s.std()
        joined,med = stack(x,rgb,field,where,20)
        with np.load(parent_file(models,p+".models.npz")) as weights, ZipFile(parent_file(models,p+".pred.npz")) as target:
            assert np.array_equal(where,dev(target,"sites",n))
            assert np.array_equal(move(where,20,quantize(med.reshape(n,2,2))),dev(target,"median.ix",n))
            for suffix in saved:
                saved[suffix].append(np.stack([weights[k+"."+suffix] for k in METHODS]))
            for k in METHODS:
                v = (joined@weights[k+".weight"]+weights[k+".bias"]).reshape(n,2,2)
                diff = abs(v-dev(target,k+".value",n))
                assert diff.max()<1.e-10 and np.array_equal(move(where,20,quantize(v)),dev(target,k+".ix",n))
                stats.append(dict(product=p,model=k,dev=n,peaks=2*n,max_error=float(diff.max()),mismatched=0))
    data = {k:np.stack(v) for k,v in saved.items()}
    assert data["weight"].shape==(6,2,410,2) and data["bias"].shape==(6,2,2)
    np.savez_compressed(OUT/"readout.npz",**data)
    table("V13-source.csv",stats)
    save("summary.json",dict(model=models,prior=prior,methods=METHODS,products=list(COUNTS),
         hashes={k:sha(v.tobytes()) for k,v in data.items()},n=sum(COUNTS.values()),
         max_error=max(r["max_error"] for r in stats),coordinates_changed=0))


if __name__=="__main__":
    main()
