"""V12a. Validate published offsets on the development segment only."""
from zipfile import ZipFile
import numpy as np
from common import OUT,parent_file,save,sha
from scorecard import read,parents,table
from mapfusion.subpixel import move
from subpatch.features import quantize

COUNTS = dict(bottle_cap=43,usb_adaptor=43,end_cap=106,tape=102,plastic_plug=107,audiojack=105)


def dev(z,name,count):
    # The stored matrices start with 16 statistics rows, then dev, then G02.
    # Decode only the dev slice. parent_file still verifies the complete binary digest.
    with z.open(name+".npy") as f:
        assert np.lib.format.read_magic(f)==(1,0)
        shape,order,dtype = np.lib.format.read_array_header_1_0(f)
        assert shape[0]>=16+count and not order and not dtype.hasobject
        stride = int(np.prod(shape[1:]))*dtype.itemsize
        f.seek(16*stride,1)
        buf = f.read(count*stride)
    return np.frombuffer(buf,dtype=dtype).reshape((count,*shape[1:]))


def main():
    root = parents()[0]
    index = read(root)["index"]
    assert set(index)==set(COUNTS) and set(index.values())==set(parents()[1:7])
    stats,w,b = [],[],[]
    for p,n in COUNTS.items():
        with np.load(parent_file(root,p+".model.npz")) as m:
            weight,bias = m["values3.weight"],m["values3.bias"]
        assert weight.shape==(384,4) and bias.shape==(4,)
        with ZipFile(parent_file(index[p],"real.npz")) as src:
            x = dev(src,"values",n)[:,:,0]
            where = dev(src,"sites",n)
        assert x.dtype==np.float16 and x.shape==(n,2,384)
        pred = (x.reshape(-1,384).astype(float)@weight+bias).reshape(n,2,4)
        with ZipFile(parent_file(root,p+".pred.npz")) as target:
            assert np.array_equal(where,dev(target,"sites",n))
            for k,j in (("values3",0),("values3.scramble",2)):
                proposal = pred[:,:,j:j+2]
                d = abs(proposal-dev(target,k+".value",n))
                assert d.max()<1.e-12
                assert np.array_equal(move(where,20,quantize(proposal)),dev(target,k+".ix",n))
                stats.append(dict(product=p,model=k,dev=n,sites=2*n,max_error=float(d.max()),
                                  mismatched=0))
        w.append(weight)
        b.append(bias)
    weights,biases = np.stack(w),np.stack(b)
    np.savez_compressed(OUT/"readout.npz",weight=weights,bias=biases)
    table("V12-source.csv",stats)
    save("summary.json",dict(model=root,index=index,products=list(COUNTS),weights=sha(weights.tobytes()),
         bias=sha(biases.tobytes()),n=sum(COUNTS.values()),max_error=max(r["max_error"] for r in stats),
         rule="Use six unchanged heads, average in continuous coordinates, then clip and round."))


if __name__=="__main__":
    main()
