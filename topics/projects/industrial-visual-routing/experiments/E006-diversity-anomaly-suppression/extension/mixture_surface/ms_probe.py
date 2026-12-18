"""Cross-check all native P39 concentration slices, including repeated cut states."""
import numpy as np
import ms_grid as h
from tm_test import slice_level


def witnesses(tag,cuts):
    box={}
    for i,u in enumerate(h.mixture.LEVELS):
        box.setdefault(int(np.searchsorted(cuts,u)),[]).append([tag,i])
    return box


def compare(cell,archive,label,axis):
    name,j=label
    row=h.mixture.read(archive,(name,0,h.mixture.WIDTH))
    h.require(np.array_equal(row['shared'],axis),'risk axis')
    reference=slice_level(row,len(axis),j)
    h.require(set(cell)==set(reference),'same schema')
    for k,v in cell.items():
        old=reference[k]
        if k=='u':
            h.require(len(old)==len(v)and np.all(old==j),'CP split')
        elif k.endswith(('_rank','_minimum')):
            h.require(v.shape==old.shape and np.allclose(v,old,atol=h.g.TOL,rtol=0.),'rank or omission '+k)
        else:
            h.require(np.array_equal(v,old),'P39 complete prior '+k)


def smoke():
    h.install()
    data=h.inputs()
    axes=h.axis_arrays(data)
    cp=axes[h.CP]
    n=0
    for name in h.RISK:
        products={d:h.Library(data,name,d)for d in h.DS}
        count=0
        pins=witnesses(name,cp)
        for u in sorted(pins):
            for lib in products.values():
                lib.update(cp[u])
            cell=h.reduce_state(products,axes[name],u)
            for tag in pins[u]:
                compare(cell,h.history(),tag,axes[name])
                count+=1
                n+=len(cell['state'])
        h.require(count==15,'prior coverage')
        print('witness',name,count,n,flush=True)
    print('verified all',n,flush=True)
    h.require(len(axes[h.CP])*sum(len(axes[name])for name in h.RISK)*len(h.LINES)==10757088000,'grid size')


if __name__=='__main__':
    smoke()
