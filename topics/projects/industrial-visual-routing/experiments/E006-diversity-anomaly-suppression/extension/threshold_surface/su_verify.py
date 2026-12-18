"""Recover P31's observed crossing lines, with their own per-product concentration cut."""
import time
import numpy as np
import su_grid as h

def witnesses(tag,cuts):
    box={}
    for j,(a,c,mode,u)in enumerate(h.g.SETTINGS):
        if a==tag and c==h.CP and mode=='absolute':
            box.setdefault(int(np.searchsorted(cuts,u)),[]).append(h.g.NAMES[j])
    return box


def compare(x,rec,key,grid):
    take=['joint','line','state','counts','drop_fp','drop_both']
    take.extend(d+s for d in h.DS for s in ('_counts','_rank'))
    take.extend(d+'_minimum'for d in (h.V,h.M))
    old=h.pre.read(key,rec,take)
    h.require(np.array_equal(grid,old['joint']),'risk projection')
    for j,v in enumerate(h.LINES):
        a=x['line']==j
        b=old['line']==v
        h.require(a.sum()==b.sum(),'P31 point count')
        for field in take[2:]:
            if field=='counts':
                for k,n in enumerate(h.FIELDS):
                    h.require(x['counts'][0,j,k]==old['counts'][v,h.g.PANEL.index(n)],'P31 margin '+n)
            elif field.endswith(('_rank','_minimum')):
                h.require(np.allclose(x[field][a],old[field][b],atol=h.g.TOL,rtol=0.),'P31 ranks '+field)
            else:
                h.require(np.array_equal(x[field][a],old[field][b]),'P31 value '+field)


def smoke():
    h.install()
    data=h.inputs()
    _,pre=h.pre.check()
    cp=data[2][h.CP][0]
    print(h.RISK,len(cp),[len(data[2][k][0])for k in h.RISK],'anchors',flush=True)
    for tag in h.RISK[::-1]:
        start=time.time()
        grid=data[2][tag][0]
        pins=witnesses(tag,cp)
        products={d:h.Library(data,tag,d) for d in h.DS}
        cases=(0,int(np.searchsorted(cp,.435696935861624)),len(cp)-1)
        for u in cases:
            for lib in products.values():
                lib.update(cp[u])
            out=h.reduce_state(products,grid,u)
            for key in pins.get(u,[]):
                compare(out,pre,key,grid)
            print(tag,u,len(out['line']),pins.get(u,[]),round(time.time()-start,3),flush=True)
        start=time.time()
        n=0
        for u in range(cases[1]-50,cases[1]+1):
            for lib in products.values():
                lib.update(cp[u])
            out=h.reduce_state(products,grid,u)
            n+=len(out['line'])
            if u in pins:
                for key in pins[u]:
                    compare(out,pre,key,grid)
        print(tag,'sliding',n,round(time.time()-start,3),flush=True)

if __name__=='__main__':
    smoke()
