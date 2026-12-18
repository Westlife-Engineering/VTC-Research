"""P34. Derive exact action identities and contiguous two-dimensional subsets."""
from argparse import ArgumentParser
from functools import lru_cache
import os
import numpy as np
import su_population as a
import su_boxes as rect
import su_points as points
from su_population import (ix, h, scan, pp, OUT, DS, REF, require, hashfile, run_dir)

ROOT = h.ROOT / 'ranges'
FILES = ('su_population.py','su_ranges.py','su_points.py','su_boxes.cpp','su_boxes.py',
         'test_su_boxes.py','../operations/paired_panels.py','../operations/axis_replay.py')
FLOORS = (-1,800,900,950,990,1000,1010,1020,1040,1050,1060)
COLUMNS = ('loc','slots','counts','route','n_high','n_upper','score','weak','radius','strict_width')


def finite(x):
    return float(x) if np.isfinite(x) else '-inf' if x < 0 else '+inf'


def midpoint(lo,hi):
    if not np.isfinite(lo):
        return hi if np.isfinite(hi) else 0.
    if not np.isfinite(hi):
        return np.nextafter(lo,hi)
    return (hi+lo)/2.


def simple(lo,hi):
    mid = midpoint(lo,hi)
    if not np.isfinite(lo) or not np.isfinite(hi):
        return mid
    for n in (1, 2, 4, 5, 10, 20, 40, 50, 100, 200, 400, 500, 1000, 2000, 5000, 10000, 100000, 1000000):
        j = int(np.floor(mid*n))
        for m in sorted((j,j+1), key=lambda x:abs(x/n-mid)):
            if lo < m/n <= hi:
                return m/n
    return mid


def position(r, z, line, u, t):
    axis = r.grid[2]
    ui, ti = np.searchsorted(axis[h.CP],u), np.searchsorted(axis[h.RISK[z]],t)
    index = z*len(axis[h.CP])+ui
    a,b = np.searchsorted(r.axis,[index,index+1])
    left,right = np.searchsorted(r.line[a:b],[line,line+1])+a
    ptr = left+np.searchsorted(r.state[left:right],ti)
    return int(ptr) if ptr < right and r.state[ptr] == ti else -1


def rectangles(r, z, line, idx):
    if not len(idx):
        return
    risk = h.RISK[z]
    u,t = r.grid[2][h.CP],r.grid[2][risk]
    for safety, eligible in [('full',idx), ('drop_both',idx[r.strong[idx]>0])]:
        for floor in FLOORS:
            ok = eligible[r.weak[eligible] > floor]
            if not len(ok):
                continue
            y,x = r.u[ok],r.state[ok]
            for metric,b in rect.boxes(u,t,y,x).items():
                a1,a2,b1,b2 = b
                ua,ub,ta,tb = rect.split(u,t,b)
                size = (a2-a1+1)*(b2-b1+1)
                p,q = np.searchsorted(y,[a1,a2+1])
                cells = ok[p:q][(x[p:q]>=b1)&(x[p:q]<=b2)]
                require(len(cells)==size and (r.weak[cells]>floor).all(), 'rectangle hole')
                v,g = simple(ua,ub),simple(ta,tb)
                i = position(r,z,line,v,g)
                require(i>=0 and np.any(cells==i) and ua<v<=ub and ta<g<=tb,'decimal representative')
                best = r.best(cells)
                row = dict(risk=risk,line=line,arm=h.labels()[line]['arm'],scope=safety,over=floor,method=metric,
                          eligible=len(ok),cells=size,u_bins=a2-a1+1,t_bins=b2-b1+1,
                          u_first=a1,u_last=a2,t_first=b1,t_last=b2,u_open=finite(ua),u_closed=finite(ub),
                          t_open=finite(ta),t_closed=finite(tb),du=finite(ub-ua),dt=finite(tb-ta),
                          area=finite((ub-ua)*(tb-ta)),minimum=int(r.weak[cells].min()),
                          maximum=int(r.weak[best]),median=float(np.median(r.weak[cells])),
                          routes=len(np.unique(r.route[cells])),scores=len(np.unique(r.shared[cells])),
                          best=best,simple=i,u=finite(v),t=finite(g),simple_min=int(r.weak[i]),
                          **{d:int(r.rates[i,j]) for j,d in enumerate(DS)})
                if metric=='area' and floor==1000:
                    print('box',risk,line,safety,size,(ua,ub,ta,tb),i,[v,g],row['simple_min'],
                          row['minimum'],row['maximum'],flush=True)
                yield row


def identities(r):
    require(not(set(x for x,_,_ in h.TRIPLES) & {k for row in h.TRIPLES for k in row[1:]}) and
            not(set(x for _,x,_ in h.TRIPLES) & {k for _,_,k in h.TRIPLES}), 'disjoint actions')
    keys, high = rect.high_codes(r.grid[2], h.RISK, h.SPLITS, h.CP, r.loc,h.EIDS)
    print('unused L/U/B',int((high==sum(len(r.grid[2][f"{h.CP}-{p}-{d}"])for p,d in h.SPLITS)).sum()),
          int((keys[:,2]==0).sum()),int((keys[:,2]==high).sum()),flush=True)
    first, index = pp.ordinal(keys)
    by_index = np.empty(len(first), np.int32)
    by_index[index[first]] = r.shared[first]
    require(np.array_equal(by_index[index],r.shared),'same actions imply same scores')
    print('identities',r.n,len(first),len(r.first),len(np.unique(index[r.weak>1000])),
          high.min(),high.max(),keys[:,2].min(),keys[:,2].max(),flush=True)
    return index,high,keys[:,2].astype(np.uint16)


def spec():
    return dict(sources={f:hashfile(h.HERE/f) for f in FILES}, boxes=rect.kernel()[1],
                parent=hashfile(run_dir(h.TAG)/'accepted.json'), index=ix.check(),
                paired={d:hashfile(run_dir(a.joint.tag(d))/'accepted.json') for d in DS},
                points={d:hashfile(points.DEST/d/'accepted.json')for d in DS},floors=list(FLOORS))


def read(fields=COLUMNS):
    receipt = h.load(ROOT/'accepted.json')
    require(receipt['spec']==spec(),'P34 range sources')
    arrays=ix.draw.reopen(ROOT,{k:receipt['files'][k]for k in fields})
    return receipt,arrays


def ranges(verify):
    ROOT.mkdir(parents=True,exist_ok=True)
    settings=spec()
    r=a.population()
    for d in DS:
        row,_=points.check(d)
        require(row['design']['points']==r.n,'verified native rows')
    r.route,r.n_high,r.n_upper = identities(r)
    stored=dict(loc=r.loc,slots=r.slots,counts=r.counts,route=r.route,n_high=r.n_high,n_upper=r.n_upper,
                score=r.shared,weak=r.weak,radius=r.radius,strict_width=r.robust)
    require(tuple(stored)==COLUMNS,'range export')
    refs={k:h.s.rs.stable_array(ROOT/(k+'.npy'),v,verify)for k,v in stored.items()}
    boxes=[]
    for z,key in enumerate(h.RISK):
        for line in range(len(h.LINES)):
            idx=r.pos[(r.z==z)&(r.line==line)]
            boxes.extend(rectangles(r,z,line,idx))
        print('boxes',key,len(boxes),flush=True)
    tables={}
    pp.public(OUT,'rectangles',boxes,verify,tables)
    pp.public(OUT,'overlap',r.prior,verify,tables)
    require(spec()==settings,'P34 sources changed')
    row=dict(spec=settings,files=refs,tables=tables,sources=r.sources,summary=r.summary(r.pos),
             routes=int(r.route.max())+1,strict_routes=len(np.unique(r.route[r.weak>1000])))
    h.s.rs.fixed(ROOT/'accepted.json',row,verify)
    print('accepted',verify,row['summary'],flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    h.install()
    ranges(args.verify)
