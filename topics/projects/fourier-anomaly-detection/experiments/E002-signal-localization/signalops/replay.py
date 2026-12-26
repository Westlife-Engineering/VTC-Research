"""Read-only CPU replay of a sealed response's complete ranked candidate grid."""
import argparse
import hashlib
import zlib
from pathlib import Path
import numpy as np
import pandas as pd
from .windows import PRIMARY, ALL, grid, tie, from_counts
from .dispatch import STAGES, active
from .validate import plans
from .pixels import sealed_predictions


def restore(path, uid, method, area, k):
    req, rows=sealed_predictions(path)
    w,h=req['native']
    entry=next(r for r in rows if r['uid']==uid)['methods'][method]
    pos,n=entry['integrals']
    with (path/'grid.z').open('rb') as f:
        f.seek(pos)
        data=np.frombuffer(zlib.decompress(f.read(n)),dtype='<i4')
    variants=tuple((win[0],win[1]) for win in entry['windows'])
    assert (area,k) in variants
    hot=list(dict.fromkeys(x for a,x in variants))
    gt,eq=map(int,data[hot.index(k)*4:hot.index(k)*4+2])
    offset=4*len(hot)+2*sum(len(grid(w,h,a)[0]) for a,_ in variants[:variants.index((area,k))])
    x,y,s,valid=grid(w,h,area)
    counts=data[offset:offset+2*len(x)].reshape(-1,2).astype(np.int64)
    selected=from_counts(uid,w,h,area,k,gt,eq,counts)
    assert entry['windows'][variants.index((area,k))]==[area,k,*selected]
    denominator=1000*eq*s*s
    numerator=counts[:,0]*1000*eq+counts[:,1]*(k*h*w-gt*1000)
    df=pd.DataFrame(dict(x=x,y=y,side=s,greater=counts[:,0],tied=counts[:,1],valid_first=valid,
                         value=numerator/denominator,numerator=numerator,denominator=denominator,
                         tiebreak=[tie(uid,i,j,s).hex() for i,j in zip(x,y)]))
    df['chosen']=np.select([(df.x==selected[i]) & (df.y==selected[i+1]) for i in (0,2)],[1,2],0)
    assert (df.chosen>0).sum()==2
    return df.sort_values(['numerator','tiebreak'],ascending=[False,True]).reset_index(drop=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['P1','P2a','P2b','P3'])
    p.add_argument('category')
    p.add_argument('arm')
    p.add_argument('method')
    p.add_argument('--ref',default='main')
    p.add_argument('--uid',help='Anonymous ID, defaults to first query in this class')
    p.add_argument('--area',default=10,type=int)
    p.add_argument('--hot',default=1.0,type=float)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    for job in plans(a.stage,'quality'):
        if job['cat']==a.category and job['arm']==a.arm and job['ref']==a.ref and a.method in job['methods']:
            uid=a.uid or job['request']['queries'][0]['uid']
            grid=restore(active(job),uid,a.method,a.area,int(round(a.hot*10)))
            if a.out:
                grid.to_csv(a.out,mode='x',index=False)
            print('task',job['task'],'uid',uid,'candidates',len(grid))
            print(grid[grid.chosen.gt(0)].sort_values('chosen').to_string(index=False))
            return
    p.error('no matching sealed packet')


if __name__=='__main__':
    main()
