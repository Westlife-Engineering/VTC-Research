"""P20 post-hoc assignment geometry. Read no labels or calibrated scores."""
import argparse
import numpy as np
from analysis6 import checked_csv
from common6 import DS,cohort,require
import width_replay as study
from width_replay import design as p


def first_true(z,t,h,criterion):
    """Bisect the ordered nonnegative finite FP64 encodings of the width."""
    left=np.zeros(len(z),np.uint64)
    right=np.full(len(z),np.finfo(np.float64).max).view(np.uint64)
    def at(raw):
        w=raw.view(np.float64)
        with np.errstate(over='ignore',under='ignore'):
            f=np.clip(.5+(z-t)/w,0.,1.)
        goal=h.min()+(h.max()-h.min())*f
        return criterion(np.abs(h[None,:]-goal[:,None]).argmin(1))
    require(at(right).all(),'no finite limit')
    for _ in range(64):
        update=right-left>1
        if not update.any():
            break
        mid=left+(right-left)//2
        mask=at(np.maximum(mid,np.uint64(1)))&update
        right[mask]=mid[mask]
        left[~mask&update]=mid[~mask&update]
    require(np.all(right-left==1) and at(right).all()
            and not (at(np.maximum(left,np.uint64(1)))&(left>0)).any(),'invalid bracket')
    return right.view(np.float64)


def run(verify):
    study.install()
    stamp=study.check()
    maps=study.prior.maps
    parent=maps.check()
    rows=[]
    for ds in DS:
        for phase in ('cal','test'):
            _,q=cohort(ds,phase)
            z=p.fields(maps.fields(phase,ds,parent))
            choices=study.old_choices(phase,ds,q)['choices']
            for cat in sorted({r['category'] for r in q}):
                ix=np.flatnonzero([r['category']==cat for r in q])
                y=study.normal_response(ds,cat)
                for i,(s,t,c,ref) in enumerate(p.SETTINGS):
                    score=z[s][ix]
                    h=y.mean(0)+c*y.std(0)
                    ids=p.panel(score,t,h)
                    if p.ORIGINS[i] in p.CHECKS:
                        col=list(p.CHECKS).index(p.ORIGINS[i])
                        require(np.array_equal(p.HOST[ids[:,p.W.index(ref)]],choices[ix,col]),'old assignment')
                    for name,mask in (('low',score<t),('high',score>=t)):
                        part=ids[mask]
                        if not len(part):
                            continue
                        v=score[mask]
                        require(len(set(part[:,0]))==1 and len(set(part[:,-1]))==1,'side')
                        hard,flat=part[0,0],part[0,-1]
                        if hard==flat:
                            require((part==flat).all(),'unexpected interior change')
                            off,start='',''
                        else:
                            a=first_true(v,t,h,lambda u:u!=hard)
                            b=first_true(v,t,h,lambda u:u==flat)
                            off,start=a.min(),b.max()
                            require((a<=b).all(),'invalid transition order')
                            for j,w in enumerate(p.W[1:-1],1):
                                require(np.array_equal(part[:,j]==flat,w>=b) and
                                        np.array_equal(part[:,j]!=hard,w>=a),'off-grid inconsistency')
                        mid=h.min()+(h.max()-h.min())*.5
                        dist=np.sort(abs(h-mid))
                        rows.append(dict(dataset=ds,phase=phase,category=cat,context=i,side=name,images=len(v),
                            hard=p.FORMULA[hard],flat=p.FORMULA[flat],nearest_gap=dist[1]-dist[0],
                            constant=int(hard==flat),first_departure=off,all_at_flat=start,
                            delta_small=int((part[:,1]!=hard).sum()),delta_large=int((part[:,-2]!=flat).sum())))
            print('checked',ds,phase,len(q),flush=True)
    require(study.check()==stamp and sum(r['images'] for r in rows)==12*16399,'P20 evidence')
    print(checked_csv(p.OUT/'breaks.csv',rows,verify))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args().verify)
