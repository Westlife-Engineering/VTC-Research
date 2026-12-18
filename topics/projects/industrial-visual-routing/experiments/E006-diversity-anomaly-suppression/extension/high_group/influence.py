"""Post-review leave-one-source-out decomposition of the four accepted P14f panels."""
import argparse
import numpy as np
from common6 import load,hashfile,run_dir,require
from analysis6 import checked_csv
import analyze as a
from analyze import cf


def measure(verify):
    a.pair.install()
    stamp=a.check()
    src,scope,cfg=a.open_run(stamp,True)
    r=load(src/'accepted.json')
    require(r['run']==src.name and all(r[k]==v for k,v in scope.items()) and
            hashfile(src/'group.json')==r['group'] and r['protocol']==hashfile(a.LOCK),'signed input')
    def read(k):
        path=src/(k+'.npy')
        require(hashfile(path)==r['arrays'][k]['sha256'],'changed data')
        return np.load(path,allow_pickle=False)
    labels=read('labels').astype(bool)
    inside=read('routes')==a.V
    require(np.flatnonzero(inside).tolist()==load(src/'group.json')['members'],'membership')
    native=read('native')
    full=cf.with_group(native,inside,read('full-observed_scores'))
    points=read('full-point_metrics')
    twice=read('full-twice_wins')
    result=[]
    sides=[]
    for i,precision in enumerate(cf.PRECISIONS):
        panel=full if i==0 else cf.rounded(full)
        before,checks=cf.rank_metrics(panel,labels,inside)
        require(np.array_equal(before,points[i]) and np.array_equal(checks,twice[i]),'published scores')
        for offset in (0,1):
            base,end=panel[2*offset:2*offset+2]
            mixed=np.stack([np.where(inside&(labels==pos),end,base) for pos in (True,False)])
            raw,_=cf.rank_metrics(mixed,labels,inside)
            for side,v in zip(('positive','normal'),raw,strict=True):
                sides.append(dict(precision=precision,offset=offset,side=side,
                         **dict(zip(cf.METRICS,v-before[2*offset],strict=True))))
        for index in np.flatnonzero(inside):
            keep=np.arange(len(labels))!=index
            val,win=cf.rank_metrics(panel[:,keep],labels[keep],inside[keep])
            for j in range(len(panel)):
                independent=cf.independent_metrics(panel[j,keep],labels[keep],inside[keep])
                require(abs(independent-val[j,list(a.AUDIT_COLS)]).max()<1.e-12,'rank validation')
            for offset in (0,1):
                sel=slice(2*offset,2*offset+2)
                old,new=panel[sel,index]
                gap=val[sel][1]-val[sel][0]
                pair=np.diff(checks[sel]-win[sel],axis=0)[0]/2.
                # Each changed comparison involving this image can also be counted directly.
                comparisons=panel[sel][:,labels!=labels[index]]
                score=panel[sel,index,None]
                signs=np.sign(score-comparisons)*(1. if labels[index] else -1.)
                require(np.diff(signs.sum(1)/2)[0]==pair[-1] and pair[:-1].sum()==pair[-1],'pair accounting')
                result.append(dict(precision=precision,offset=offset,row=int(index),positive=int(labels[index]),
                    old=old,new=new,**{'wins_'+k:v for k,v in zip(cf.PAIRS,pair,strict=True)},
                    **{'without_'+k:v for k,v in zip(cf.METRICS,gap,strict=True)}))
    require(len(result)==156 and len(sides)==8,'all sources')
    for k,rows in [('influence',result),('side_only',sides)]:
        print(k,checked_csv(a.OUT/(k+'.csv'),rows,verify))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    measure(ap.parse_args().verify)
