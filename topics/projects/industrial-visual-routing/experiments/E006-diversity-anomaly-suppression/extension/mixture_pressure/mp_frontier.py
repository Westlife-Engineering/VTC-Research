"""Joint movement of the 24-reference and 24-plus-static thresholds in P43."""
import csv,os
from argparse import ArgumentParser
import numpy as np
import mp_results as m
from mp_results import prepare_cpu,DS,pp,require,hashfile,OUT,pos,original,s


def frontier(x,y):
    # Strict Pareto dominance, with all replicas of an undominated pair preserved.
    answer=np.zeros(len(x),bool)
    peak=-1
    for v in sorted(np.unique(x),reverse=True):
        idx=np.flatnonzero(x==v)
        best=y[idx].max()
        if best>peak:
            answer[idx[y[idx]==best]]=True
            peak=best
    return answer


def test():
    w=np.array([5,4,4,3,2,3,1])
    z=np.array([2,2,3,6,6,6,0])
    require(np.array_equal(frontier(w,z),[1,0,1,1,0,1,0]),'strict comparisons and ties')


def export(verify):
    prepare_cpu()
    test()
    _,fields=pos.read(('owner','slot','loc','cuts','rates','t_bounds'))
    rec,t=m.read(('scores','sets','counts'))
    require(tuple(m.GATES)[11]=='constant' and tuple(m.LABELS[i]for i in m.GATES['constant'])==('L','U','B'),
            'comparison definition')
    ids=fields['owner']
    loc=fields['loc'][ids]
    n=len(ids)
    old=t['sets'][:,0,:]
    add=t['sets'][:,11,:]
    require(len(loc)==n==rec['paths'] and np.array_equal(old,t['counts'][:,0,:,0])
            and np.array_equal(old,fields['rates'][ids]) and np.all(add<=old),'joint subset')
    x,y=old.min(1),add.min(1)
    good=y>1000
    safe=loc[:,-1]>0
    pareto=frontier(x,y)
    strong=np.zeros(n,bool)
    strong[safe]=frontier(x[safe],y[safe])
    table=pos.HERE.parent/'tail_mixture/results/signals.csv'
    signals=list(csv.DictReader(table.open()))
    observed={d:original.read(d,('observed',))[1]['observed'][:,0,:]for d in DS}
    require(np.all(x>1000)and good.sum()==2122 and x.max()==1130 and y.max()==1056
            and len(np.unique(t['scores'][good,0]))==2083,'P43 reference counts')
    def generate():
        for i in np.flatnonzero(good|pareto|strong):
            _,p,z,q,l,fp,both=loc[i]
            a=signals[z]
            require(a['arm']==pos.RISK[z],'mixture order')
            lo,hi=fields['t_bounds'][ids[i]]
            result=dict(route=i,position=p,risk=a['arm'],i=a['i'],j=a['j'],g=a['g'],line=l,
                t_lo=lo,t_hi=hi,u=fields['cuts'][ids[i],1],drop_fp=fp,drop_both=both,
                score=t['scores'][i,0],best24=x[i],constant=y[i],strict=int(good[i]),
                frontier=int(pareto[i]),safe_frontier=int(strong[i]))
            for j,d in enumerate(DS):
                result[d+'_best24']=old[i,j]
                result[d+'_constant']=add[i,j]
                result.update({d+'_'+k:observed[d][i,u]for u,k in enumerate(original.METRICS)if u in (0,1,2,7,8)})
            yield result
    registry={}
    pp.public(OUT,'joint_frontier',generate(),verify,registry,part=3000)
    hist=(dict(line=l,best24=a,constant=b,count=v,drop_both=w)
          for (l,a,b),v,w in density(loc[:,4],x,y,safe))
    pp.public(OUT,'joint_counts',hist,verify,registry,part=10000)
    proof=dict(code=hashfile(__file__),parent=hashfile(m.ROWS/'accepted.json'),signals=hashfile(table),
               tables=registry,strict=int(good.sum()),strong=int(np.sum(safe&good)),
               frontier=int(pareto.sum()),safe_frontier=int(strong.sum()))
    s.rs.fixed(m.ROOT/'frontier.json',proof,verify)
    print('frontier',verify,proof['strict'],proof['strong'],proof['frontier'],proof['safe_frontier'])


def density(l,x,y,safe):
    unique,slots,n=np.unique(np.stack((l,x,y),1),axis=0,return_inverse=True,return_counts=True)
    ns=np.bincount(slots.ravel(),weights=safe).astype(int)
    require(sum(n)==len(l) and sum(ns)==safe.sum(),'density coverage')
    return zip(unique,n,ns,strict=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU')
    export(args.verify)
