"""P10 post-review: compare each residual k with each anomaly k, without novel inference."""
import argparse
from itertools import product
import numpy as np
import wide_analysis as m
from wide_analysis import w,require,hashfile,load,run_dir,checked_csv


def crossed(pos,neg):
    p=np.sort(pos)
    n=np.sort(neg)
    pos_at=len(p)-np.searchsorted(p,p,side='left')
    neg_below=np.searchsorted(n,p,side='left')
    neg_at=len(n)-neg_below
    tied=np.searchsorted(n,p,side='right')-neg_below
    return {'ap':np.mean(pos_at/(pos_at+neg_at)),'auroc':np.mean(neg_below+.5*tied)/len(n)}


def run(verify):
    w.install()
    stamp=w.check()
    folder=run_dir(m.NAME)
    receipt=load(folder/'accepted.json')
    require(receipt['design']['protocol']==stamp,'parent revision')
    q,added,idx=m.accept.bound('dev',stamp)
    rows,orig=m.stages.load_scores('dev',w.DS,w.main_check())
    require(q==rows,'unaligned scores')
    spec=w.specification()
    lib=dict(zip((*m.COMBINED,*spec),np.column_stack((orig,added)).T,strict=True))
    axes=m.axes_for(spec)
    orders=m.orders_for(q,axes,idx)
    y=np.array([bool(r['gold']) for r in q])
    changes={a:192-m.overlap(z,orders['ST']) for a,z in orders.items()}
    pairs=list(product(axes['D1'].items(),axes['A1'].items()))
    require(len(pairs)==400,'contrast grid')
    lookup={a:j for j,a in enumerate(receipt['design']['arms'])}
    require(len(lookup)==279,'readout order')
    out=[]
    for (dk,d),(ak,a) in pairs:
        dx,ax=changes[d],changes[a]
        z=dict(d=dk,a=ak,left=d,right=a,mean_left=dx.mean(),mean_right=ax.mean(),
               per_image_abs=np.abs(dx-ax).mean(),equal=int((dx==ax).sum()),
               swaps=(192-m.overlap(orders[d],orders[a])).mean())
        for label,sel in (('positive',y),('normal',~y)):
            for name,k in (('left',d),('right',a)):
                v=lib[k][sel]
                z[name+'_'+label]=v.mean()
                z[name+'_'+label+'_p95']=np.quantile(v,.95)
        for x,u in (('L',d),('R',a)):
            for b,v in (('L',d),('R',a)):
                for k,t in crossed(lib[u][y],lib[v][~y]).items():
                    z[k+'_'+x+b]=t
        out.append(z)
    for k,digest in receipt['files'].items():
        path=folder/(k+'.npy')
        require(hashfile(path)==digest,'changed draws')
        mat=np.load(path,allow_pickle=False)
        require(mat.shape==(2001,279),'bootstrap shape')
        diff=mat[:,[lookup[v['left']] for v in out]]-mat[:,[lookup[v['right']] for v in out]]
        rad=np.quantile(np.abs(diff[1:]-diff[0]).max(1),.95)
        for v,draw in zip(out,diff.T,strict=True):
            z=draw[0]
            low,high=np.quantile(draw[1:],[.025,.975])
            x,u,b,y0=[v[k+'_'+name] for name in ('LL','LR','RL','RR')]
            require(abs(z-(x-y0))<1.e-12,'independent endpoint score')
            for col,val in dict(delta=z,low=low,high=high,joint_low=z-rad,joint_high=z+rad,
                    positive=.5*(x-b+u-y0),normal=.5*(x-u+b-y0)).items():
                v[k+'_'+col]=val
            require(abs(z-v[k+'_positive']-v[k+'_normal'])<1.e-12,'two-factor accounting')
    print('cross',checked_csv(m.OUT/'matched_changes.csv',out,verify))
    for axis,items in axes.items():
        block=[r for r in m.csv_rows(m.OUT/'curves.csv') if r['axis']==axis and r['metric']=='ap']
        require(len(block)==len(items),'wrong axis')
        print(axis,sum(float(r['joint_low'])>0. for r in block),min(abs(float(r['joint_low'])) for r in block))
    print('all',len(out),sum(v['ap_joint_low']>0 for v in out),sum(v['ap_joint_high']<0 for v in out))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    run(ap.parse_args().verify)
