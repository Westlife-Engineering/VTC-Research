"""P21c. Keep actual KSDD2 gate outcomes apart from tie-splitting and conditional ranks."""
import argparse
from pathlib import Path
import numpy as np
import high_compute as hc
from high_compute import F,I,P,MODES,ORIGINS,METRICS,OUTCOMES,GATES,require,s

OUT=Path(__file__).resolve().parent/'results'
TOL=1.e-14


def categories(e):
    g=e.families.copy()
    tiny=(np.abs(e.delta)<=1.e-6)&(e.delta!=0)&(np.arange(len(F))<8010)
    g['tiny.positive']=np.flatnonzero(tiny&(e.delta>0))
    g['tiny.negative']=np.flatnonzero(tiny&(e.delta<0))
    g['raw.AP192']=np.flatnonzero(e.p21_w_joint[:,s.REF.index('AP192')])
    g['raw.previous']=np.flatnonzero(e.p21_w_joint[:,:12].all(1))
    g['all.risk']=np.flatnonzero(s.GATE==0)
    g['all.spread']=np.flatnonzero(s.GATE==1)
    require(len(g['tiny.positive'])==len(g['tiny.negative'])==92 and
             len(g['raw.AP192'])==712 and len(g['raw.previous'])==4,'P21 binding')
    return g


def conditional(e,groups,verify):
    reports=[]
    for gate,k in enumerate(GATES):
        at=np.flatnonzero(s.GATE==gate)
        for j,method in enumerate(MODES):
            val=e.heads[at,ORIGINS.index('AP192'),j]
            require((val==val[0]).all(),'constant AP192')
            a,b,c,u,v=val[0]
            reports.append(dict(gate=k,mode=method,n=int(e.gate[gate].sum()),
                positives=int(e.y[e.gate[gate]].sum()),AP192=a,first=b-a,expected_first=u,excess_first=b-a-u,
                last=c-a,expected_last=v,excess_last=c-a-v))
    s.checked_csv(OUT/'fixed_ap192.csv',reports,verify)
    for mode,name in enumerate(MODES):
        data=[]
        for i,origin in enumerate(ORIGINS):
            a,b,c,u,v=e.heads[:,i,mode,:].T
            for group,idx in groups.items():
                for way,z,m in [('high_first',b-a,u),('high_last',c-a,v)]:
                    d=(z-m)[idx]
                    data.append(dict(group=group,mode=name,origin=origin,split=way,n=len(idx),
                           tied=a[idx].mean(),observed=z[idx].mean(),expected=m[idx].mean(),excess=d.mean(),
                           low=d.min(),high=d.max(),above=(d>TOL).sum(),below=(d < -TOL).sum()))
        s.checked_csv(OUT/('random_'+name+'.csv'),data,verify)


def stats(e):
    delta=e.metrics[:,:,1]-e.metrics[:,:,0]
    whole=e.heads[:,1,:,0]-e.heads[:,0,:,0]
    robust=(e.extrema[:,:,:,0]>TOL).all(axis=(1,2))&(delta>TOL).all(axis=(1,2))
    both=(whole>TOL).all(1)
    return delta,whole,robust,both


def summaries(e,g,verify):
    change,whole,robust,both=stats(e)
    groups=[]
    for name,idx in g.items():
        for side,ok in [('all',np.ones(len(F),bool)),('positive',e.delta>0),('negative',e.delta<0)]:
            i=idx[ok[idx]]
            if not len(i):
                continue
            rec=dict(group=name,side=side,n=len(i),both_full=int(both[i].sum()),
                 both_within_deletions=int(robust[i].sum()),both_all=int((robust[i]&both[i]).sum()),
                 preserved_AP192=int(e.p21_w_joint[i,s.REF.index('AP192')].sum()))
            for j,m in enumerate(MODES):
                x=change[i,j]
                y=whole[i,j]
                meet=(x>TOL).all(1)
                up=x[:,0]>TOL
                y_up=y>TOL
                rec.update({m+'_'+k:v for k,v in dict(high_ap=x[:,0].mean(),high_auc=x[:,1].mean(),
                   high_ap_gain=up.sum(),high_auc_gain=(x[:,1]>TOL).sum(),high_both=meet.sum(),
                   min_ap_gain=(e.extrema[i,j,0,0]>TOL).sum(),min_auc_gain=(e.extrema[i,j,1,0]>TOL).sum(),
                   full=y.mean(),full_gain=y_up.sum(),gain_both=(up&y_up).sum(),full_only=(~up&y_up).sum(),
                   high_only=(up&~y_up).sum(),neither=(~up&~y_up).sum()).items()})
            groups.append(rec)
    s.checked_csv(OUT/'families.csv',groups,verify)
    items=[]
    focus=[]
    chosen=list(e.focus)+['SC1751',s.reverse('SC1751')]
    for i,k in enumerate(F):
        cols=dict(**P[k],reverse=s.reverse(k),delta=e.delta[i],original_full=whole[i,0],
            rounded_full=whole[i,1],robust_high=int(robust[i]),positive_both=int(both[i]),
            P22_wins=int(e.p21_w_joint[i].sum()),AP192=int(e.p21_w_joint[i,s.REF.index('AP192')]))
        for j,name in enumerate(MODES):
            for l,m in enumerate(METRICS):
                col=name+'_'+m
                cols[col]=change[i,j,l]
                cols[col+'_min'],cols[col+'_max']=e.extrema[i,j,l]
            x=e.transitions[i,j]
            cols[name+'_up']=int(np.triu(x,1).sum())
            cols[name+'_down']=int(np.tril(x,-1).sum())
            for l,who in enumerate(('L','W')):
                a,b,c,u,v=e.heads[i,l,j]
                prefix=name+'_'+who
                cols[prefix+'_first']=b-a
                cols[prefix+'_random']=u
            if k in chosen:
                row=dict(**P[k],reverse=s.reverse(k),mode=name,delta=e.delta[i],
                    P22_wins=cols['P22_wins'],whole=whole[i,j],robust_high=cols['robust_high'])
                for l,m in enumerate(METRICS):
                    row['L_'+m],row['W_'+m]=e.metrics[i,j,:,l]
                    row['delta_'+m]=change[i,j,l]
                    row['min_'+m],row['max_'+m]=e.extrema[i,j,l]
                    row['minid_'+m],row['maxid_'+m]=e.extrema_query[i,j,l]
                for r,j0 in enumerate(OUTCOMES):
                    for u,k0 in enumerate(OUTCOMES):
                        row[j0+'_'+k0]=int(x[r,u])
                focus.append(row)
        items.append(cols)
    for start in range(0,len(items),4000):
        s.checked_csv(OUT/f'directions_{start//4000}.csv',items[start:start+4000],verify)
    s.checked_csv(OUT/'focus.csv',focus,verify)
    examples=[]
    for key in chosen:
        query,val=e.deletions(key)
        for u,j in enumerate(query):
            x=val[:,1,u]-val[:,0,u]
            row=dict(arm=key,index=int(j),label=int(e.y[j]),original_ap=x[0,0],
                    original_auc=x[0,1],rounded_ap=x[1,0],rounded_auc=x[1,1])
            examples.append(row)
    s.checked_csv(OUT/'focus_omit.csv',examples,verify)


def main(verify):
    e=hc.open_results()
    require(e.arms==F,'arm order')
    g=categories(e)
    conditional(e,g,verify)
    summaries(e,g,verify)
    print(len(F),len(g),verify,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    main(ap.parse_args().verify)
