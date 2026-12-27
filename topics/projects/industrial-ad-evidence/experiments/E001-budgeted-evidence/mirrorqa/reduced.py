"""MH03. One matched 49-row replication and within-image change relative to 196 rows."""
import csv
import numpy as np
from common import parent_file,save
from scorecard import parents,read,table,metric,dump_metrics
from mirrorqa.decompose import gather,summarize
from mirrorqa.score import scopes

def main():
    par=parents()
    assert read(par[6])['size']==49 and read(par[8])['inputs'][6]==par[7]
    detail,raw=gather(par,par[6])
    with parent_file(par[8],'per_axis.csv').open() as f:
        prior={(int(r['index']),r['axis'],r['mode']):r for r in csv.DictReader(f) if r['tag']=='net'}
    delta=[]
    for r in detail:
        if r['tag']!='net':continue
        old=prior[r['index'],r['axis'],r['mode']]
        fields=list(r)
        dv={k:r[k]-float(old[k]) for k in fields[fields.index('constant'):]}
        delta.append(dict(r,**dv)|{'tag':'delta'})
    out=summarize(detail+delta)
    same=[]
    current={(r['index'],r['axis'],r['mode']):r for r in detail if r['tag']=='net'}
    for label,dset in [('dense',prior),('reduced',current)]:
        for mode in ('mean','first'):
            ids=sorted({i for i,a,m in dset if m==mode and (i,'X',mode) in dset and (i,'Y',mode) in dset})
            assert len(ids)==6
            for field in ('physical','E','S','L','ESL'):
                u=np.array([[float(dset[i,k,mode][field]) for k in ('X','Y')] for i in ids])
                d=u[:,1]-u[:,0]
                lo,hi=np.quantile(np.random.default_rng(777).choice(d,(4096,len(ids))).mean(1),[.025,.975])
                same.append(dict(scale=label,mode=mode,term=field,n=len(ids),X=u[:,0].mean(),Y=u[:,1].mean(),
                       Y_minus_X=d.mean(),pos=(d>0).sum(),zero=(d==0).sum(),low=lo,high=hi))
    table('same.csv',same)
    table('effects.csv',out)
    table('per_axis.csv',detail+delta)
    table('states.csv',raw)
    d={(r['index'],r['axis'],r['ref'],r['E']):r for r in raw if r['E']==r['S']==r['L']}
    with parent_file(par[5],'pairs.csv').open() as f:
        dense_pairs={(int(r['index']),r['axis']):r for r in csv.DictReader(f)}
    groups=[]
    for mode in ('query','reference'):
        for scope,rows in scopes([r for r in detail if r['mode']=='mean' and r['tag']==mode]):
            z=[(d[r['index'],r['axis'],int(mode=='reference'),0],d[r['index'],r['axis'],int(mode=='reference'),1]) for r in rows]
            prefix='ref_' if mode=='reference' else ''
            prev=np.array([int(dense_pairs[r['index'],r['axis']][prefix+'rawboth']) for r in rows],bool)
            curr=np.array([a['pickA']*b['pickB'] for a,b in z],bool)
            groups.append(dict(scope=scope,mode=mode,n=len(z),both=curr.sum(),before=prev.sum(),
                gain=(curr&~prev).sum(),loss=(prev&~curr).sum(),
                first=sum(a['pickA'] for a,b in z),second=sum(b['pickB'] for a,b in z),
                both2=sum(a['score']>0 and b['score']<0 for a,b in z)))
    table('both.csv',groups)
    save('summary.json',dict(inputs=par,n=19,axes=25,checks=read(par[6])['checks']))
    dump_metrics([metric('reflect','mmad-frame',r['tag']+'.'+r['term'],'weight',r['mean'],'logit','effects.csv')
         for r in out if r['mode']=='mean' and r['scope']=='all'])
if __name__=='__main__':main()
