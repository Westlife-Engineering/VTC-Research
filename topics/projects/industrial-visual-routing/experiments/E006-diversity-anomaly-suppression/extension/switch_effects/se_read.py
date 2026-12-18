"""Verify all product receipts, restore macro and micro denominators and match P23b."""
from dataclasses import dataclass
import math
import numpy as np

import se_compute as cs
from se_compute import (se,p,pr,s,w,g,DS,SIGNALS,REF,install,hashfile,load,digest,run_dir,
           require,csv_rows,checked_csv,V,M,K,HERE,OUT,ROOT,LOCK,R,REPS,DIRECTIONS,TAG,sm,metrics)
ev=se.ev
TOL=ev.TOL
CODES=ev.BITS
DENS={V:722,M:123,K:8}
L,U,W,AP,Bm,Rm,Am,Bq,Rq,Aq,CL,CT=range(12)


def panel(x,j):
    return np.take(x,j,axis=-1)


def wins(v,c):
    """Each method beats a control on all V/M requirements at once."""
    return (v[...,0,None]>c[...,0])&(v[...,1,None]<=c[...,1])&(v[...,3,None]>=c[...,3]-TOL)


def exact_k(v,controls,rows,fields,names):
    """Use integer AP in the rare ambiguous cases, with independent comparison for every control."""
    y=fields['labels']>0
    den=math.lcm(*range(1,len(y)+1))
    scale=[0]+[den//i for i in range(1,len(y)+1)]
    values=v[...,4,None]-controls[None,None,:,None,:,4]
    q=values>0
    base=fields['test_scores']
    refs=[[ev.num(score,y,scale) for score in a[:len(REF)]] for a in (base,sm.merge(base))]
    near=(np.abs(values)<=ev.EPS).any(-1)
    for i,d in zip(*np.where(near.any((2,3))),strict=True):
        row=rows[i]
        idx=[names.index(row[k]) for k in ('low','high')]
        if d:
            idx.reverse()
        gate=fields['test_risk'][SIGNALS.index(row['signal'])]>=row['t']
        shift=fields['center'][:,idx[1]]-fields['center'][:,idx[0]]
        b=sm.columns(base[idx+[names.index('AP192')]],gate,shift,False)
        for j,m in zip(*np.where(near[i,d]),strict=True):
            raw=b[m]if not j else sm.merge(b[m])
            u=ev.num(raw,y,scale)
            require(abs(u/(int(y.sum())*den)-v[i,d,j,m,4])<ev.EPS,'AP check')
            q[i,d,j,m]=[u>x for x in refs[j]]
    return q


def signed_input():
    rows,links,counts,totals=se.signed_cases()
    stamp=cs.check(rows,links)
    root=run_dir(TAG)
    rec=load(root/'accepted.json')
    require(rec['stamp']==stamp and rec['run']==root.name and rec['config']==hashfile(root/'config.json') and
         len(rec['pieces'])==rec['products']==28 and rec['cases']==len(rows)==459,'bad receipt')
    for k,m in rec['tables'].items():
        require(m['sha256']==hashfile(OUT/(k+'.csv')),'design CSV')
    return root,rec,rows,links


def product(root,index,h):
    where=root/'products'/f'{index:02d}'
    require(hashfile(where/'accepted.json')==h,'unverified product')
    r=load(where/'accepted.json')
    require(r['index']==index,'product order')
    for k,file in [('order','order.json'),('inputs','input.npz'),('output','effects.npz')]:
        require(r[k]==hashfile(where/file),'bad '+k)
    return where,load(where/'order.json')


def omission(data,ref):
    n=len(data)
    a=data.sum(0)-data
    b=ref.sum(0)-ref
    a[...,3:5]/=n-1
    b[...,3:5]/=n-1
    m=np.stack((a[...,0]-b[...,0].max(-1),b[...,1].min(-1)-a[...,1],
               a[...,3]-b[...,3].max(-1)),-1)
    return m


def audit(rows,summary):
    original=csv_rows(p.OUT/'controls.csv')
    for d,data in summary.items():
        ctrl=data['controls']
        obs=data['observed'][:,0,:,W]
        require(np.isfinite(obs).all() and np.isfinite(ctrl).all(),'non-finite primary')
        for j,mode in enumerate(('original','merged')):
            labels=('original','strict')[j]
            for i,key in enumerate(REF):
                old=next(r for r in original if r['dataset']==d and r['arm']==key)
                inp=np.array([float(old[k])for k in
                    (labels+'_micro',labels+'_fp',mode+'_auc',mode+'_ap')])
                require(np.allclose(ctrl[j,i,[0,1,3,4]],inp,rtol=0,atol=TOL),'control mismatch')
            for i,rec in enumerate(rows):
                if d==K:
                    require(abs(obs[i,j,4]-rec[d+'_'+mode+'_ap'])<ev.EPS,'AP mismatch')
                    continue
                require(obs[i,j,0]==rec[d+'_'+labels+'_micro'] and
                        obs[i,j,1]==rec[d+'_'+labels+'_fp'] and
                        abs(obs[i,j,3]-rec[d+'_'+mode+'_auc'])<TOL,'V/M mismatch')
                if j==0:
                    require(int(data['omit_ok'][:,i,0,0,W].sum())==rec[d[0]+'_omit'],'product count')
        require(data['wins'][:,0,0,W].all(),'forward nominal')
    iso=np.ones(len(rows),bool)
    for d in (V,M):
        a=summary[d]
        iso&=a['observed'][:,0,0,W,5]>a['controls'][0,:,5].max()
    require(iso.tolist()==[bool(r['iso'])for r in rows],'5% FPR matching')


def read(perm=True):
    root,rec,rows,links=signed_input()
    summary={d:dict(products=[],details=[],n=0)for d in DS}
    for i,h in enumerate(rec['pieces']):
        folder,meta=product(root,i,h)
        d=meta['dataset']
        data=summary[d]
        data['products'].append(meta['product'])
        with np.load(folder/'effects.npz',allow_pickle=False)as f:
            q={k:f[k]for k in f.files if k!='shuffled'}
            if perm:
                if 'shuffled' not in data:
                    data['shuffled']=f['shuffled']
                else:
                    data['shuffled']+=f['shuffled']
        data['details'].append(q)
        with np.load(folder/'input.npz',allow_pickle=False)as fields:
            data['n']+=int((fields['labels']==1).sum())
            if d==K:
                data['k_inputs']={k:fields[k]for k in fields.files}
                data['columns']=meta['columns']
    for d,data in summary.items():
        require(DENS[d]==data['n'] and len(data['products'])=={K:1,V:12,M:15}[d],'denominator')
        n=len(data['products'])
        joined={k:np.stack([q[k]for q in data['details']]) for k in q}
        del data['details']
        data['raw']=joined
        if perm:
            data['shuffled']=sm.pool(data['shuffled'],n,DENS[d])
        for k in ('controls','observed'):
            data[k]=sm.pool(joined[k].sum(0),n,DENS[d])
        if d==K:
            data['wins']=exact_k(data['observed'],data['controls'],rows,data['k_inputs'],data['columns'])
            continue
        ctrl=data['controls'][None,None,:,None,:,:]
        data['wins']=wins(data['observed'],ctrl)
        r=joined['controls'][:,None,None,:,None,:,:]
        data['omit']=omission(joined['observed'],r)
        data['omit_ok']=pr.rs.ok(data['omit'])
    audit(rows,summary)
    return rows,links,summary


def groups(rows,links):
    ids={r['case']:i for i,r in enumerate(rows)}
    result={k:np.asarray([ids[u['case']]for u in links if u['group']==k],int)for k in se.GROUPS}
    result['unique']=np.arange(len(rows))
    return result


def quality(summary):
    return np.logical_and.reduce([summary[d]['wins']for d in DS])


if __name__=='__main__':
    install()
    rows,links,data=read()
    print('P23b checks',len(rows),len(links),quality(data).shape)
