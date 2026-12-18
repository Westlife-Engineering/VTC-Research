"""Re-evaluate every common passing interval at all of its states, then omit each product."""
from pathlib import Path
from collections import Counter,defaultdict
import argparse
import time
import numpy as np
import witness_run as wit
from witness_run import (REF,DS,OUT,ROOT,g,s,p4,ev,scan,KEYS,BASE,load,require,
          run_dir,checked_csv,digest,hashfile,install,SIGNALS)
from limit_screen import V,M,K

WHERE=ROOT/'resilience'
OUTPUT=OUT/'resilience'
COUNT={'previous':12,'expanded':24}
FIELDS=('VM','VF','VR','MM','MF','MR','KAP','V_omit','M_omit','min_VM','min_VF','min_VR',
     'min_MM','min_MF','min_MR','sync','independent','iso','V_at5','M_at5')
TOL=ev.TOL


def sources():
    rows,events=wit.candidates()
    evidence={}
    stamp=wit.lock(rows,events)
    for d in DS:
        for f in (wit.raw(d),wit.draw(d)):
            evidence[f]=hashfile(run_dir(f)/'accepted.json')
    return rows,events,stamp,dict(witness=stamp,files=evidence,program=hashfile(Path(__file__)),
        metrics=list(FIELDS),tolerance=TOL,panels=COUNT,signals=list(SIGNALS))


def signed(d,rows,stamp):
    m,a,cats=s.rs.read_draws(wit.draw(d),d,wit.columns(rows),stamp,[wit.raw(d)])
    ref=ev.controls(d)
    require(np.allclose(np.asarray([m[k][0,:24] for k in ('micro_tp','fp','auroc','ap')]),
        ref['full'],atol=1.e-12,rtol=0),'original benchmark drift')
    return dict(ref=ref,cats=cats,counts=np.stack([a[k][:,:24] for k in ('micro_tp','fp','auroc')],-1))


def margins(x,against):
    """Largest held-out margins meeting each separate opponent."""
    return np.stack((x[...,0]-against[...,0].max(-1),
                     against[...,1].min(-1)-x[...,1],
                     x[...,2]-against[...,2].max(-1)),axis=-1)


def ok(m):
    return (m[...,0]>0)&(m[...,1]>=0)&(m[...,2]>=-TOL)


def shifts(ct,ref,cut):
    baseline=ref['trigger'][:,:,:cut]
    m=baseline[:,0].max(1)
    f=baseline[:,1].min(1)
    sync=(ct[:,6]>m[0])&(ct[:,7]<=f[0])&(ct[:,8]>m[2])&(ct[:,9]<=f[2])
    every=(ct[:,8]>m.max())&(ct[:,6]>m.max())&(ct[:,9]<=f.min())&(ct[:,7]<=f.min())
    return sync,every


def groups(d,z,sign,names):
    """Evaluate all paths once per product on the native staircases."""
    lo=np.asarray([g.LEFT[KEYS.index(a)] for a in names],np.int32)
    hi=np.asarray([g.RIGHT[KEYS.index(a)] for a in names],np.int32)
    res={}
    for k,(a,b,y,cal,x,_,_,_) in z.items():
        t,v=scan.sk.sweep(a[:,sign],b[:,sign],y,cal,x,lo,hi)
        res[k]=(t,v)
    return res


def measures(data,indices,access,d,i,num):
    cats=data['cats']
    v=np.stack([values[i,np.searchsorted(grid,indices),1:] for grid,values in access.values()],axis=1)
    require(list(access)==cats,'order')
    union=v.sum(1)
    union[:,3:5]/=len(cats)
    union[:,5]/=num
    return v,union


def omit(products,original):
    # Both sides lose the same product and keep their own original calibrations.
    candidates=products[:,:,[0,1,3]]
    p=candidates.sum(1,keepdims=True)-candidates
    t=original.sum(0,keepdims=True)-original
    n=len(original)
    p[:,:,2]/=n-1
    t[:,:,2]/=n-1
    return margins(p,t)


def calculate(a,states,matrices,controls,product_totals,cut):
    full={}
    held={}
    sync=np.ones(len(states),bool)
    same=sync.copy()
    equal=sync.copy()
    vals={}
    for d in (V,M,K):
        data=controls[d]
        prod,total=measures(data,states,matrices[d],d,a,product_totals[d])
        vals[d]=total
        ref=data['ref']
        if d==K:
            ap=total[:,4]-ref['full'][3,:cut].max()
            require(np.all(ap>=-ev.EPS),'nonpassing AP')
            continue
        full[d]=margins(total[:,[0,1,3]],ref['full'][:3,:cut].T)
        held[d]=omit(prod,data['counts'][:,:cut])
        require(ok(full[d]).all(),'nominal failure')
        plus,worst=shifts(total,ref,cut)
        sync&=plus
        same&=worst
        equal&=total[:,5]>ref['iso'][:cut].max()
    info=np.column_stack([full[V],full[M],ap,ok(held[V]).sum(1),ok(held[M]).sum(1),
              held[V].min(1),held[M].min(1),sync,same,equal,vals[V][:,5],vals[M][:,5]])
    require(info.shape==(len(states),len(FIELDS)) and np.isfinite(info).all(),'shape')
    return info,held,vals


def report(r,grid,metrics,held,cats):
    i,j=int(r['first']),int(r['last'])
    res={k:metrics[:,n] for n,k in enumerate(FIELDS)}
    keep=ok(held[V]).all(1)&ok(held[M]).all(1)
    flags=dict(omit=keep,sync=res['sync']>0,independent=res['independent']>0,iso=res['iso']>0)
    flags['all_three']=keep&flags['sync']&flags['iso']
    best=(res['V_omit']+res['M_omit']).max()
    doc={k:r[k] for k in ('row','panel','signal','arm','first','last','left','right','states','mid')}
    doc.update(best_omissions=int(best),max_V_omissions=int(res['V_omit'].max()),
               max_M_omissions=int(res['M_omit'].max()))
    for k in FIELDS[:7]:
        doc[k+'_worst']=float(res[k].min())
        doc[k+'_best']=float(res[k].max())
    for name,flag in flags.items():
        doc[name]=int(flag.sum())
        if name in ('sync','independent','iso'):
            require(doc[name]==int(r[name]),'repeated perturbations disagree')
        if name in ('omit','all_three','sync'):
            _,a,b=ev.regions(flag[None,:])
            intervals=[ev.interval(grid,i+left,i+right) for left,right in zip(a,b,strict=True)]
            lo,hi,width=max(intervals,default=('','',0.),key=lambda t:t[2])
            doc[name+'_left'],doc[name+'_right'],doc[name+'_width']=lo,hi,width
    row=[]
    for d,x in held.items():
        for m,k in enumerate(cats[d]):
            v=x[:,m]
            lost=(v[:,0]<=0).astype(int)+2*(v[:,1]<0).astype(int)+4*(v[:,2]<-TOL).astype(int)
            counts=np.bincount(lost,minlength=8)
            row.append(dict(row=r['row'],dataset=d,product=k,n=len(lost),
               **dict(zip(('pass','M','F','MF','R','MR','FR','MFR'),counts,strict=True))))
    return doc,row


def run(verify):
    rows,events,stamp,spec=sources()
    if not verify:
        WHERE.mkdir(parents=True,exist_ok=True)
        OUTPUT.mkdir(parents=True,exist_ok=True)
    s.rs.fixed(WHERE/'protocol.json',dict(stamp=digest(spec),spec=spec),verify)
    data={d:signed(d,rows,stamp) for d in DS}
    cats={d:q['cats'] for d,q in data.items()}
    bank={d:scan.inp.products(d,p4.check()) for d in DS}
    sizes={d:sum(int((v[2]==1).sum()) for v in z.values()) for d,z in bank.items()}
    files={}
    docs=[]
    evidence=[]
    for idx,signal in enumerate(SIGNALS):
        separate=[r for r in events if r['signal']==signal]
        names=sorted(set(r['arm'] for r in separate))
        grid=np.load(BASE/signal/'right.npy',allow_pickle=False)
        matrices={d:groups(d,z,idx,names) for d,z in bank.items()}
        for panel,cut in COUNT.items():
            positions=[]
            store=defaultdict(list)
            count=0
            for r in separate:
                if r['panel']!=panel:
                    continue
                states=grid[int(r['first']):int(r['last'])+1]
                require(len(states)==int(r['states']),'wrong density')
                info,held,vals=calculate(names.index(r['arm']),states,matrices,data,sizes,cut)
                out,leave=report(r,grid,info,held,cats)
                out['start']=count
                count+=len(states)
                positions.append(out)
                evidence.extend(leave)
                store['summary'].append(info)
                for d in (V,M):
                    store[d].append(held[d])
                if panel=='expanded':
                    store['quality'].append(np.column_stack([vals[d] for d in DS]))
            for k,v in store.items():
                path=WHERE/panel/signal/(k+'.npy')
                files[str(path.relative_to(WHERE))]=s.rs.stable_array(path,np.concatenate(v),verify)
            docs.extend(positions)
            print(panel,signal,count,'omissions',sum(r['omit'] for r in positions),
                 'all',sum(r['all_three'] for r in positions),
                 'best',max(r['best_omissions'] for r in positions),flush=True)
        del matrices
    for name,rows in [('intervals',docs),('products',evidence)]:
        info=checked_csv(OUTPUT/(name+'.csv'),rows,verify)
        require(info['bytes']<5_000_000,'product CSV size')
        files[name]=info['sha256']
    s.rs.fixed(WHERE/'accepted.json',dict(stamp=digest(spec),files=files,cats=cats),verify)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--verify',action='store_true')
    opt=p.parse_args()
    install()
    run(opt.verify)
