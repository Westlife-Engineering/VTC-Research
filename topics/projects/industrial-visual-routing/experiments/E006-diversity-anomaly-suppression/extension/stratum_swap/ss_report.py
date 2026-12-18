"""P21e paired intervention summaries. Keep common assignment counts, never sum marginal tails."""
from argparse import ArgumentParser
import numpy as np
import ss_compute as ss
import ss_parent
from ss_compute import (ts,s,ARMS,INDEX,HERE,OUT,TAG,check,run_dir,hashfile,load,require,groups,
                          LEVELS,MOVES,RISK,REGIONS,MODES,TOL)

NAMES=('high','low','both','whole','joint','high_ap','high_auc','low_ap','low_auc','whole_L','whole_U')
KEYS=('high_ap','high_auc','low_ap','low_auc','W_L_ap','W_U_ap','W_L_auc','W_U_auc',
      'W_L_high_high','W_L_low_low','W_L_highpos','W_L_lowpos','W_U_high_high','W_U_low_low','W_U_highpos','W_U_lowpos')
TRUTH=('normal','micro','other')
REPS=4095


def table(key,rows,verify):
    info=s.checked_csv(OUT/(key+'.csv'),rows,verify)
    require(info['bytes']<5_000_000,'chunk '+key)


def open_run():
    stamp=check()
    root=run_dir(TAG)
    rec=load(root/'accepted.json')
    require(rec['run']==root.name and rec['config']==hashfile(root/'config.json') and rec['stamp']==stamp
            and len(rec['pieces'])==len(ARMS) and rec['table']['sha256']==hashfile(OUT/'directions.csv'),
            'signed summary')
    arrays={}
    for k,h in rec['arrays'].items():
        path=root/(k+'.npy')
        require(hashfile(path)==h,'data changed')
        arrays[k]=np.load(path,allow_pickle=False)
    require(np.array_equal(INDEX,arrays['index']),'index')
    return root,rec,arrays


def read(root,rec,i):
    path=root/'pieces'/f'{i:03d}'
    require(hashfile(path/'accepted.json')==rec['pieces'][i],'arm receipt')
    ts.accepted_part(path,dict(index=i,arm=ARMS[i],stamp=rec['stamp']),('metrics','pairs'))
    v,parts=[ts.open_array(path,k)for k in ('metrics','pairs')]
    return v,parts


def response(v,parts):
    # Shape [level, manipulation, shared allocation, precision, diagnostic].
    high=v[...,1,0,:]-v[...,0,0,:]
    low=v[...,0,1,:]-v[...,1,1,:]
    whole=v[...,2:3,2,:]-v[...,:2,2,:]
    pair=parts[...,2:3,:]-parts[...,:2,:]
    require(np.allclose(pair.sum(-1),whole[...,1],atol=TOL,rtol=0),'AUROC partition')
    require(np.allclose(pair[...,0,1],0.,atol=TOL,rtol=0)and
            np.allclose(pair[...,1,0],0.,atol=TOL,rtol=0),'unchanged pairs')
    z=np.concatenate((high,low,whole[...,0],whole[...,1],pair[...,0,:],pair[...,1,:]),-1)
    require(z.shape==(2,3,4096,2,len(KEYS))and np.isfinite(z).all(),'contrast shape')
    return z


def flags(z):
    h=(z>TOL).all(-2)
    high=h[...,:2].all(-1)
    low=h[...,2:4].all(-1)
    whole=h[...,4:6].all(-1)
    return np.stack((high,low,high&low,whole,high&low&whole,*[h[...,j]for j in range(6)]),-1)


def support(data,verify):
    truth=data['truth']
    observed=data['masks'][0,0,0]
    out=[]
    for i,k in enumerate(LEVELS):
        for j,name in enumerate(MOVES):
            mask=data['masks'][i,j,1:]
            for c,label in enumerate(TRUTH):
                take=truth==c
                h=observed[take].sum()
                varying=np.any(mask[:,take]!=observed[take],axis=0)
                shift=np.count_nonzero(mask[:,take]!=observed[take],axis=1)
                require(np.all(shift%2==0),'paired movement')
                out.append(dict(level=ts.LEVELS[k],move=name,truth=label,rows=take.sum(),high=h,
                   low=take.sum()-h,moved_ever=varying.sum(),fixed=take.sum()-varying.sum(),mean=shift.mean(),
                   minimum=shift.min(),maximum=shift.max(),never_moved=(shift==0).sum()))
    table('support',out,verify)


def summary(v):
    y=v[1:]
    return dict(observed=v[0],mean=y.mean(),sd=y.std(ddof=1),q025=np.quantile(y,.025),q975=np.quantile(y,.975),
              higher=(y>v[0]+TOL).sum(),tied=(abs(y-v[0])<=TOL).sum(),atleast=(y>=v[0]-TOL).sum(),
              positive=(y>TOL).sum())


def effect(z):
    # Effects at fixed draw. Fourth value is the non-additive part of changing both classes.
    require(np.allclose(z[:,:,0],z[:,:1,0],atol=TOL,rtol=0),'same original')
    cross=z[:,2]-z[:,1]-z[:,0]+z[:,0,0,None]
    return np.concatenate((z,cross[:,None]),axis=1)


def report(verify):
    s.install()
    root,rec,data=open_run()
    support(data,verify)
    by=groups()
    reads=[]
    strips=[]
    numeric={k:np.zeros((2,4,4096,2,len(KEYS)))for k in by}
    for i,name in enumerate(ARMS):
        v,pair=read(root,rec,i)
        z=response(v,pair)
        direct=flags(z)
        require(np.array_equal(direct[0,0,0,[0,1,9,10]],data['prior'][i,[0,1,4,5]]),'P21d outcomes')
        reads.append(direct)
        measure=effect(z)
        for g,ids in by.items():
            if i in ids:
                numeric[g]+=measure
        local=[]
        base=dict(index=i,arm=name,family=s.POLICY[name]['family']if name!=ss.FOCUS else name,
             AP192=int(data['control'][i,s.REF.index('AP192')]),prior_pass=int(data['prior'][i,-1]))
        for a,l in enumerate(LEVELS):
            for b,m in enumerate(MOVES):
                row=dict(**base,level=ts.LEVELS[l],move=m)
                for j,k in enumerate(NAMES):
                    row[k]=int(direct[a,b,0,j])
                    row[k+'_draws']=int(direct[a,b,1:,j].sum())
                local.append(row)
        strips.extend(local)
        # Compact by arm and precision. Divisors and the sign direction are shared.
        r=measure[:,:,1:]
        mean=r.mean(2)
        raw=measure[:,:,0]
        larger=(r>raw[:,:,None]+TOL).sum(2)
        equal=(np.abs(r-raw[:,:,None])<=TOL).sum(2)
        positive=(r>TOL).sum(2)
        for a,l in enumerate(LEVELS):
            for b,m in enumerate((*MOVES,'interaction')):
                for h,mode in enumerate(MODES):
                    q=dict(**base,level=ts.LEVELS[l],move=m,mode=mode)
                    for j,k in enumerate(KEYS):
                        here=(a,b,h,j)
                        q.update({k:raw[here],k+'_mean':mean[here],k+'_higher':larger[here],
                                  k+'_tied':equal[here],k+'_positive':positive[here]})
                    if i%75==0 and not (a or b or h):
                        chunk=[]
                    chunk.append(q)
        if (i+1)%75==0 or i+1==len(ARMS):
            table('responses/arms_'+str(i//75),chunk,verify)
    actual=np.stack(reads)
    previous=ss_parent.parent()
    require(np.array_equal(actual[:,:,2,:,NAMES.index('both')],previous[:,list(LEVELS)]),
            'every original and shuffled P21d direction')
    past=[]
    for family,ids in by.items():
        v=previous[ids].sum(0)
        for j,label in enumerate(ts.LEVELS):
            past.append(dict(group=family,level=label,selected=int(j in LEVELS),
                directions=len(ids),**summary(v[j])))
    table('parent',past,verify)
    table('direction_checks',strips,verify)
    distribution=[]
    pooled=[]
    for label,idx in by.items():
        counts=actual[idx].sum(0)
        arrays=effect(counts)
        group=numeric[label]/len(idx)
        span=[]
        for i,l in enumerate(LEVELS):
            for j,move in enumerate((*MOVES,'interaction')):
                ctx=dict(family=label,directions=len(idx),level=ts.LEVELS[l],move=move)
                for k,name in enumerate(NAMES):
                    distribution.append(dict(**ctx,condition=name,**summary(arrays[i,j,:,k])))
                for h,mode in enumerate(MODES):
                    for k,name in enumerate(KEYS):
                        pooled.append(dict(**ctx,mode=mode,metric=name,**summary(group[i,j,:,h,k])))
                for a,r in enumerate(arrays[i,j]):
                    span.append(dict(draw=a,level=ts.LEVELS[l],move=move,**dict(zip(NAMES,r,strict=True))))
        table('draws/'+label,span,verify)
    table('aggregate',distribution,verify)
    table('effects',pooled,verify)
    observed=[v for v in distribution if v['move']=='both' and v['condition']=='both']
    require([int(q['atleast'])for q in observed]==[q['atleast']for q in past if q['selected']],
            'shared P21d counts')
    print('shared',[(q['family'],q['level'],q['observed'],q['atleast'])for q in observed])
    print('verified',verify)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    report(cli.parse_args().verify)
