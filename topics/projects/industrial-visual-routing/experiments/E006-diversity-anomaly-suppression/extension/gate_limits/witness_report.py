"""Intervals conditional on the P23 scans. Full precision, recalibrated in each draw."""
import argparse
import numpy as np
from itertools import groupby
from pathlib import Path
from statistics6 import _prepare,calibrate
import witness_run as w
from witness_run import (s,ev,REF,DS,BASELINE,ROOT,OUT,REPORT,KEYS,BASE,hashfile,require,
               load,install,run_dir,checked_csv,digest,csv_rows)
from limit_screen import V,M,K
from rebuild import pick

EXTRA='C4152_mean4_1p2'
FOCUS=('GW00001','GW00002','GW00003','GW03171',EXTRA)
METRICS=s.rs.METRICS
Q=(.025,.975)
INP=('mean4','CT4152',1.2)
STAT=ROOT/'cases'


def dump(name,rows,verify):
    info=checked_csv(REPORT/(name+'.csv'),rows,verify)
    require(info['bytes']<5_000_000,'split CSV')
    return info


def band(raw,cut,k):
    """Supremum over candidate-control pairs via the two extrema in each draw."""
    base=raw[1:]-raw[:1]
    sign=-1 if k=='fp' else 1
    ans=base[:,cut:]*sign
    ref=base[:,:len(REF)]*sign
    high=ans.max(1)-ref.min(1)
    low=ans.min(1)-ref.max(1)
    return float(np.quantile(np.maximum(high,-low),.95)),float(np.quantile(high,1-.05/7))


def supplement(d,verify):
    names=(*REF,EXTRA)
    c,a=pick(d,'cal',(INP,))
    q,x=pick(d,'test',(INP,))
    cuts=calibrate(d,c,a,arm_ids=names)
    cal=_prepare(d,'cal',c,a,names,{})
    test=_prepare(d,'test',q,x,names,{})
    require(not cal.groups&test.groups and not cal.ids&test.ids,'leakage')
    large,small=s.rs.evaluate(cal,test,cuts.cuts,0,len(names))
    path=STAT/d
    metadata=dict(cuts=cuts.digest,cal=cal.sha256,test=test.sha256,columns=list(names),rule=list(INP),
              code=hashfile(Path(__file__)),seed=s.rs.SEED,reps=s.rs.REPS,products=list(test.products),
              fields=list(METRICS),raw=list(s.rs.RAW))
    files={k:s.rs.stable_array(path/(k+'.npy'),v,verify) for k,v in (('draws',large),('summary',small))}
    s.rs.fixed(path/'accepted.json',dict(parameters=metadata,files=files),verify)
    return large,small


def win(d,x,ref):
    j=METRICS.index
    if d==K:
        return x[j('ap')]>ref[j('ap')]
    return ((x[j('micro_tp')]>ref[j('micro_tp')])&(x[j('fp')]<=ref[j('fp')])
            &(x[j('auroc')]>=ref[j('auroc')]-ev.TOL))


def orient(k):
    return -1. if k=='fp' else 1.


def assessed(d,rows,stamp,verify):
    names=w.columns(rows)
    values,prod,cats=s.rs.read_draws(w.draw(d),d,names,stamp,[w.raw(d)])
    add,raw=supplement(d,verify)
    for j,k in enumerate(METRICS):
        require(np.array_equal(values[k][:,:len(REF)],add[j,:,:len(REF)]),'bootstrap controls changed')
        values[k]=np.column_stack([values[k],add[j,:,-1]])
    for j,k in enumerate(s.rs.RAW):
        require(np.array_equal(prod[k][:,:len(REF)],raw[:,j,:len(REF)]),'product details changed')
        prod[k]=np.column_stack([prod[k],raw[:,j,-1]])
    return (*names,EXTRA),values,prod,cats


def exact_masks(d,rows,mat):
    sel=np.zeros(len(rows),np.uint32)
    batches={}
    for j,r in enumerate(rows):
        idx=KEYS.index(r['arm'])
        a=idx//w.scan.CHUNK*w.scan.CHUNK
        batches.setdefault((r['signal'],a),[]).append((j,idx,r['t']))
    signed=w.source()
    axes={k:np.load(run_dir(w.scan.tag(k))/(d+'.npy'),allow_pickle=False) for k in w.SIGNALS}
    for (signal,a),group in batches.items():
        path,r=w.piece(signal,a,signed)
        f=path/(d+'.npy')
        require(hashfile(f)==r['files'][d],'comparison evidence')
        exact=np.load(f,allow_pickle=False,mmap_mode='r')
        for j,i,t in group:
            sel[j]=exact[i-a,np.searchsorted(axes[signal],t)]
    diff=np.bitwise_xor(sel,mat)
    if d==K:
        print('K exact tie checks differ',int((diff!=0).sum()),flush=True)
    else:
        require(not diff.any(),'P23 independent victory check '+d)
    return sel


def report(d,rows,stamp,verify):
    names,values,prod,cats=assessed(d,rows,stamp,verify)
    n=len(BASELINE)
    lim=len(names)
    bands=[]
    focus=[]
    details=[]
    products=[]
    refs=list(dict.fromkeys((*REF,'ST','D','D1_neighbors_10','X_RO_2_ZO','X_RO_8_ZO','X_RO_2_FO','X_RO_8_FR')))
    metric=tuple(('ap',) if d==K else ('micro_tp','fp','auroc'))
    m=len(REF)
    masks={}
    pts=np.stack([values[k][0] for k in METRICS])
    candidate=np.zeros(lim-n,np.uint32)
    for i in range(m):
        candidate|=win(d,pts[:,n:],pts[:,i,None]).astype(np.uint32)<<i
    exact=exact_masks(d,rows,candidate[:-1])
    if d==K:
        for a in np.flatnonzero(exact!=candidate[:-1]):
            for k in range(m):
                if int(exact[a]^candidate[a])&(1<<k):
                    require(abs(values['ap'][0,a+n]-values['ap'][0,k])<=ev.EPS,'large AP discrepancy')
    candidate[:-1]=exact
    require(candidate[-1]==ev.FULL,'CT4152 supplemental rank')
    bundle={}
    for j,k in enumerate(METRICS):
        data=values[k]
        half,one=band(data,n,k)
        sign=orient(k)
        bands.append(dict(dataset=d,metric=k,comparisons=(lim-n)*m,radius=half,one_sided=one,
                  primary=int(k in metric)))
        for f in FOCUS:
            for ref in refs:
                delta=data[:,names.index(f)]-data[:,names.index(ref)]
                lo,hi=np.quantile(delta[1:],Q)
                focus.append(dict(dataset=d,code=f,reference=ref,metric=k,delta=delta[0],
                  low=lo,high=hi,sim_low=delta[0]-half,sim_high=delta[0]+half))
        if k not in metric:
            continue
        raw=data[:,n:]*sign
        env=(data[:,:m]*sign).max(1)
        against=raw-env[:,None]
        lo,hi=np.quantile(against[1:],Q,axis=0)
        cert=against[0]-one
        bundle[k]=dict(delta=against[0],low=lo,high=hi,one=cert)
        masks[k]=against>0 if k in ('ap','micro_tp') else against>=(-ev.TOL if k=='auroc' else 0)
    ok=np.logical_and.reduce(list(masks.values()))
    rate=ok[1:].mean(0)
    for j,name in enumerate(names):
        if j<n:
            continue
        r=j-n
        item=dict(dataset=d,code=name,**{k:values[k][0,j] for k in METRICS},mask=ev.string(candidate[r]),
                  draws_win_fraction=rate[r])
        for k,collection in bundle.items():
            item.update({k+'_'+dest:a[r] for dest,a in collection.items()})
        details.append(item)
    for i,cat in enumerate(cats):
        for k in dict.fromkeys((*FOCUS,*refs)):
            products.append(dict(dataset=d,category=cat,code=k,
                     **{field:v[i,names.index(k)] for field,v in prod.items()}))
    for k,z in [('quality',details),('contrasts',focus),('focus_products',products),('bounds',bands)]:
        dump(d+'_'+k,z,verify)
    print('written',d,len(names),[(r['code'],r['draws_win_fraction'])for r in details if r['code'] in FOCUS],flush=True)


def combine(rows,events,verify):
    all_names=[r['code'] for r in rows]+[EXTRA]
    docs=[]
    ds={d:{r['code']:r for r in csv_rows(REPORT/(d+'_quality.csv'))} for d in DS}
    for code in all_names:
        m=ev.FULL
        data=dict(code=code)
        for d in DS:
            q=ds[d][code]
            m&=ev.bits(q['mask'])
            data.update({d+'_'+k:q[k] for k in (*METRICS,'draws_win_fraction')})
        data.update(mask=ev.string(m),wins=int(m).bit_count())
        docs.append(data)
    reports={r['code']:r for r in docs}
    visits=[]
    for event in events:
        mask=ev.GROUPS[event['panel']]
        require(ev.bits(reports[event['mid']]['mask'])&mask==mask,'midpoint witness')
        if event['panel']!='expanded':
            continue
        for side in ('inside_left','inside_right','before','after'):
            r=reports[event[side]]
            require((int(r['wins'])==24)==side.startswith('inside'),'boundary transition')
        for part,outside,inside in [('left','before','inside_left'),('right','after','inside_right')]:
            a,b=reports[event[outside]],reports[event[inside]]
            lost='|'.join(k for k,val in zip(REF,a['mask'],strict=True)if val=='0')
            changes={d+'_'+k:float(b[d+'_'+k])-float(a[d+'_'+k]) for d in DS for k in METRICS}
            visits.append(dict(row=event['row'],signal=event['signal'],arm=event['arm'],side=part,
                 bound=event[part],outside=event[outside],inside=event[inside],lost=lost,**changes))
    dump('outcomes',docs,verify)
    dump('edges',visits,verify)
    print('verified',len(visits),'boundary crossings',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset',choices=(*DS,'combine'))
    ap.add_argument('--verify',action='store_true')
    opt=ap.parse_args()
    install()
    cases,events=w.candidates()
    stamp=w.lock(cases,events)
    if opt.dataset=='combine':
        combine(cases,events,opt.verify)
    else:
        report(opt.dataset,cases,stamp,opt.verify)
