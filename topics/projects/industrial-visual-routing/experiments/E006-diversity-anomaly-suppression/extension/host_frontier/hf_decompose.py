"""P26. Direct replay of answers at all selected states, including the reverse directions."""
from argparse import ArgumentParser
import sys
import multiprocessing as mp
import time
import numpy as np
import hf_publish as pub
from hf_report import (hc,hf,co,install,require,digest,hashfile,load,run_dir,read,PANEL,AUX,SIZE,
             checked_csv,ev,s,pr,p,R,HERE,BUNDLE,OUT,REF,DS,V,M,K,SIGNALS,PAIRS,ARMS,TOL,ROOT,DEN)
sys.path.insert(0,str(HERE.parent/'coupled_axes'))
import ca_anchors as am
from ca_anchors import sc,sm,sr,metrics
from authority import AUTH,allocate
from common6 import put

TAG='host-frontier-recheck'
SIGN=ROOT/'diagnostic.json'
SOURCE=('MECHANISM.md','hf_report.py','test_hf_report.py','hf_publish.py','hf_decompose.py',
        '../coupled_axes/ca_anchors.py','../switch_effects/se_compute.py','../switch_effects/se_read.py',
        '../switch_effects/se_metrics.py','../switch_effects/se_permutation.py',
        '../high_side/high_metrics.py','../transmission/thresholds.py')
CACHE=None
W=2


def parameters(mark):
    return dict(protocol=mark,authority=AUTH,analysis=hashfile(BUNDLE/'accepted.json'),
             settings={k:hashfile(OUT/(k+'.csv'))for k in ('cases','origins')},
             parents={k:hashfile(run_dir(hc.name(k))/'accepted.json')for k in SIGNALS},
             sources={k:hashfile(HERE/k)for k in SOURCE})


def check():
    existing=load(SIGN)
    require(digest(existing['spec'])==existing['stamp']==digest(parameters(hc.check())),'recheck signature')
    return existing['stamp']


def case_input(mark):
    rows,links=pub.witness(mark)
    checked_csv(OUT/'cases.csv',rows,True)
    checked_csv(OUT/'origins.csv',links,True)
    require(len(rows)==1506 and sum('I_12' in (r['low'],r['high']) for r in rows)==18,'prespecified coverage')
    return rows


def double_scores(fields,names,rows):
    # Gather actual answer columns directly from the two masks. This path includes I_12.
    left,right=[np.asarray([names.index(r[k])for r in rows])for k in ('low','high')]
    signal=np.asarray([SIGNALS.index(r['signal'])for r in rows])
    threshold=np.asarray([r['t']for r in rows])[:,None]
    masks=[fields[k+'_risk'][signal]>=threshold for k in ('cal','test')]
    alarm=[]
    truth=fields['labels']
    response=[]
    for low,high in ((left,right),(right,left)):
        def gather(phase,gate):
            x=fields[phase+'_scores']
            return np.where(gate,x[high],x[low])
        cal=gather('cal',masks[0])
        test=gather('test',masks[1])
        cut=sm.cut(cal)
        out=[]
        ap=fields['test_scores'][names.index('AP192')]
        orig=fields['test_scores'][low]
        candidates=fields['cal_scores']
        cuts=sm.cut(candidates)
        for prec in (False,True):
            def scale(x):
                return sm.merge(x)if prec else x
            x=scale(test)
            c=scale(cut)
            require(np.array_equal(sm.cut(scale(cal)),c),'calibration monotonicity')
            vals=np.concatenate([metrics(x[i:i+96],c[i:i+96],truth)for i in range(0,len(c),96)])
            new=x>c[:,None]
            raw=scale(orig)>scale(cuts[low])[:,None]
            reference=scale(ap)>scale(cuts[names.index('AP192')])
            code=np.array([new.astype(np.int8)+2*v for v in (raw,reference[None,:])])
            count=np.zeros((len(c),2,2,3,4),np.int32)
            width=np.arange(len(c))[:,None]*24
            for j,both in enumerate(code):
                encoded=width+(masks[1].astype(int)*3+truth)*4+both
                count[:,j]=np.bincount(encoded.ravel(),minlength=24*len(c)).reshape(-1,2,3,4)
            require(np.all(count.sum((2,3,4))==len(truth)),'alarm sum')
            out.append((vals,c,count))
        inclusive=am._inclusive(test,cut,truth)
        response.append(dict(direct=np.stack([v[0]for v in out],1),direct_cuts=np.stack([v[1]for v in out],1),
                  direct_alarms=np.stack([v[2]for v in out],1),direct_inclusive=inclusive))
    return {k:np.stack([r[k]for r in response],1)for k in response[0]}


def product(i):
    rows,items,names,idx,where,verify=CACHE
    meta,fields=items[i]
    path=where/'products'/f'{i:02d}'
    start=time.time()
    cpu=time.process_time()
    active=[rows[j]for j in idx]
    valid=np.unique([names.index(row[k])for row in active for k in ('low','high')])
    require(np.isfinite(fields['normal'][:,valid]).all(),'normal leave-one-out')
    output=double_scores(fields,names,rows)
    computed=am._product_metrics(fields,names,active)
    for k,key in [('direct','observed'),('direct_cuts','cut'),('direct_alarms','alarms')]:
        am._same(output[k][idx],computed[key][:,:,:,W],'replay disagreement '+k)
    am._same(output['direct_inclusive'][idx],computed['inclusive'][:,:,W],'inclusive')
    output.update(computed)
    inputs=p.compress(path/'inputs.npz',fields,verify)
    canonical=s.rs.fixed(path/'order.json',meta,verify)
    outputs=p.compress(path/'effects.npz',output,verify)
    receipt=path/'accepted.json'
    clock=load(receipt)['clock'] if receipt.exists()else dict(start=start,stop=time.time(),cpu=time.process_time()-cpu)
    s.rs.fixed(receipt,dict(index=i,order=hashfile(path/'order.json'),inputs=inputs,results=outputs,
                       clock=clock),verify)
    return i,hashfile(receipt)


def checked(folder,i,h):
    path=folder/'products'/f'{i:02d}'
    receipt=path/'accepted.json'
    require(hashfile(receipt)==h,'receipt drift')
    rec=load(receipt)
    for name,key in [('order.json','order'),('inputs.npz','inputs'),('effects.npz','results')]:
        require(rec[key]==hashfile(path/name),'product file '+name)
    return path


def preferences(fields,names,rows):
    data=[]
    masks=[]
    x=fields['test_scores']
    for r in rows:
        gate=am._gate(fields,r,'test')
        masks.append(gate)
        lo,hi=[x[names.index(r[k])]for k in ('low','high')]
        field=[am._preference(fields['labels'],u,v,gate)for u,v in ((lo,hi),(hi,lo))]
        require(np.allclose(field[0]['omit'],-field[1]['omit'],atol=TOL,rtol=0,equal_nan=True),'reverse omissions')
        data.append({k:np.stack([f[k]for f in field])for k in field[0]})
    return dict(ks_high=np.stack(masks),**{'ks_'+k:np.stack([f[k]for f in data]) for k in data[0]})


def audit(folder,hashes,items,idx,names,rows):
    data=[]
    products=[]
    denom=[]
    for i,h in enumerate(hashes):
        path=checked(folder,i,h)
        meta,fields=items[i]
        products.append(DS.index(meta['dataset']))
        denom.append(int((fields['labels']==1).sum()))
        with np.load(path/'effects.npz',allow_pickle=False)as f:
            data.append({k:f[k]for k in ('observed','controls','inclusive','control_inclusive',
                             'direct','direct_inclusive')})
    require(items[-1][0]['dataset']==K and len(products)==28,'last product KSDD2')
    fields=items[-1][1]
    x={k:np.stack([v[k]for v in data])for k in data[0]}
    groups=np.asarray(products)
    active=[rows[j]for j in idx]
    more=am._summarize(x,fields,names,active,groups,np.asarray(denom))
    full=more['pooled_observed']
    raw=[]
    inclusive=[]
    controls=more['pooled_controls']
    ref_inclusive=[]
    for j,d in enumerate(DS):
        use=groups==j
        raw.append(sm.pool(x['direct'][use].sum(0),use.sum(),DEN[d]))
        inclusive.append(x['direct_inclusive'][use].sum(0))
        ref_inclusive.append(x['control_inclusive'][use].sum(0))
    raw=np.stack(raw)
    inclusive=np.stack(inclusive)
    am._same(raw[:,idx],full[:,:,:,:,W],'direct all methods')
    # Recompute every raw and quantized KSDD2 AP comparison by exact counts near ties.
    comp=raw[2,:,:,:,4,None]-controls[2,None,None,:,:,4]
    wins=comp>0
    labels=fields['labels']>0
    import math
    n=math.lcm(*range(1,len(labels)+1))
    weights=[0]+[n//j for j in range(1,len(labels)+1)]
    base=fields['test_scores']
    ref=[[ev.num(v,labels,weights) for v in a[:len(REF)]]for a in (base,sm.merge(base))]
    for i,d,j in zip(*np.where((abs(comp)<=ev.EPS).any(-1)),strict=True):
        pair=[names.index(rows[i][k])for k in ('low','high')]
        h=am._gate(fields,rows[i],'test')
        score=np.where(h,base[pair[1-d]],base[pair[d]])
        num=ev.num(sm.merge(score)if j else score,labels,weights)
        wins[i,d,j]=[num>v for v in ref[j]]
    rules=am._joint_readouts(raw[:2,:,:,:,None],controls[:2],inclusive[:2,:,:,None],
                         np.stack(ref_inclusive)[:2],wins[:,:,:,None])[:,:,:,0]
    require(rules[:,0,0].all() and np.array_equal(rules[idx],more['readout_wins'][:,:,:,W]),'joint masks')
    pred=np.array([r['rule']for r in rows])
    require(np.array_equal(rules[:,0].all(-1)@p.BITS,pred),'readout identity')
    worst=0.
    for i,r in enumerate(rows):
        for j,d in enumerate(DS):
            expected=np.asarray([r[d+'_'+k] for k in pub.MEASURES])
            am._same(raw[j,i,0,0,:3],expected[:3],'raw alarm')
            diff=raw[j,i,0,0,3:]-expected[3:]
            other=[r[d+'_'+k]for k in ('micro_strict','fp_strict','rounded_auc','rounded_ap','rounded_micro05')]
            am._same(raw[j,i,0,1,:2],np.asarray(other[:2]),'strict alarm')
            delta=raw[j,i,0,1,3:]-np.asarray(other[2:])
            worst=max(worst,abs(diff).max(),abs(delta).max())
            require(np.isfinite(np.r_[diff,delta]).all() and worst<=TOL,
                    f"rank mismatch {r['case']} {d} {diff} {delta}")
            am._same(inclusive[j,i,0,:2],np.asarray([r[d+'_micro_inclusive'],r[d+'_fp_inclusive']]),'inclusive main')
    print('max native scan to direct rank or interpolated recall error',worst,flush=True)
    scored=preferences(fields,names,rows)
    reverse=rules[:,1,0].all(-1).sum()
    require(reverse==0,'unexpected reverse')
    return dict(direct=raw,direct_rules=rules,direct_inclusive=inclusive,eligible=idx,**more,**scored)


def main(action,workers,verify):
    global CACHE
    install()
    mark=hc.check()
    if action=='check':
        print(check(),flush=True)
        return
    rows=case_input(mark)
    if action=='smoke':
        rows=[rows[i]for i in (0,63,628,1270)]
    names=tuple(dict.fromkeys((*REF,*(r[k]for r in rows for k in ('low','high')))))
    idx=np.asarray([i for i,r in enumerate(rows) if 'I_12'not in (r['low'],r['high'])])
    normal=s.library()
    items=[x for d in DS for x in am._product_fields(d,names,normal)]
    require(len(items)==28 and len(idx)>0,'product count')
    if action=='seal':
        require(not SIGN.exists()and not (R/'control'/(TAG+'-id')).exists(),'prior registration')
        spec=parameters(mark)
        s.rs.fixed(SIGN,dict(stamp=digest(spec),spec=spec),False)
        print(check(),flush=True)
        return
    if action=='smoke':
        import tempfile
        scratch=tempfile.TemporaryDirectory(dir=R/'tmp')
        from pathlib import Path
        folder=Path(scratch.name)
    else:
        stamp=check()
        folder=run_dir(TAG) if verify else allocate(TAG,[run_dir(hc.name(k)).name for k in SIGNALS],
                             stamp=stamp,cases=len(rows),centerable=len(idx))
    CACHE=rows,items,names,idx,folder,verify
    with mp.get_context('fork').Pool(workers)as pool:
        out=[]
        for j,h in pool.imap(product,range(len(items)),chunksize=1):
            require(j==len(out),'product index')
            out.append(h)
            print(j,items[j][0]['product'],flush=True)
    arrays=audit(folder,out,items,idx,names,rows)
    print('passed all',len(rows),len(idx),arrays['direct'].shape,flush=True)
    if action=='smoke':
        scratch.cleanup()
        return
    summary=p.compress(folder/'totals.npz',arrays,verify)
    require(check()==stamp,'inputs changed')
    s.rs.fixed(folder/'accepted.json',dict(stamp=stamp,run=folder.name,config=hashfile(folder/'config.json'),
           totals=summary,pieces=out,points=len(rows),diagnosed=len(idx)),verify)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('action',choices=('smoke','seal','check','run'))
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    main(args.action,args.workers,args.verify)
