"""P28. Independently assemble every representative and its counterfactuals. Refit paired cutoffs."""
from argparse import ArgumentParser
from collections import Counter
import time
import numpy as np
import cp_choices as choices
from cp_choices import (cc,cd,cm,cr,DS,V,M,K,ROOT,OUT,TAG,PAIRS,NAMES,s,p,load,run_dir,hashfile,co,pr,
              require,install,checked_csv,csv_rows,CHUNKS,REF,DIRECTIONS,hf,masks,KEYS,PANEL,LOC,
              digest,BANK,HERE,PARTS)
import rp_sample as rep
from rp_sample import read,score,registered
from common6 import keyset
from authority import AUTH,allocate
from route_statistics import METRICS,RAW,REPS,SEED

TOL=cd.TOL
LOCK=ROOT/'replay-protocol.json'
FILES=('REPLAY.md','cp_reduce.py','cp_masks.py','cp_choices.py','cp_replay.py',
       '../risk_panorama/rp_sample.py','../gate_limits/rebuild.py','../draw_run.py','../route_statistics.py',
       '../conditional/resample.py','../centering/center.py','../../statistics6.py','../../stats_bootstrap6.py',
       '../operations/control.py','../authority.py')


def source(d):
    return 'concentration-replay-'+d


def tag(d):
    return 'concentration-draw-'+d


def prior(d):
    return rep.run_name('complete',d)


def spec():
    return dict(protocol=cr.check(),authorization=AUTH,files={k:hashfile(HERE/k) for k in FILES},
       parents={k:hashfile(run_dir(k)/'accepted.json') for k in (TAG,*map(prior,DS))},
       nominations=hashfile(BANK/'accepted.json'),metrics=list(METRICS),products=list(RAW),
       seed=SEED,repetitions=REPS,roles=list(PARTS))


def check():
    meta=load(LOCK)
    require(meta['stamp']==digest(meta['design'])==digest(spec()),'representative seal')
    return meta['stamp']


def data():
    rows,columns,refs=choices.inventory(cr.check())
    names=tuple(r['arm']for r in columns)
    require(len(rows)==len(refs)and all(a['case']==b['case'] for a,b in zip(rows,refs,strict=True))
            and names[:len(REF)]==REF and len(names)==len(set(names)),'aliases')
    lookup={t:j for j,t in enumerate(names)}
    mapping={k:np.array([lookup[r[k]]for r in refs])for k in PARTS}
    return rows,columns,names,mapping


def compose(d,ph,cases,cols,names,mapping,bank,indicators,assigned):
    q,_,x=read(d,ph)
    meta=load(run_dir(TAG)/'inputs.json')
    begin,end=assigned['bounds'][masks.ORDER.index((ph,d)):masks.ORDER.index((ph,d))+2]
    require(end-begin==len(q) and meta['order'][ph+'-'+d]==keyset(q),'score order')
    test=assigned['selected'][:,begin:end]
    choices_mask=assigned['column_mask'][:,begin:end]
    cats=sorted({v['category'] for v in q})
    group=np.asarray([cats.index(v['category'])for v in q])
    means=np.stack([bank[d,cat][0].mean(0)for cat in cats])
    def shift(a,b):
        return (means[:,s.STATIC.index(b)]-means[:,s.STATIC.index(a)])[group]
    answer=np.empty((len(names),len(q)),np.float64)
    for j,row in enumerate(cols):
        a,b=row['low'],row['high']
        mask=choices_mask[j]
        if row['mode']=='Bm':
            u=x[a]+np.where(mask,shift(a,b),0.)
        else:
            u=np.where(mask,x[b],x[a])
        answer[j]=u
    require(np.isfinite(answer).all(),'incomplete endpoint')
    ca=indicators['trigger']
    val=indicators['values']
    normal=indicators['median']
    for j,row in enumerate(cases):
        h=ca[NAMES.index(row['gate'])]
        u=cm.NAMES.index(row['code'])
        t=normal[:,u] if row['group']=='median' else float(row['t'])
        decision=(val[:,u]>=t)if row['side']=='concentrated'else(val[:,u]<t)
        use=h&decision
        require(np.array_equal(test[j],use),'applied gate')
        for k,(a,b,mask) in zip(PARTS,choices.targets(row,use,h,h&~use),strict=True):
            expected=x[a]+np.where(mask,shift(a,b),0.) if k=='Bm'else np.where(mask,x[b],x[a])
            require(np.array_equal(expected,answer[mapping[k][j]]),'exact alias '+k)
    return q,np.ascontiguousarray(answer.T)


def metrics(d,names,cols,cal,test):
    c,a=cal
    q,x=test
    cut,v,prod=score(d,names,cal,test)
    cats=sorted(cut.cuts)
    cutmat=np.array([[cut.cuts[cat][arm]for arm in names]for cat in cats])
    thresholds=cutmat[[cats.index(s['category'])for s in q]]
    y=np.array([0 if not r['gold']else 1 if r.get('micro',False)else 2 for r in q],np.int8)
    counts=[]
    for side in ('raw','strict','inclusive'):
        flag=x>thresholds if side=='raw'else (p.merge(x)>p.merge(thresholds)if side=='strict'
                                                   else p.merge(x)>=p.merge(thresholds))
        counts.append(np.array([flag[y==z].sum(0) for z in (1,0)]))
    require(np.array_equal(v[:2],counts[0]),'counts')
    _,rounded,_=score(d,names,(c,p.merge(a)),(q,p.merge(x)))
    require(np.array_equal(rounded[:2],counts[1]),'rounded strict')
    for i in range(0,len(cols),256):
        ix=np.array([j for j in range(i,min(i+256,len(cols)))if cols[j]['mode']!='Bm'],np.int64)
        if len(ix):
            for mat in (a,x,thresholds):
                p.resolution(mat[:,ix],d)
    quality=np.vstack([v[:3],counts[2],counts[1],v[3:],rounded[3:]]).T
    require(np.isfinite(quality).all() and quality.shape==(len(cols),13),'quality')
    if d!=K:
        held=[]
        for i in range(len(prod)):
            keep=np.delete(prod,i,axis=0)
            vals=keep[:,[0,1,5]].sum(0)
            vals[2]/=len(keep)
            held.append(np.stack((vals[0]-vals[0,:24].max(),vals[1,:24].min()-vals[1],
                                  vals[2]-vals[2,:24].max()),1))
        om=np.stack(held,1)
        passed=pr.rs.ok(om)
        a1=np.stack([a[0]-a[0,:24].max() for a in counts])
        a2=np.stack([a[1,:24].min()-a[1]for a in counts])
        score_ok=(v[3]>=v[3,:24].max()-TOL)
        both=score_ok&(rounded[3]>=rounded[3,:24].max()-TOL)
        raw=(a1[0]>0)&(a2[0]>=0)&score_ok
        stable=both&(a1>0).all(0)&(a2>=0).all(0)
        spare=stable&(a1.min(0)>1)&(a2.min(0)>0)
        iso=v[5]>v[5,:24].max()
        omit=passed.all(1)
        full=spare&iso&omit
    else:
        raw=v[4]>v[4,:24].max()+TOL
        stable=raw&(rounded[4]>rounded[4,:24].max()+TOL)
        spare=full=stable
        iso=omit=raw
        om=np.empty((len(names),0,3))
    return cut,dict(cuts=cutmat,labels=y,products=prod,quality=quality,omissions=om,
         raw=raw,stable=stable,spare=spare,iso=iso,omit=omit,full=full)


def build(d,items):
    cases,cols,names,aliases=items
    bank=s.library()
    with np.load(BANK/'mask.npz',allow_pickle=False)as f:
        assigned={k:f[k]for k in f.files}
    assigned['bounds']=np.r_[0,assigned['stops']]
    parts=[]
    with np.load(run_dir(TAG)/'inputs.npz',allow_pickle=False)as evidence:
        for ph in ('cal','test'):
            fields={k:evidence[f'{ph}-{d}-{k}']for k in ('trigger','values','median')}
            part=compose(d,ph,cases,cols,names,aliases,bank,fields,assigned)
            parts.append(part)
            print('assembled',d,ph,part[1].shape,flush=True)
    del assigned
    cal,test=parts
    cuts,values=metrics(d,names,cols,cal,test)
    for m,k in (('W','full'),('G','base_full'),('W','raw'),('G','base24')):
        keep=np.array([r[k]=='1'for r in cases])
        require(values['full'if 'full'in k else'raw'][aliases[m][keep]].all(),'original gates '+k)
    print('independent',d,int(values['full'][aliases['W']].sum()),flush=True)
    return cal,test,cuts,values


def validate(d,stamp,names,quality):
    v,_,cats=s.rs.read_draws(tag(d),d,names,stamp,[source(d)])
    observed=np.stack([v[k][0]for k in METRICS],axis=1)
    require(np.allclose(observed,quality[:,[0,1,2,7,8,9]],atol=TOL,rtol=0),'point equivalence')
    prev=load(run_dir(prior(d))/'accepted.json')['config']
    old,_,cat=s.rs.read_draws(prior(d),d,prev['arms'],prev['stamp'],[rep.source('complete',d)])
    require(cat==cats and all(np.array_equal(v[k][:,:24],old[k][:,:24])for k in METRICS),'matched P27 draws')


def process(d,verify,workers):
    start=time.time()
    stamp=check()
    items=data()
    names=items[2]
    cal,test,cuts,values=build(d,items)
    root=run_dir(source(d))if verify else allocate(source(d),[run_dir(TAG).name,run_dir(prior(d)).name],
              stamp=stamp,dataset=d)
    arrays=p.compress(root/'readout.npz',dict(**values,cal=cal[1],test=test[1]),verify)
    rec=dict(stamp=stamp,cal=keyset(cal[0]),test=keyset(test[0]),columns=list(names),dataset=d,
          config=hashfile(root/'config.json'),archive=arrays,thresholds=cuts.digest,products=sorted(cuts.cuts),
          run=root.name)
    s.rs.fixed(root/'accepted.json',rec,verify)
    print('readout',d,len(names),time.time()-start,flush=True)
    registered(tag(d),d,names,cal,test,cuts,stamp,[source(d)],workers,verify)
    validate(d,stamp,names,values['quality'])
    require(check()==stamp,'seal changed')
    print('accepted',d,verify,time.time()-start,flush=True)


def ready(do_seal):
    before=spec()
    items=data()
    for d in (K,M,V):
        build(d,items)
    require(spec()==before,'inputs changed')
    if do_seal:
        require(not LOCK.exists()and all(not (cd.R/'control'/(name+'-id')).exists()
               for d in DS for name in (source(d),tag(d))),'new replay')
        s.rs.fixed(LOCK,dict(stamp=digest(before),design=before),False)
        print('sealed',check())


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('action',choices=('check','smoke','seal',*DS))
    cli.add_argument('--workers',type=int,default=8)
    cli.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    install()
    if a.action=='check':
        print(check())
    elif a.action in ('seal','smoke'):
        ready(a.action=='seal')
    else:
        process(a.action,a.verify,a.workers)
