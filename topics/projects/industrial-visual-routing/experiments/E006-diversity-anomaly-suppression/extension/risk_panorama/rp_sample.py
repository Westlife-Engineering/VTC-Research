"""Use actual response rows and paired E006 recalibration at the full intersection."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import sys
import time
import numpy as np
import rp_compute as rc
import rp_overlap as overlap
import rp_data as rd
from rp_data import (ROOT,OUT,HERE,DS,V,M,K,REF,p,s,hf,install,allocate,R,checked_csv,
          require,load,digest,hashfile,run_dir,CHUNKS,TOL,RISKS,DIRECTIONS,csv_rows,AUTH)
from rebuild import read,score
from common6 import keyset
from statistics6 import calibrate
from draw_run import registered
sys.path.insert(0,str(HERE.parent/'paired_replay'))
import pr_run as pr
from pr_stats import indices

SEEN=(('MS0060',37961,1.95),('MS0281',37859,1.51),('MS0296',4106,1.4),
      ('MS0296',4152,1.25),('MS0297',38127,1.32),('MS0298',38127,1.25),('MS0307',4152,1.3))
FILES=('REPLAY.md','rp_sample.py','rp_overlap.py','../paired_replay/pr_run.py',
       '../paired_replay/pr_stats.py','../route_statistics.py','../draw_run.py',
       '../centering/center.py','../gate_limits/rebuild.py')
PHASES=('first','complete')


def source(which,d):
    return 'panorama-'+which+'-raw-'+d


def run_name(which,d):
    return 'panorama-'+which+'-draw-'+d


def label(n,which,kind='W'):
    return kind+('F'if which=='first'else'P')+f'{n+1:05d}'


def early():
    for j,(sig,number,t)in enumerate(SEEN):
        for direction,off in (('forward',0.),('forward',-.1),('forward',-.05),
                              ('forward',.05),('forward',.1),('reverse',0.)):
            a,b=hf.PAIRS[number-1]
            h=hf.NUM[b,a]if direction=='reverse'else number-1
            yield dict(source=j+1,role=direction,offset=off,signal=sig,index=h,t=t+off)


def rows_for(which):
    if which=='first':
        rows=list(early())
    else:
        records=csv_rows(OUT/'segments'/'complete.csv')
        rows=[dict(source=i+1,role='forward',offset=0.,signal=r['signal'],
                 index=int(r['index']),t=float(r['midpoint']))for i,r in enumerate(records)]
    result=[]
    for i,r in enumerate(rows):
        h=r['index']
        lo,hi=hf.PAIRS[h]
        centered='I_12'not in (lo,hi)
        result.append(dict(case=label(i,which),bm=label(i,which,'B')if centered else '',
          **r,arm=f'HF{h+1:05d}',low=lo,high=hi,position=DIRECTIONS.index(h),
          joint=int(r['role']=='forward'and not r['offset'])))
    return result


def columns(rows):
    baseline=tuple(dict.fromkeys((*REF,*(r[k]for r in rows for k in ('low','high')))))
    ids=(*baseline,*(r['case']for r in rows),*(r['bm']for r in rows if r['bm']))
    require(len(set(ids))==len(ids),'column alias')
    return baseline,ids


def readings(rows,stamp):
    groups=defaultdict(list)
    bound={}
    for j,r in enumerate(rows):
        groups[r['signal']].append(j)
    measure={d:np.empty((len(rows),13))for d in DS}
    for sig,take in groups.items():
        root,h,grid,axes=overlap.header(sig,stamp)
        bound[sig]=hashfile(root/'accepted.json')
        for a,b in CHUNKS:
            ids=[j for j in take if a<=rows[j]['position']<b]
            if not ids:
                continue
            _,data=overlap.piece(root,h,a,b)
            with data:
                line=np.asarray([rows[j]['position']-a for j in ids])
                threshold=np.asarray([rows[j]['t']for j in ids])
                state=np.searchsorted(grid,threshold)
                out=data['line'].astype(np.int64)*len(grid)+data['state']
                ok=out[data['diagnoses'][:,-1]]
                hits=np.isin(line*len(grid)+state,ok)
                for j,pos,passed in zip(ids,state,hits,strict=True):
                    require(not rows[j]['joint']or passed,'missing complete interval')
                    rows[j]['state']=int(pos)
                    rows[j]['full']=int(passed)
                for d in DS:
                    k=np.searchsorted(axes[d],threshold)
                    measure[d][ids]=np.column_stack((data[d+'_counts'][line,k],data[d+'_rank'][line,k]))
    return bound,measure


def register(which,mode):
    stamp=rc.check()
    baseline=pr.check()
    rows=rows_for(which)
    bound,expected=readings(rows,stamp)
    origins=run_dir(rd.TAG)
    if which=='complete':
        receipt=load(origins/'accepted.json')
        require(receipt['stamp']==stamp and all(receipt['signals'][k]==v for k,v in bound.items()),
                'complete grid')
    locks=ROOT/('draw-'+which+'-v2.json')
    base,ids=columns(rows)
    cfg=dict(authorization=AUTH,sweep=stamp,resampling=baseline,columns=list(ids),
          gate=hashfile(origins/('accepted.json'if which=='complete'else 'inputs.json')),
          rows=digest(rows),panels=bound,source={k:hashfile(HERE/k)for k in FILES},phase=which,
          plans={d:hashfile(run_dir(pr.tag(d))/'accepted.json') for d in DS})
    if which=='first':
        original=load(ROOT/'draw-first.json')
        require(original['stamp']==digest(original['config']) and
            original['config']['source']['rp_sample.py']==hashfile(ROOT/'sample-v1.py') and
            all(cfg[k]==v for k,v in original['config'].items() if k!='source') and
            all(cfg['source'][k]==v for k,v in original['config']['source'].items() if k!='rp_sample.py'),
            'original design or cases changed')
    if mode=='seal':
        require(not locks.exists()and all(not(R/'control'/(f(which,d)+'-id')).exists()
                            for f in (source,run_name)for d in DS),'prior record')
        s.rs.fixed(locks,dict(config=cfg,stamp=digest(cfg)),False)
    rec=load(locks)
    require(rec['config']==cfg and rec['stamp']==digest(cfg),'sample plan')
    checked_csv(OUT/'recheck'/which/'cases.csv',rows,mode!='seal'or which=='first')
    return rec['stamp'],rows,expected


def build(d,ph,rows,bank,stamp):
    q,_,x=read(d,ph)
    prior=load(run_dir(rd.TAG)/'inputs.json')
    require(keyset(q)==prior['products'][d][ph],'image order')
    axis=rd.fields(ph,d,stamp)
    base,names=columns(rows)
    score=np.empty((len(q),len(names)),np.float64)
    for j,k in enumerate(base):
        score[:,j]=x[k]
    products=sorted({u['category']for u in q})
    refs=np.stack([bank[d,v][0].mean(0)for v in products])
    order=np.asarray([products.index(u['category'])for u in q])
    gate=np.empty((len(rows),len(q)),bool)
    pos=len(base)+len(rows)
    for i,r in enumerate(rows):
        lo,hi=r['low'],r['high']
        mask=axis[RISKS.index(r['signal'])]>=r['t']
        gate[i]=mask
        score[:,len(base)+i]=np.where(mask,x[hi],x[lo])
        if r['bm']:
            require(names[pos]==r['bm'],'shift alignment')
            shift=refs[:,s.STATIC.index(hi)]-refs[:,s.STATIC.index(lo)]
            score[:,pos]=x[lo]+np.where(mask,shift[order],0.)
            pos+=1
    require(np.isfinite(score).all() and pos==len(names),'coverage')
    return q,score,gate


def measurements(d,rows,expected,cal,test):
    base,names=columns(rows)
    c,a,g=cal
    u,x,h=test
    cuts,raw,product=score(d,names,(c,a),(u,x))
    _,merged,_=score(d,names,(c,p.merge(a)),(u,p.merge(x)))
    thresholds=np.stack([[cuts.cuts[row['category']][k]for k in names]for row in u])
    eq=p.merge(x)>=p.merge(thresholds)
    y=np.asarray([0 if not r['gold']else 1 if r.get('micro',False)else 2 for r in u])
    # Only W and actual language responses have the 1/8-grid property. Bm adds
    # a normal-data mean difference which is in general off-grid.
    stop=len(base)+len(rows)
    for matrix in (x,a,thresholds):
        p.resolution(matrix[:,:stop],d)
    strict=p.merge(x)>p.merge(thresholds)
    require(np.array_equal(eq[:,:stop],(x>thresholds-1e-6)[:,:stop]) and
        np.array_equal(strict[:,:stop],(x>thresholds+1.e-6)[:,:stop]),'resolution')
    require(np.array_equal(merged[:2],np.stack([strict[y==z].sum(0)for z in (1,0)])),
            'all strict alarms including Bm')
    print(d,'Bm off grid, inclusive/strict discrepancies',
          int(np.sum((eq!=(x>thresholds-1.e-6))[:,stop:])),
          int(np.sum((strict!=(x>thresholds+1.e-6))[:,stop:])),flush=True)
    inc=np.stack([eq[y==z].sum(0)for z in (1,0)])
    sl=slice(len(base),len(base)+len(rows))
    observed=np.vstack([raw[:3],inc,merged[:2],raw[3:],merged[3:]]).T
    diff=observed[sl]-expected[d]
    require(np.all(diff[:,:7]==0)and abs(diff[:,7:]).max()<=TOL,'scan replay')
    if d!=K:
        held=[]
        for i in range(len(product)):
            q=np.delete(product,i,axis=0)
            v=q[:,[0,1,5]].sum(0)
            v[2]/=len(q)
            held.append(np.stack((v[0,sl]-v[0,:24].max(),v[1,:24].min()-v[1,sl],
                          v[2,sl]-v[2,:24].max()),axis=1))
        om=np.stack(held,axis=1)
        drop=((om[:,:,0]>0)&(om[:,:,1]>=0)&(om[:,:,2]>=-TOL)).all(1)
        g1=np.minimum.reduce([r[0,sl]-r[0,:24].max()for r in (raw,merged,inc)])
        g2=np.minimum.reduce([r[1,:24].min()-r[1,sl]for r in (raw,merged,inc)])
        g3=np.minimum.reduce([r[3,sl]-r[3,:24].max()for r in (raw,merged)])
        good=drop&(g1>1)&(g2>=1)&(g3>=-TOL)&(raw[5,sl]>raw[5,:24].max())
    else:
        good=(raw[4,sl]>raw[4,:24].max())&(merged[4,sl]>merged[4,:24].max())
        om=np.empty((len(rows),0,3))
    require(np.all(good[np.array([r['full']for r in rows],bool)]),'independent candidate check')
    return cuts,dict(quality=observed,omissions=om,full=good,products=product,labels=y,
           test_gate=h,cal_gate=g,test=x,cal=a)


def process(which,d,stamp,rows,expected,verify,workers):
    start=time.time()
    base,names=columns(rows)
    bank=s.library()
    origin=rd.study.check()
    cal,test=[build(d,ph,rows,bank,origin)for ph in ('cal','test')]
    cuts,arrays=measurements(d,rows,expected,cal,test)
    root=run_dir(source(which,d))if verify else allocate(source(which,d),
        [run_dir(rd.TAG).name,run_dir(pr.source(d)).name],stamp=stamp,dataset=d)
    arrays['cuts']=np.asarray([[cuts.cuts[k][n]for n in names]for k in sorted(cuts.cuts)])
    archive=p.compress(root/'values.npz',arrays,verify)
    s.rs.fixed(root/'accepted.json',dict(run=root.name,dataset=d,stamp=stamp,cuts=cuts.digest,
       products=sorted(cuts.cuts),cal=keyset(cal[0]),test=keyset(test[0]),columns=list(names),
       config=hashfile(root/'config.json'),archive=archive),verify)
    registered(run_name(which,d),d,names,cal[:2],test[:2],cuts,stamp,[source(which,d)],workers,verify)
    v,t,cats=s.rs.read_draws(run_name(which,d),d,names,stamp,[source(which,d)])
    orig=load(run_dir(pr.tag(d))/'accepted.json')['config']
    old,_,labels=s.rs.read_draws(pr.tag(d),d,orig['arms'],orig['stamp'],[pr.source(d)])
    require(cats==labels and all(np.array_equal(v[k][:,:24],old[k][:,:24])for k in v),'P26c draws')
    a=np.stack([v[k][0]for k in s.rs.METRICS],1)
    require(np.allclose(a,arrays['quality'][:,[0,1,2,7,8,9]],rtol=0,atol=TOL),'assessment point')
    print('accepted',which,d,len(names),time.time()-start,flush=True)


if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('phase',choices=PHASES)
    ap.add_argument('action',choices=('seal','check',*DS))
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--workers',default=4,type=int)
    a=ap.parse_args()
    install()
    version,rows,expected=register(a.phase,a.action)
    print(a.phase,len(rows),version,flush=True)
    if a.action in DS:
        process(a.phase,a.action,version,rows,expected,a.verify,a.workers)
