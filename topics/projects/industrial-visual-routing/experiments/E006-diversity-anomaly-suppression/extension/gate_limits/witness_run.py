"""Rebuild and independently recalibrate interval witnesses with the original E006 scorer."""
import argparse
import collections
import time
import numpy as np
import limit_screen as ev
from limit_screen import (KEYS, DS, SIGNALS, BASE, REF, GROUPS, DIR, OUT, ROOT, P22, scan, g, p4, s,
                         hashfile,load,run_dir,require,checked_csv,csv_rows,digest,install)
from rebuild import QUICK,read,score
from authority import AUTH,allocate
from draw_run import registered
from statistics6 import calibrate
from common6 import keyset

REPORT=OUT/'witness'
LOCK=ROOT/'witness.json'
PHASE=('cal','test')
BASELINE=tuple(dict.fromkeys((*REF,*g.ALIAS)))
STRIDE=768


def draw(d):
    return 'gate-recheck-assess-'+d


def raw(d):
    return 'gate-recheck-raw-'+d


def inputs(d):
    return [scan.tag(k) for k in SIGNALS]+[k for phase in PHASE for k in
       (p4.tag(phase,d),scan.inp.source(phase,d),p4.parent.tag(phase,d),s.b.p5.tag(phase,d))]


def source():
    meta=load(BASE/'design.json')
    ack=load(BASE/'accepted.json')
    require(digest(meta['plan'])==ack['stamp']==meta['stamp'] and
            ack['design']==hashfile(BASE/'design.json') and meta['plan']['code']==ev.source()
            and scan.check()==meta['plan']['scan'],'screen receipt')
    return ack


def piece(name,a,ref):
    path=BASE/name/f'{a:05d}'
    require(hashfile(path/'accepted.json')==ref['pieces'][name][str(a)],'result piece')
    return path,load(path/'accepted.json')


def collect(ref,signals=SIGNALS):
    for name in signals:
        for a,b in scan.chunks():
            root,rec=piece(name,a,ref)
            require(rec['stamp']==ref['stamp'] and rec['signal']==name and rec['first']==a
                    and rec['last']==b-1,'screen slice')
            if 'intervals' in rec['files']:
                file=root/'intervals.csv'
                require(hashfile(file)==rec['files']['intervals'],'interval table')
                yield from csv_rows(file)


def candidates():
    ref=source()
    rows=[]
    index={}
    events=[]
    axes={k:np.load(BASE/k/'right.npy',allow_pickle=False) for k in SIGNALS}
    require(all(hashfile(BASE/k/'right.npy')==ref['axes'][k] for k in SIGNALS),'common grid')
    def add(sig,arm,t):
        z=axes[sig]
        i=int(np.searchsorted(z,t))
        require(np.isfinite(t) and 0<=i<len(z),'witness')
        key=sig,arm,i
        if key not in index:
            ident=f'GW{len(rows)+1:05d}'
            r=g.PROBES[arm]
            rows.append(dict(code=ident,signal=sig,arm=arm,t=float(t),i=i,
                        low=r['low'],high=r['high'],family=r['group'],changes=r['changes']))
            index[key]=ident
        return index[key]
    for sig,k,t in QUICK:
        add(sig,k,t)
    intervals=[r for r in collect(ref) if r['panel']!='AP192']
    count=collections.Counter(r['panel'] for r in intervals)
    require(count=={'expanded':358,'previous':1725},'recheck universe changed')
    for j,r in enumerate(intervals):
        sig,k=r['signal'],r['arm']
        lo,hi=float(r['left']),float(r['right'])
        require(np.isfinite(lo+hi) and lo<hi,'no finite midpoint')
        mid=(hi+lo)/2.
        event=dict(row=j,**r,mid=add(sig,k,mid),at_two='',before='',inside_left='',inside_right='',after='')
        if r['panel']=='expanded':
            if lo<2<=hi:
                event['at_two']=add(sig,k,2.)
            for spot,t in zip(('before','inside_left','inside_right','after'),
                    (lo,np.nextafter(lo,np.inf),hi,np.nextafter(hi,np.inf)),strict=True):
                event[spot]=add(sig,k,t)
        events.append(event)
    return rows,events


def design(rows,events):
    own=('witness_run.py','rebuild.py','limit_screen.py','../route_statistics.py','../draw_run.py',
           '../../statistics6.py','../../stats_bootstrap6.py')
    return dict(screen=hashfile(BASE/'accepted.json'),authority=AUTH,
         parents={n:hashfile(run_dir(n)/'accepted.json') for d in DS for n in inputs(d)},
         sources={k:hashfile(DIR/k) for k in own},spec=digest(rows),visits=digest(events),
         baseline=list(BASELINE),seed=s.rs.SEED,reps=s.rs.REPS)


def lock(rows,events,seal=False):
    spec=design(rows,events)
    stamp=digest(spec)
    if seal:
        REPORT.mkdir(parents=True,exist_ok=True)
    a=checked_csv(REPORT/'candidates.csv',rows,not seal)
    b=checked_csv(REPORT/'states.csv',events,not seal)
    require(max(a['bytes'],b['bytes'])<5_000_000,'CSV size')
    s.rs.fixed(LOCK,dict(spec=spec,stamp=stamp,files=[a,b]),not seal)
    return stamp


def columns(rows):
    return BASELINE+tuple(v['code'] for v in rows)


def make(d,phase,rows):
    q,z,old=read(d,phase)
    where=scan.inp.source(phase,d)
    require(set(BASELINE)==set(old),'baseline membership')
    x=np.empty((len(q),len(rows)+len(BASELINE)),np.float64)
    for i,a in enumerate(BASELINE):
        x[:,i]=old[a]
    for i,r in enumerate(rows,len(BASELINE)):
        x[:,i]=np.where(z[r['signal']]>=r['t'],old[r['high']],old[r['low']])
    require(np.isfinite(x).all() and load(run_dir(where)/'accepted.json')['order']==keyset(q),'inputs')
    return q,x


def rebuild(d,rows,events,stamp,workers,verify):
    now=time.time()
    names=columns(rows)
    folder=run_dir(raw(d)) if verify else allocate(raw(d),[run_dir(k).name for k in inputs(d)],
        stamp=stamp,columns=digest(list(names)),dataset=d)
    q,a=make(d,'cal',rows)
    cuts=calibrate(d,q,a,arm_ids=names)
    grid=np.array([[cuts.cuts[k][n] for n in names] for k in sorted(cuts.cuts)])
    doc=dict(cats=sorted(cuts.cuts),digest=cuts.digest,sha=s.rs.stable_array(folder/'cuts.npy',grid,verify),
             ids=keyset(q),stamp=stamp,run=folder.name)
    s.rs.fixed(folder/'calibration.json',doc,verify)
    u,x=make(d,'test',rows)
    scores=dict(ids=keyset(u),stamp=stamp,run=folder.name,cuts=hashfile(folder/'calibration.json'),
        config=hashfile(folder/'config.json'),arms=digest(list(names)))
    s.rs.fixed(folder/'accepted.json',scores,verify)
    print('raw',d,a.shape,x.shape,time.time()-now,flush=True)
    registered(draw(d),d,names,(q,a),(u,x),cuts,stamp,[raw(d)],workers,verify)
    v,p,cats=s.rs.read_draws(draw(d),d,names,stamp,[raw(d)])
    require(cats==sorted(cuts.cuts),'product sequence')
    check_estimates(v,rows,d,stamp)
    print('full recheck',d,len(names),time.time()-now,flush=True)


def check_estimates(values,rows,d,stamp):
    # The points are produced by E006, the packed grid by the separate C++ scorer.
    labels=collections.defaultdict(list)
    for j,r in enumerate(rows,len(BASELINE)):
        pos=KEYS.index(r['arm'])
        labels[(r['signal'],pos//scan.CHUNK*scan.CHUNK)].append((j,pos,r['t']))
    summary=load(BASE/'design.json')['plan']['scan']
    info={k:ev.axis(k,summary) for k in SIGNALS}
    worst=0.
    for (name,a),pts in labels.items():
        folder,rec,nodes,_,_=info[name]
        ct,rv=ev.native(folder,rec,a,min(a+scan.CHUNK,len(KEYS)),d)
        for j,i,t in pts:
            loc=(i-a,np.searchsorted(nodes[d],t))
            q=np.array([values[k][0,j] for k in s.rs.METRICS])
            require(np.array_equal(ct[loc][:3],q[:3]),'witness alarm mismatch '+str((name,i,t)))
            worst=max(worst,float(np.max(np.abs(rv[loc]-q[3:]))))
    require(worst<1.e-12 and load(LOCK)['stamp']==stamp,'ranking or input drift')
    print('max drift',d,worst,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('seal','check',*DS))
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    install()
    rows,events=candidates()
    stamp=lock(rows,events,args.action=='seal')
    print(len(rows),len(events),stamp,flush=True)
    if args.action in DS:
        rebuild(args.action,rows,events,stamp,args.workers,args.verify)
