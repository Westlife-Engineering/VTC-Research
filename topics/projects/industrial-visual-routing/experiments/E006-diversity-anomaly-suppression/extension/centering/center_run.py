"""P21. Bind P16, P4/P8 and P5 receipts, then independently refit the calibration."""
import argparse
from collections import defaultdict
import time
import unittest
import numpy as np
import center as s
from center import DS,LOCK,OUT,HERE,R,run_dir,install,checked_csv,load,require,keyset,hashfile,digest,rs
from authority import AUTH,allocate
from draw_run import registered
from statistics6 import calibrate
from development import collection

FILES=('PLAN.md','center.py','center_run.py','test_center.py','../control_bands.py','../draw_run.py',
       '../route_statistics.py','../conditional/prepare.py','../conditional/resample.py',
       '../scales/scale_run.py','../expanded_normal/en_audit.py','../authority.py',
       '../../statistics6.py','../../stats_bootstrap6.py')
SPLITS=(('dev','KSDD2'),*((p,d) for p in ('cal','test') for d in DS))


def prior():
    return dict(P4=s.p4.check(),P8=s.p8.check(),P5=s.b.p5.check(),P16=s.b.check())


def preflight():
    prev=prior()
    for p,d in SPLITS:
        q,z,r,flags,aliases=s.hosts(p,d,prev)
        require(len(z)==len(q) and np.isin(flags,[0,1]).all(),'bad parent')
        cats=defaultdict(set)
        for x,a in zip(q,aliases,strict=True):
            cats[x['category']].add(tuple(a))
        require(all(len(v)==1 for v in cats.values()),'changing normal definition')
        print('parents',p,d,z.shape,r.shape,flags.sum(0),flush=True)


def design():
    parents={name:hashfile(run_dir(name)/'accepted.json') for name in
          (s.NORMAL,*(n for p,d in SPLITS for n in s.parents(p,d)))}
    return dict(parents=parents,prior=prior(),authorization=AUTH,seed=rs.SEED,reps=rs.REPS,
          columns={d:digest(list(s.columns(d))) for d in DS},absent=list(s.ABSENT),
          sources={f:hashfile(HERE/f) for f in FILES})


def check():
    rec=load(LOCK)
    require(digest(rec['design'])==rec['stamp']==digest(design()),'centering source drift')
    return rec['stamp']


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('test_center')
    t=unittest.TextTestRunner(verbosity=2).run(suite)
    require(t.testsRun==6 and t.wasSuccessful() and not t.skipped,'P21 tests')


def seal():
    src=design()
    tests()
    require(not LOCK.exists() and not any((R/'control'/('centering-grid-'+d+'-id')).exists() for d in DS)
          and src==design(),'registration conflict')
    rs.fixed(LOCK,dict(design=src,stamp=digest(src)),False)
    print('sealed',check(),flush=True)


def preview(verify):
    stamp=check()
    bank=s.library()
    table=checked_csv(OUT/'normal.csv',list(s.stats(bank)),verify)
    rows=[]
    for a,r in s.POLICY.items():
        rows.append(dict(**r,reverse=s.reverse(a),MVTec_available=int(a not in s.ABSENT)))
    print('inventory',checked_csv(OUT/'inventory.csv',rows,verify),table,flush=True)
    q,x=s.data('dev','KSDD2',load(LOCK)['design']['prior'],bank)
    vals=list(collection(q,x,s.columns('KSDD2')))
    files={}
    for k in range(0,len(vals),12000):
        name='development_'+str(k//12000)
        files[name]=checked_csv(OUT/(name+'.csv'),vals[k:k+12000],verify)
    rs.fixed(LOCK.parent/'preview.json',dict(stamp=stamp,files=files,normal=table),verify)
    print('preview',len(vals),flush=True)


def raw(d):
    return 'centering-grid-'+d


def draw(d):
    return 'centering-assess-'+d


def run(d,workers,verify):
    start=time.time()
    stamp=check()
    require(load(LOCK.parent/'preview.json')['stamp']==stamp,'development unsigned')
    prev=load(LOCK)['design']['prior']
    bank=s.library()
    keys=s.columns(d)
    names=[s.NORMAL,*(k for p in ('cal','test') for k in s.parents(p,d))]
    ids=[run_dir(n).name for n in names]
    opts=dict(stamp=stamp,columns=digest(list(keys)),dataset=d)
    folder=run_dir(raw(d)) if verify else allocate(raw(d),ids,**opts)
    cfg=load(folder/'config.json')
    require(cfg['scope']==opts and cfg['parents']==ids,'unbound sources')
    c,u=s.data('cal',d,prev,bank)
    cal=calibrate(d,c,u,arm_ids=keys)
    s.match(d,cal)
    cuts=np.asarray([[cal.cuts[name][a] for a in keys] for name in sorted(cal.cuts)])
    info=dict(keys=keyset(c),categories=sorted(cal.cuts),digest=cal.digest,stamp=stamp,
            sha=rs.stable_array(folder/'cuts.npy',cuts,verify))
    rs.fixed(folder/'calibration.json',info,verify)
    print('calibrated',d,u.shape,time.time()-start,flush=True)
    q,x=s.data('test',d,prev,bank)
    require(check()==stamp,'changed trial')
    rec=dict(order=keyset(q),config=hashfile(folder/'config.json'),stamp=stamp,arms=digest(list(keys)),
          calibration=hashfile(folder/'calibration.json'),run=folder.name)
    rs.fixed(folder/'accepted.json',rec,verify)
    print('scoring',d,x.shape,time.time()-start,flush=True)
    registered(draw(d),d,keys,(c,u),(q,x),cal,stamp,[raw(d)],workers,verify)
    print('complete',d,time.time()-start,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('mode',choices=('preflight','seal','check','preview',*DS))
    ap.add_argument('--workers',type=int,default=12)
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    install()
    if args.mode=='seal':
        seal()
    elif args.mode=='preflight':
        tests()
        preflight()
    elif args.mode=='preview':
        preview(args.verify)
    elif args.mode=='check':
        print(check())
    else:
        run(args.mode,args.workers,args.verify)
