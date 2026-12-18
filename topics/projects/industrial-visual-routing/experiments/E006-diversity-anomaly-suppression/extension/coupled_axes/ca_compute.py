"""P24b registered crossed control grid and independent anchor-product re-evaluation."""
from argparse import ArgumentParser
import multiprocessing as mp
import time
import unittest
import numpy as np

import ca_grid as g
from ca_grid import (p,pr,se,s,w,DS,SIGNALS,REF,install,hashfile,load,run_dir,digest,
       require,csv_rows,checked_csv,V,M,K,ev,R,AUTH,allocate,TAG,OUT,HERE,LOCK,
       ENDPOINTS,N,INDEX,ALL,ORDINARY,ANCHORS)
import ca_anchors as am
from se_compute import TAG as SOURCE

SOURCES=('PLAN.md','ca_grid.py','ca_compute.py','ca_anchors.py','test_ca_anchors.py',
   '../switch_effects/se_cases.py','../switch_effects/se_compute.py','../switch_effects/se_read.py',
   '../switch_effects/se_metrics.py','../high_side/high_metrics.py','../gate_precision/precision_report.py',
   '../authority.py','../operations/control.py','../two_sides/ts_metrics.py')
CACHE=None


def parents():
    return [SOURCE]+[pr.pr.name(d)for d in SIGNALS]


def definition():
    return dict(authority=AUTH,precision=pr.pr.check(),effects=hashfile(se.LOCK),
           parents={k:hashfile(run_dir(k)/'accepted.json') for k in parents()},
           lines={d:hashfile(p.OUT/'lines'/(d+'.csv'))for d in SIGNALS},
           sources={k:hashfile(HERE/k)for k in SOURCES},control_order=list(REF),directions=list(g.index_rows()),
           anchors=[list(k)for k in ANCHORS],rectangles=g.rectangles(),signals=list(SIGNALS))


def check():
    v=load(LOCK)
    require(digest(definition())==v['stamp']==digest(v['spec']),'coupled sources')
    return v['stamp']


def tests():
    suite=unittest.defaultTestLoader.loadTestsFromName('test_ca_anchors')
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    require(result.wasSuccessful() and not result.skipped and result.testsRun>=6 and
       g.tests()==408 and tuple(r[1:]for r in am.ANCHORS)==ANCHORS,'controls or axes')


def axis(signal,parts,index,arrays):
    z,ix,q,spare=g.lines(parts)
    previous=csv_rows(p.OUT/'lines'/(signal+'.csv'))
    ids=np.array([se.KEYS.index(k) for k in ORDINARY])
    require(all(previous[i]['arm']==k for i,k in zip(ids,ORDINARY,strict=True)),'routing indices')
    loc=np.array(list(ORDINARY.values()))
    require(len(set(loc))==870,'directions')
    for j,panel in enumerate(p.PANEL):
        for method,mask in pr.COMBO.items():
            num=np.count_nonzero((q[:,:,j]&mask)==mask,axis=-1)
            old=[int(previous[i][panel+'_'+method])for i in ids]
            require(np.array_equal(num[loc],old),'P23b discrepancy')
    n=0
    for i,row in enumerate(index):
        if row['signal']!=signal:
            continue
        at=np.searchsorted(z,row['t'])
        for a,(low,high) in enumerate(((row['low'],row['high']),(row['high'],row['low']))):
            j=INDEX[low,high]
            for d,ds in enumerate(DS):
                x=arrays['pooled_observed'][d,i,a,:,am.W]
                f=ix[ds][at]
                rank=parts[ds+'_rank'][j,f]
                require(np.allclose(x[:,4 if ds==K else 3],rank,atol=ev.EPS,rtol=0),'anchor scores')
                if ds!=K:
                    ct=parts[ds+'_alarms'][j,f]
                    inclusive=arrays['inclusive'][arrays['product_dataset']==d,i,a].sum(0)
                    require(np.array_equal(x[:,:2].ravel(),ct[:4]) and
                            np.array_equal(inclusive[:2],ct[4:]),'anchor alarm')
            rules=arrays['readout_wins'][i,a,:,am.W]
            for k,mask in enumerate(ev.GROUPS.values()):
                val=(rules@ev.BITS)&mask
                require(int((val==mask)@p.BITS)==q[j,at,k],'rule masks')
            n+=1
    return dict(arms=N*N,states=len(z)*len(ALL),anchors=n,expanded=int((q[:,:,-1]&1).sum()),
         all12=int((q[:,:,-1]==p.ALL).sum()),spare=int(spare.sum()))


def piece(signal):
    root,stamp,version,index,arrays,verify=CACHE
    path=root/(signal+'.npz')
    ack=root/(signal+'.json')
    if ack.exists() and not verify:
        rec=load(ack)
        require(rec['signal']==signal and rec['stamp']==stamp and hashfile(path)==rec['sha256'],
                'incomplete partial receipt')
    else:
        t=time.process_time()
        start=time.time()
        inputs=g.pull(signal,version)
        info=axis(signal,inputs,index,arrays)
        sig=p.compress(path,inputs,verify)
        timing=load(ack)['clock'] if ack.exists()else dict(start=start,stop=time.time(),cpu=time.process_time()-t)
        rec=s.rs.fixed(ack,dict(signal=signal,stamp=stamp,info=info,sha256=sig,clock=timing),verify)
    print(signal,rec['info'],rec['clock'],verify,flush=True)
    return hashfile(ack),rec['info']


def main(action,workers,verify):
    global CACHE
    install()
    tests()
    if action=='test':
        return
    if action=='seal':
        require(not LOCK.exists() and not (R/'control'/(TAG+'-id')).exists(),'prior registration')
        spec=definition()
        require(definition()==spec,'graph changed')
        s.rs.fixed(LOCK,dict(stamp=digest(spec),spec=spec),False)
        print('sealed',check())
        return
    stamp=check()
    if action=='check':
        print(stamp)
        return
    _,_,rows,links=am.sr.signed_input()
    start=time.time()
    t=time.process_time()
    arrays,index=am.measure(ENDPOINTS,rows)
    require(len(index)==90 and arrays['ks_stage'].shape==(90,2,3),'anchor order')
    print('measured',len(index),len(rows),flush=True)
    if action=='smoke':
        version=pr.pr.check()
        for sig in ('MS0165','mean4'):
            print(sig,axis(sig,g.pull(sig,version),index,arrays),flush=True)
        return
    args=dict(controls=len(REF),stamp=stamp,arms=N*N,pairs=len(g.rectangles()),anchors=len(index))
    root=run_dir(TAG) if verify else allocate(TAG,[run_dir(k).name for k in parents()],**args)
    require(load(root/'config.json')['scope']==args,'registration')
    header=root/'anchors.json'
    h=p.compress(root/'anchors.npz',arrays,verify)
    timing=load(header)['clock'] if header.exists()else dict(start=start,stop=time.time(),cpu=time.process_time()-t)
    s.rs.fixed(header,dict(**args,sha256=h,clock=timing,index=index),verify)
    tables={n:checked_csv(OUT/(n+'.csv'),items,verify)for n,items in (('directions',list(g.index_rows())),
                  ('rectangles',g.rectangles()),('anchors',index))}
    CACHE=root,stamp,pr.pr.check(),index,arrays,verify
    with mp.get_context('fork').Pool(workers)as pool:
        measures=list(pool.imap(piece,SIGNALS,chunksize=1))
    total={k:sum(u[k]for _,u in measures)for k in measures[0][1]}
    require(total['anchors']==180 and total['states']==73_800_000 and check()==stamp,'grid size')
    s.rs.fixed(root/'accepted.json',dict(**args,tables=tables,run=root.name,
      config=hashfile(root/'config.json'),header=hashfile(header),
      signals=dict(zip(SIGNALS,[h for h,_ in measures],strict=True)),counts=total),verify)
    print('verified',root.name,total,verify,flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('action',choices=('test','smoke','seal','check','run'))
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    main(args.action,args.workers,args.verify)
