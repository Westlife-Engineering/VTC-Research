"""P9 bootstrap, paired readout contrasts and matched transfers on the same images."""
import argparse
import time
import numpy as np

from common6 import DS, hashfile, load, require, run_dir
from statistics6 import read_calibration
from verification.archived import install
import measure as study
from measure import m
from draw_run import registered
import route_statistics as rs

NAME='shape-assess-'
EXPERT='AnomalyDINO672'


def families():
    pairs={'expert':[(a,EXPERT) for a in m.PATHS],
           'prior':[(a,m.PREV) for a in m.PATHS if a!=m.PREV],
           'focus':[(a,EXPERT) for a in m.FOCUS],
           'development':[(m.INDEX['window','late',2,g],EXPERT) for g in (.5,1.)]}
    for key,a in m.INDEX.items():
        kind,x,k,g,*tau=key
        if kind=='tail' and g:
            pairs.setdefault('background',[]).append((a,m.INDEX['tail',x,k,0]))
        if kind=='shape' and k:
            pairs.setdefault('structure',[]).append((a,m.INDEX['tail',x,k,0]))
        if kind=='window':
            pairs.setdefault('window',[]).append((a,m.INDEX['tail',x,k*k,g]))
        if kind=='gate' and tau[0]!='fixed':
            pairs.setdefault('disagreement',[]).append((a,m.INDEX['gate',x,k,g,'fixed']))
        if kind=='adaptive':
            pairs.setdefault('adaptive',[]).append((a,m.INDEX['tail',x,3,g]))
        if kind=='cluster' and k=='all' and g!='all':
            pairs.setdefault('cluster',[]).append((a,m.INDEX['cluster',x,3,g]))
    return pairs


def changes(ds,q,x,cal,quality):
    flags=rs.alarms(q,x,m.ARMS,cal.cuts)
    micro=np.asarray([bool(t.get('micro')) for t in q])
    pos=np.asarray([bool(t['gold']) for t in q])
    cats=np.asarray([t['category'] for t in q])
    lookup={r['arm']:r for r in quality}
    for ref in (EXPERT,m.PREV,m.BASE):
        for cat in ('ALL',*sorted(set(cats))):
            group=np.ones(len(q),bool) if cat=='ALL' else cats==cat
            out={}
            for key,mask in (('micro_tp',micro),('tp',pos),('fp',~pos)):
                c=flags[mask&group]
                prev=c[:,[m.ARMS.index(ref)]]
                out[key+'_plus']=(c&~prev).sum(0)
                out[key+'_minus']=(~c&prev).sum(0)
                if cat=='ALL':
                    check=[lookup[a][key]-lookup[ref][key] for a in m.ARMS]
                    require(np.array_equal(out[key+'_plus']-out[key+'_minus'],check),'transition counts')
            for j,a in enumerate(m.ARMS):
                yield dict(dataset=ds,category=cat,arm=a,reference=ref,**{k:v[j] for k,v in out.items()})


def run(ds,mode,workers,verify):
    start,cpu=time.time(),time.process_time()
    install()
    stamp=study.check()
    name=NAME+ds
    parents=study.tag('cal',ds),study.tag('test',ds)
    cut=run_dir(parents[0])/'cuts.json'
    require(hashfile(cut)==load(run_dir(parents[1])/'accepted.json')['cuts'],'calibration mismatch')
    cal=read_calibration(cut)
    q,x=study.data('test',ds,stamp)
    if mode!='tables':
        cq,cx=study.data('cal',ds,stamp)
    if mode=='audit':
        from cross_audit import audit
        audit(ds,m.ARMS,cq,cx,q,x,lambda k:rs.read(name,k,stamp))
        return
    if mode=='run':
        registered(name,ds,m.ARMS,(cq,cx),(q,x),cal,stamp,parents,workers,verify)
    est,prod,cats=rs.read_draws(name,ds,m.ARMS,stamp,parents)
    tables=rs.tables(ds,m.ARMS,q,x,cal,est,prod,cats,(*rs.STANDARD,m.PREV,m.BASE))
    rs.parent_check(ds,tables['quality'])
    tables['intervals']=list(rs.comparisons(ds,m.ARMS,est,families()))
    tables['transfers']=list(changes(ds,q,x,cal,tables['quality']))
    require(study.check()==stamp,'changed design')
    rs.save(name,tables,stamp,verify)
    print('verified',ds,name,len(tables),'wall',time.time()-start,'cpu',time.process_time()-cpu,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=DS)
    p.add_argument('--mode',choices=('run','tables','audit'),default='run')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    run(args.dataset,args.mode,args.workers,args.verify)
