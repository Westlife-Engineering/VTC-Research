"""Keep complete compact comparisons and contrasts for two response-based selection studies."""
import argparse
from collections import defaultdict
import hashlib
import os
from pathlib import Path
import sys
import numpy as np

from analysis6 import checked_csv, keyed
from common6 import DS, ALL, csv_rows, hashfile, require, run_dir
from verification.archived import install
DIR=Path(__file__).resolve().parent


def setup(stage):
    if stage=='P6':
        sys.path.insert(0,str(DIR/'local_reference'))
        import replay_local as s
        import assess_local as m
        p=s.c
        return s,p,p.ARM_IDS,p.PROBES,m.NAME
    if stage=='P7':
        sys.path.insert(0,str(DIR/'response_model'))
        import replay_model as s
        import assess_model as m
        p=s.design
        return s,p,p.ARMS,p.DESIGN,m.NAME
    raise ValueError(stage)


def columns(x,dtype):
    return [hashlib.sha256(v).digest() for v in np.ascontiguousarray(x.T,dtype=dtype)]


def assignments(stage,study,p,stamp):
    from policy_run import SPLITS
    old=csv_rows(DIR/'results/equivalence.csv')
    seen={r['signature']:(r['first_stage'],r['first_arm'])
          for r in old if r['scope']=='all' and r['kind']=='selector'}
    require(len(seen)==1707,'historical selector count')
    if stage=='P7':
        for r in csv_rows(DIR/'local_reference/results/assignments.csv'):
            seen.setdefault(r['signature'],('P6',r['arm']))
    signatures=[]
    scores=[]
    for phase,ds in SPLITS:
        q,x,aux=study.data(phase,ds,stamp)
        y=x[:,len(ALL):len(ALL)+len(p.PATHS)]
        require(np.array_equal(np.take_along_axis(x[:,:len(ALL)],aux['choices'],axis=1),y),
                'physical arm mismatch')
        signatures.append(columns(aux['choices'],'<i2'))
        scores.append(columns(y,'<f8'))
    result=[]
    local={}
    for a,sel,val in zip(p.PATHS,zip(*signatures),zip(*scores),strict=True):
        h,s=[hashlib.sha256(b''.join(parts)).hexdigest() for parts in (sel,val)]
        first,orig=seen.setdefault(h,(stage,a))
        require(local.setdefault(h,s)==s,'identical decisions have different scores')
        result.append(dict(stage=stage,arm=a,first_stage=first,first_arm=orig,
                    new=int((stage,a)==(first,orig)),signature=h,scores=s))
    print(stage,'distinct',len(local),'additional',sum(r['new'] for r in result),'total',len(seen))
    return result


def shortlist(ds,q,p,notes):
    def best(key,arms):
        return max(arms,key=lambda a:float(q[a][key]))
    strict=[a for a in p.PATHS if int(q[a]['AP192_strict'])]
    items=[]
    for name,key,group in [('peak_micro','micro_tp',p.PATHS),('peak_auroc','auroc',p.PATHS),
                           ('peak_ap','ap',p.PATHS),('strict_micro','micro_tp',strict),
                           ('strict_auroc','auroc',strict),('strict_ap','ap',strict)]:
        if group:
            arm=best(key,group)
            notes.append(dict(dataset=ds,selection=name,arm=arm,scope=len(group),source='post-hoc'))
            items.append(arm)
    return items


def summary(ds,q,p,config,decisions):
    groups=defaultdict(list)
    for a,r in config.items():
        groups['all'].append(a)
        groups['group/'+r['group']].append(a)
        if r['group']=='core':
            groups['core/'+r['mode']].append(a)
        if r['menu']!='all':
            groups['menu/'+r['menu']].append(a)
    for key,arms in groups.items():
        def array(field):
            return np.asarray([float(q[a][field]) for a in arms])
        def count(field):
            return int(array(field).sum())
        row=dict(dataset=ds,group=key,n=len(arms),new=sum(decisions[a]['new'] for a in arms),
                 unique=len({decisions[a]['signature'] for a in arms}),
                 strict=count('AP192_strict'),passes=count('AP192_passes'),
                 previous=count(p.P3+'_strict'),expert=count('AnomalyDINO672_strict'),
                 same_perturb=int((array('same_epsilon')==3).sum()),
                 independent_perturb=int((array('cross_epsilon')==9).sum()),
                 leave_products=int((array('omitted_strict')==({'VisA':12,'MVTec':15}[ds])).sum())
                     if ds!='KSDD2' else '',
                 higher_interpolated=int((array('micro_at_05')>float(q['AP192']['micro_at_05'])).sum()),
                 passing_only=sum(int(q[a]['AP192_strict'])*int(q['ONLY_'+a]['AP192_strict']) for a in arms),
                 passing_removed=sum(int(q[a]['AP192_strict'])*int(q['REM_'+a]['AP192_strict']) for a in arms),
                 higher_micro_fp_expert=int(((array('micro_tp')>float(q['AnomalyDINO672']['micro_tp']))&
                      (array('fp')<=float(q['AnomalyDINO672']['fp']))).sum()))
        for k in ('micro_tp','fp','tp','auroc','ap','micro_at_05'):
            v=array(k)
            row.update({k+'_min':v.min(),k+'_max':v.max(),k+'_median':np.median(v)})
        yield row


def publish(stage,verify):
    require(os.environ['CUDA_VISIBLE_DEVICES']=='','CPU only')
    install()
    s,p,arms,config,name=setup(stage)
    import route_statistics as rs
    stamp=s.check()
    out=defaultdict(list)
    out['assignments']=assignments(stage,s,p,stamp)
    decisions=keyed(out['assignments'],'arm')
    chosen=set([p.P3,*p.PRIMARY])
    for ds in DS:
        q=keyed(rs.read(name+ds,'quality',stamp),'arm')
        require(tuple(q)==arms,'quality order')
        chosen.update(shortlist(ds,q,p,out['selection']))
    if stage=='P7':
        chosen.update(('RM0034','RM0031','RM0859','RM0856'))
    matched=p.local_baseline if stage=='P6' else p.matched
    chosen.update([matched(a) for a in chosen])
    details=set(rs.STANDARD).union({prefix+a for a in chosen for prefix in ('','ONLY_','REM_')})
    for ds in DS:
        def read(k):
            return rs.read(name+ds,k,stamp)
        q=keyed(read('quality'),'arm')
        out['receipt'].append(dict(dataset=ds,run=run_dir(name+ds).name,protocol=stamp,
               report_sha256=hashfile(run_dir(name+ds)/'report'/'accepted.json'),
               base_sha256=hashfile(run_dir(name+ds)/'accepted.json')))
        out['families'].extend(summary(ds,q,p,config,decisions))
        for k in ('diagnostics','interactions','average','partition','coverage'):
            out[k].extend(read(k))
        for k in ('thresholds','by_product','intervals'):
            out[k].extend(r for r in read(k) if r['arm'] in details)
        for a,r in q.items():
            kind='archive' if a in ALL else ('offset' if a.startswith('ONLY_') else
                  ('removed' if a.startswith('REM_') else 'route'))
            fields={k.replace(p.P3+'_','P3_'):v for k,v in r.items()}
            fields.setdefault('omitted_strict','')
            out['comparison'].append(dict(role=kind,**fields))
        info={}
        for r in read('intervals'):
            key=r['group'],r['metric']
            entry={k:r[k] for k in ('dataset','group','metric','radius','family','joint_valid')}
            require(info.setdefault(key,entry)==entry,'family radius mismatch')
        out['radii'].extend(info.values())
        query,x,aux=s.data('test',ds,stamp)
        micro=np.array([bool(v.get('micro')) for v in query])
        normal=np.array([not v['gold'] for v in query])
        cat=np.array([v['category'] for v in query])
        for a in sorted(chosen):
            use=aux['choices'][:,p.PATHS.index(a)]
            for k in sorted(set(cat)):
                for i in np.unique(use[cat==k]):
                    on=(use==i)&(cat==k)
                    out['choices'].append(dict(dataset=ds,category=k,arm=a,chosen=ALL[i],
                          test=int(on.sum()),normal=int((normal&on).sum()),micro=int((micro&on).sum())))
        print('assembled',ds,len(q),len(chosen),flush=True)
    require(stamp==s.check(),'receipt changed')
    for k,rows in out.items():
        print(k,checked_csv(s.OUT/(k+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('stage',choices=('P6','P7'))
    arg.add_argument('--verify',action='store_true')
    args=arg.parse_args()
    publish(args.stage,args.verify)
