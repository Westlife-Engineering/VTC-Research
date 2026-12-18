"""Compact reports for P11. The unit of comparison stays the image, including across seeds."""
from collections import defaultdict
import argparse
import hashlib
import numpy as np

from analysis6 import checked_csv, keyed
from common6 import ALL, DS, csv_rows, hashfile, require, run_dir
from verification.archived import install
from assess_matched import p, study, NAME, parent, flip, contrasts, families
from decision_tables import columns, shortlist
from policy_run import SPLITS
import route_statistics as rs

OUT=study.OUT
HOME=study.DIR.parent
EXAMPLES=('MT0322','MT0325','MT0328','MT1120','MT1564','MT1570','MT1579','MT1384',
          'MT0568','MT1450','MT1459','MT1465','MT1522','MT1840','MT1924','MT0713')


def assignments(stamp):
    seen={r['signature']:(r['first_stage'],r['first_arm']) for r in csv_rows(HOME/'results/equivalence.csv')
          if r['scope']=='all' and r['kind']=='selector'}
    known={}
    for folder in ('local_reference','response_model','elastic'):
        for r in csv_rows(HOME/folder/'results/assignments.csv'):
            prior=seen.setdefault(r['signature'],(r['first_stage'],r['first_arm']))
            require(prior==(r['first_stage'],r['first_arm']) and
                    known.setdefault(r['signature'],r['scores'])==r['scores'],'previous identity drift')
    require(len(seen)==8268,'historical assignment count')
    codes,values=[],[]
    for phase,ds in SPLITS:
        q,x,meta=study.data(phase,ds,stamp)
        choices=meta['choices']
        answers=x[:,len(ALL):len(ALL)+len(p.PATHS)]
        require(np.array_equal(answers,np.take_along_axis(x[:,:len(ALL)],choices,axis=1)),'readout mismatch')
        codes.append(columns(choices,'<i2'))
        values.append(columns(answers,'<f8'))
    result=[]
    for a,c,y in zip(p.PATHS,zip(*codes),zip(*values),strict=True):
        key,val=[hashlib.sha256(b''.join(blob)).hexdigest() for blob in (c,y)]
        tag,orig=seen.setdefault(key,('P11',a))
        require(known.setdefault(key,val)==val,'inconsistent same-path score')
        result.append(dict(stage='P11',arm=a,first_stage=tag,first_arm=orig,new=int(orig==a and tag=='P11'),
                           signature=key,scores=val))
    print('distinct',len({r['signature'] for r in result}),'additional',len(seen)-8268,'total',len(seen))
    return result


def delta(m,a,k):
    return float(m[a][k])-float(m[parent(a)][k])


def passed(m,a):
    return int(delta(m,a,'micro_tp')>0 and delta(m,a,'fp')<=0 and delta(m,a,'auroc')>=-4*np.finfo(float).eps)


def groups(ds,m,ids):
    subset=defaultdict(list)
    for a,r in p.DESIGN.items():
        subset['all'].append(a)
        subset['group/'+r['group']].append(a)
        if a in p.BALANCED:
            subset['balanced'].append(a)
            for k in ('base','direction','cap','seed','utility'):
                subset[k+'/'+str(r[k])].append(a)
    for group,arms in subset.items():
        def v(k):
            return np.array([float(m[a][k]) for a in arms])
        passing=[a for a in arms if int(m[a]['AP192_strict'])]
        out=dict(dataset=ds,group=group,total=len(arms),distinct=len({ids[a]['signature'] for a in arms}),
            new=sum(ids[a]['new'] for a in arms),strict=len(passing),own=sum(passed(m,a) for a in arms),
            previous=int(v(p.P3+'_strict').sum()),expert=int(v('AnomalyDINO672_strict').sum()),
            extra_micro_expert=int(((v('micro_tp')>float(m['AnomalyDINO672']['micro_tp']))&
                   (v('fp')<=float(m['AnomalyDINO672']['fp']))).sum()),
            passing_only=sum(int(m['ONLY_'+a]['AP192_strict']) for a in passing),
            passing_removed=sum(int(m['REM_'+a]['AP192_strict']) for a in passing),
            same=int((v('same_epsilon')==3).sum()),independent=int((v('cross_epsilon')==9).sum()),
            omit=int((v('omitted_strict')=={'VisA':12,'MVTec':15}[ds]).sum()) if ds!='KSDD2' else '',
            higher05=int((v('micro_at_05')>float(m['AP192']['micro_at_05'])).sum()))
        for k in ('micro_tp','fp','tp','auroc','ap','micro_at_05'):
            x=v(k)
            out.update({k+'_min':x.min(),k+'_median':np.median(x),k+'_max':x.max()})
        yield out


def seed_summary(ds,m):
    for a in p.BALANCED:
        v=p.DESIGN[a]
        if v['seed']!=p.SEEDS[0]:
            continue
        b=parent(a)
        seq=[p.changed(a,seed=k) for k in p.SEEDS]
        x=dict(dataset=ds,anchor=a,reference=b,group=v['group'],base=v['base'],utility=v['utility'],
              direction=v['direction'],cap=v['cap'],against_AP192=sum(int(m[s]['AP192_strict']) for s in seq),
              against_P3=sum(int(m[s][p.P3+'_strict']) for s in seq),against_own=sum(passed(m,s) for s in seq),
              cross9=sum(int(m[s]['cross_epsilon'])==9 for s in seq))
        for k in ('micro_tp','fp','tp','auroc','ap','micro_at_05'):
            obs=np.asarray([float(m[s][k]) for s in seq])
            x.update({k+'_min':obs.min(),k+'_mean':obs.mean(),k+'_max':obs.max(),
                      k+'_delta':obs.mean()-float(m[b][k])})
        x['mean_pass']=int(x['micro_tp_delta']>0 and x['fp_delta']<=0 and x['auroc_delta']>=-1.e-12)
        yield x


def publish(verify):
    install()
    stamp=study.check()
    tabs=defaultdict(list)
    tabs['assignments']=assignments(stamp)
    ids=keyed(tabs['assignments'],'arm')
    selected=set([*p.PRIMARY,*p.ANCHORS.values(),'MT2100','MT2101','MT1828','MT1829','MT1830'])
    selected.remove('AP192')
    for a in EXAMPLES:
        selected.update(p.changed(a,seed=i) for i in p.SEEDS)
    cache={}
    for ds in DS:
        q=keyed(rs.read(NAME+ds,'quality',stamp),'arm')
        require(tuple(q)==p.ARMS,'quality order')
        cache[ds]=q
        selected.update(shortlist(ds,q,p,tabs['selection']))
        tabs['families'].extend(groups(ds,q,ids))
        tabs['seeds'].extend(seed_summary(ds,q))
    for a in p.PATHS:
        rows=[cache[d][a] for d in DS]
        tabs['cross'].append(dict(arm=a,new=ids[a]['new'],
                **{d:int(r['AP192_strict']) for d,r in zip(DS,rows)},
                all_strict=int(all(int(r['AP192_strict']) for r in rows)),
                both=int(all(int(r['AP192_strict']) for r in rows[:2])),
                both_independent=int(all(int(r['cross_epsilon'])==9 for r in rows[:2])),
                both_ks_ap_fp=int(all(int(r['AP192_strict']) for r in rows[:2])
                    and float(rows[2]['ap'])>float(cache[DS[2]]['AP192']['ap'])
                    and float(rows[2]['fp'])<=float(cache[DS[2]]['AP192']['fp']))))
    use=set(rs.STANDARD)|{pr+a for a in selected for pr in ('','ONLY_','REM_')}
    for ds in DS:
        name=NAME+ds
        def read(k):
            return rs.read(name,k,stamp)
        folder=run_dir(name)
        tabs['receipt'].append(dict(dataset=ds,protocol=stamp,run=folder.name,
              tables=hashfile(folder/'report/accepted.json'),estimates=hashfile(folder/'accepted.json')))
        for a,r in cache[ds].items():
            if a in p.DESIGN or a in ALL:
                tabs['comparison'].append(dict(role='route' if a in p.DESIGN else 'archive',
                     own=passed(cache[ds],a) if a in p.DESIGN else '',
                     **{k.replace(p.P3+'_','P3_'):v for k,v in r.items()}))
            else:
                tabs['offsets'].append({k:r[k] for k in ('dataset','arm','micro_tp','fp','tp','auroc','ap',
                       'micro_at_05','AP192_strict','same_epsilon','cross_epsilon')})
        for k in ('by_product','thresholds'):
            tabs[k].extend(r for r in read(k) if r['arm'] in use)
        for k in ('balance','partition','coverage'):
            tabs[k].extend(read(k))
        summary=defaultdict(list)
        declared={**families(),**contrasts()}
        for k in ('intervals',*contrasts()):
            for r in read(k):
                if k!='intervals' or r['arm'] in use:
                    tabs[k].append(r)
                summary[r['group'],r['metric']].append(r)
        require(set(summary)=={(a,b) for a in declared for b in rs.METRICS},'interval coverage')
        for (label,metric),vals in summary.items():
            require(len(vals)==int(vals[0]['family'])==len(declared[label])
               and len({r['radius'] for r in vals})==1,'wrong family size')
            tabs['radii'].append(dict(dataset=ds,group=label,metric=metric,n=len(vals),radius=vals[0]['radius'],
                valid=vals[0].get('joint_valid',min(int(v['valid']) for v in vals)),
                positive=sum(float(r['joint_low'])>1.e-12 for r in vals),
                negative=sum(float(r['joint_high'])< -1.e-12 for r in vals)))
        print('read',ds,len(cache[ds]),len(selected),flush=True)
    seeds=keyed(tabs['seeds'],'dataset','anchor')
    for row in tabs['mean_parent']:
        v=seeds[row['dataset'],row['contrast']][row['metric']+'_delta']
        require(abs(v-float(row['delta']))<1.e-10,'seed reconciliation')
    require(stamp==study.check(),'version drift')
    for k,rows in tabs.items():
        print(k,checked_csv(OUT/(k+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    publish(arg.parse_args().verify)
