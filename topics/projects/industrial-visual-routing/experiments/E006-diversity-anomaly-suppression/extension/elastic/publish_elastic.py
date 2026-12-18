"""P9b source tables and full-decision equivalences through all seven partitions."""
from collections import defaultdict
import argparse
import hashlib
import numpy as np

from analysis6 import checked_csv, keyed
from common6 import ALL, DS, csv_rows, hashfile, require, run_dir
from verification.archived import install
import assess_elastic as module
from assess_elastic import p, study, NAME
from decision_tables import columns, shortlist
from policy_run import SPLITS
import route_statistics as rs

OUT=study.OUT
HOME=study.DIR.parent
EXAMPLES=('EL0580','EL2170','EL0965','EL2076','EL1266','EL0875','EL1257','EL1662',
          'EL1281','EL0558','EL3926','EL0175','EL0924','EL0969','EL1160','EL0279')


def assignments(stamp):
    past=csv_rows(HOME/'results/equivalence.csv')
    seen={r['signature']:(r['first_stage'],r['first_arm']) for r in past
         if r['scope']=='all' and r['kind']=='selector'}
    known={}
    for folder in ('local_reference','response_model'):
        for r in csv_rows(HOME/folder/'results/assignments.csv'):
            prior=seen.setdefault(r['signature'],(r['first_stage'],r['first_arm']))
            require(prior==(r['first_stage'],r['first_arm']) and
                    known.setdefault(r['signature'],r['scores'])==r['scores'],'old aliases')
    require(len(seen)==4213,'old inventory')
    codes,values=[],[]
    for phase,ds in SPLITS:
        q,x,meta=study.data(phase,ds,stamp)
        choices=meta['choices']
        answers=x[:,len(ALL):len(ALL)+len(p.PATHS)]
        require(np.array_equal(answers,np.take_along_axis(x[:,:len(ALL)],choices,axis=1)),'answer drift')
        codes.append(columns(choices,'<i2'))
        values.append(columns(answers,'<f8'))
    items=[]
    for a,c,y in zip(p.PATHS,zip(*codes),zip(*values),strict=True):
        key,val=[hashlib.sha256(b''.join(blobs)).hexdigest() for blobs in (c,y)]
        stage,first=seen.setdefault(key,('P9b',a))
        require(known.setdefault(key,val)==val,'inconsistent responses')
        items.append(dict(stage='P9b',arm=a,first_stage=stage,first_arm=first,new=int(first==a and stage=='P9b'),
                          signature=key,scores=val))
    print('distinct',len({r['signature'] for r in items}),'additional',len(seen)-4213,'total',len(seen))
    return items


def families(ds,m,ids):
    members=defaultdict(list)
    for a,r in p.DESIGN.items():
        members['all'].append(a)
        members['group/'+r['group']].append(a)
        if r['group']=='field':
            members['field/'+r['family']].append(a)
        if r['signal'] in p.REF:
            members['signal/'+r['signal']].append(a)
    for group,arms in members.items():
        def v(k):
            return np.array([float(m[a][k]) for a in arms])
        passing=[a for a in arms if int(m[a]['AP192_strict'])]
        out=dict(dataset=ds,group=group,total=len(arms),distinct=len({ids[a]['signature'] for a in arms}),
               new=sum(ids[a]['new'] for a in arms),strict=len(passing),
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


def cross(cache,signature):
    for a in p.PATHS:
        q=[cache[d][a] for d in DS]
        v,m,k=q
        passing=[int(x['AP192_strict']) for x in q]
        ks=cache['KSDD2']['AP192']
        yield dict(arm=a,new=signature[a]['new'],visa=passing[0],mvtec=passing[1],ksdd=passing[2],
           all_strict=int(all(passing)),both=int(all(passing[:2])),
           both_independent=int(all(int(r['cross_epsilon'])==9 for r in q[:2])),
           both_ks_ap_fp=int(all(passing[:2]) and float(k['ap'])>float(ks['ap'])
                            and float(k['fp'])<=float(ks['fp'])))


def near_sets(ds,q):
    for sign,axis,u,v,names in module.axis_sets():
        for metric in ('auroc','ap'):
            peak=max(float(q[a][metric]) for a in names)
            for loss in (.005,.01,.02):
                subset=[a for a in names if float(q[a][metric])>=peak-loss-1.e-12]
                params=[p.DESIGN[a] for a in subset]
                key=('threshold','width') if axis=='threshold_width' else ('c',)
                record=dict(dataset=ds,signal=sign,axis=axis,context=u,other=v,metric=metric,peak=peak,
                            loss=loss,total=len(names),near=len(subset))
                for k in key:
                    all_vals=sorted({p.DESIGN[a][k] for a in names})
                    values=sorted({r[k] for r in params})
                    record[k+'_levels']=' '.join(f'{x:g}' for x in values)
                    record[k+'_low']=int(all_vals[0] in values)
                    record[k+'_high']=int(all_vals[-1] in values)
                yield record


def publish(verify):
    install()
    stamp=study.check()
    tables=defaultdict(list)
    tables['assignments']=assignments(stamp)
    ids=keyed(tables['assignments'],'arm')
    selected=set([p.P3,*p.PRIMARY,*EXAMPLES])
    cache={}
    for ds in DS:
        q=keyed(rs.read(NAME+ds,'quality',stamp),'arm')
        require(tuple(q)==p.ARMS,'quality order')
        cache[ds]=q
        selected.update(shortlist(ds,q,p,tables['selection']))
        tables['families'].extend(families(ds,q,ids))
        tables['near'].extend(near_sets(ds,q))
    tables['cross']=list(cross(cache,ids))
    use=set(rs.STANDARD)|{pr+a for a in selected for pr in ('','ONLY_','REM_')}
    for ds in DS:
        name=NAME+ds
        def read(k):
            return rs.read(name,k,stamp)
        folder=run_dir(name)
        tables['receipt'].append(dict(dataset=ds,protocol=stamp,run=folder.name,
              tables=hashfile(folder/'report/accepted.json'),estimates=hashfile(folder/'accepted.json')))
        for a,r in cache[ds].items():
            if a in p.DESIGN or a in ALL:
                tables['comparison'].append(dict(role='route' if a in p.DESIGN else 'archive',
                                       **{k.replace(p.P3+'_','P3_'):v for k,v in r.items()}))
            else:
                tables['offsets'].append({k:r[k] for k in ('dataset','arm','micro_tp','fp','tp','auroc','ap',
                       'micro_at_05','AP192_strict','same_epsilon','cross_epsilon')})
        for k in ('by_product','thresholds'):
            tables[k].extend(r for r in read(k) if r['arm'] in use)
        for k in ('average','interactions','diagnostics','partition','surfaces','coverage'):
            tables[k].extend(read(k))
        summary=defaultdict(list)
        for r in read('intervals'):
            if r['arm'] in use:
                tables['intervals'].append(r)
            summary[r['group'],r['metric']].append(r)
        for (label,metric),vals in summary.items():
            require(len(vals)==int(vals[0]['family']) and len({r['radius'] for r in vals})==1,'wrong bands')
            tables['radii'].append(dict(dataset=ds,group=label,metric=metric,n=len(vals),radius=vals[0]['radius'],
                valid=vals[0]['joint_valid'],positive=sum(float(r['joint_low'])>1.e-12 for r in vals),
                negative=sum(float(r['joint_high'])< -1.e-12 for r in vals)))
        q,x,meta=study.data('test',ds,stamp)
        normal=np.asarray([not s['gold'] for s in q])
        micro=np.asarray([bool(s.get('micro')) for s in q])
        for a in sorted(selected):
            select=meta['choices'][:,p.PATHS.index(a)]
            for j in np.unique(select):
                ind=select==j
                tables['routes'].append(dict(dataset=ds,arm=a,endpoint=ALL[j],images=int(ind.sum()),
                    normal=int(normal[ind].sum()),positive=int((~normal[ind]).sum()),micro=int(micro[ind].sum())))
        print('assembled',ds,len(cache[ds]),len(selected),flush=True)
    require(stamp==study.check(),'changed configuration')
    for k,rows in tables.items():
        print(k,checked_csv(OUT/(k+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    publish(arg.parse_args().verify)
