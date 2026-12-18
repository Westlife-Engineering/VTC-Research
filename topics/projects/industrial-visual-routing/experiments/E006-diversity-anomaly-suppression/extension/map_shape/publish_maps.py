"""P9 source-driven comparison table. Summarize all families and retain detailed witnesses."""
import argparse
from collections import defaultdict
import hashlib
import numpy as np

from analysis6 import checked_csv, keyed
from common6 import ALL, DS, hashfile, require, run_dir
from verification.archived import install
import assess_map as study
from assess_map import m, rs, EXPERT
from policy_run import SPLITS

# Include endpoint, transfer and tolerance examples without dropping any aggregate score.
EXAMPLES=('MS0023','MS0034','MS0924','MS0296','MS1158','MS0163','MS0175','MS0050','MS1341')
METRICS=('micro_tp','fp','tp','auroc','ap','micro_at_05')


def exact_hashes(stamp):
    hashes={a:hashlib.sha256() for a in m.PATHS}
    for phase,ds in SPLITS:
        _,matrix=study.study.data(phase,ds,stamp)
        for a,x in zip(m.PATHS,matrix[:,len(ALL):].T,strict=True):
            hashes[a].update(np.ascontiguousarray(x,dtype='<f8'))
    first={}
    rows=[]
    for k,h in hashes.items():
        sha=h.hexdigest()
        rows.append(dict(arm=k,first=first.setdefault(sha,k),score_hash=sha,p3=m.WITNESS.get(k,'')))
    return rows


def plus(ds,quality,local):
    def strict(a,f):
        return (a['micro_tp']>f['micro_tp'] and a['fp']<=f['fp']
                and a['auroc']>=f['auroc']-4.*np.finfo(float).eps)
    products=sorted({k for k,_ in local})
    def without(r,key):
        prev=local[key,r['arm']]
        return dict(micro_tp=float(r['micro_tp'])-float(prev['micro_tp']),
                    fp=float(r['fp'])-float(prev['fp']),
                    auroc=(len(products)*float(r['auroc'])-float(prev['auroc']))/(len(products)-1))
    def margins(r):
        return [dict(micro_tp=float(r['micro_tp' if not s else 'micro_'+s]),fp=float(r['fp'+('_'+s if s else '')]),
                     auroc=float(r['auroc'])) for s in ('lower','','upper')]
    expert=quality[EXPERT]
    ref=margins(expert)
    for a,r in quality.items():
        t=margins(r)
        require(int(strict(t[1],ref[1]))==int(r[EXPERT+'_strict']),'wrong control')
        yield dict(role='archive' if a in ALL else 'visual',**r,
            expert_same=sum(strict(v,u) for v,u in zip(t,ref,strict=True)),
            expert_independent=sum(strict(v,u) for v in t for u in ref),
            expert_omitted=sum(strict(without(r,k),without(expert,k)) for k in products)
               if len(products)>1 else '')


def scope(ds,q,identities,sel):
    families={'all':list(m.PATHS)}
    for a,r in m.DESIGN.items():
        families.setdefault(r['family'],[]).append(a)
    for family,arms in families.items():
        def vec(k):
            return np.asarray([float(q[a][k]) for a in arms])
        good=[a for a in arms if int(q[a][EXPERT+'_strict'])]
        u=dict(dataset=ds,family=family,arms=len(arms),distinct=len({identities[a]['score_hash'] for a in arms}),
               expert=len(good),prior=sum(int(q[a][m.PREV+'_strict']) for a in arms),
               same=int((vec('expert_same')==3).sum()),independent=int((vec('expert_independent')==9).sum()),
               leave_out=int((vec('expert_omitted')==({'VisA':12,'MVTec':15}[ds])).sum()) if ds!='KSDD2' else '',
               equal_fpr=int((vec('micro_at_05')>float(q[EXPERT]['micro_at_05'])).sum()))
        for k in METRICS:
            x=vec(k)
            u.update({k+'_min':x.min(),k+'_median':np.median(x),k+'_max':x.max()})
            for label,group in (('all',arms),('strict',good)):
                if not group or k=='fp':
                    continue
                peak=max(float(q[a][k]) for a in group)
                top=[a for a in group if float(q[a][k])==peak]
                sel.append(dict(dataset=ds,family=family,scope=label,n=len(group),field=k,peak=peak,
                                ties=len(top),first=top[0]))
        yield u


def run(verify):
    install()
    stamp=study.study.check()
    tables=defaultdict(list)
    tables['identities']=exact_hashes(stamp)
    identities=keyed(tables['identities'],'arm')
    targets=set((*rs.STANDARD,*m.FOCUS,m.P3,m.PREV,m.BASE,*EXAMPLES,'MS0739','MS0740'))
    cache={}
    for ds in DS:
        name=study.NAME+ds
        read=lambda k:rs.read(name,k,stamp)
        q=keyed(read('quality'),'arm')
        local=keyed(read('by_product'),'category','arm')
        actual=keyed(list(plus(ds,q,local)),'arm')
        require(tuple(actual)==m.ARMS,'wrong order')
        tables['comparison'].extend(actual.values())
        tables['families'].extend(scope(ds,actual,identities,tables['selection']))
        cache[ds]=actual
        folder=run_dir(name)
        tables['receipt'].append(dict(dataset=ds,protocol=stamp,run=folder.name,
                  draws_sha256=hashfile(folder/'accepted.json'),tables_sha256=hashfile(folder/'report/accepted.json')))
    targets.update(r['first'] for r in tables['selection'])
    for ds in DS:
        name=study.NAME+ds
        read=lambda k:rs.read(name,k,stamp)
        for k in ('by_product','transfers','thresholds'):
            tables[k].extend(r for r in read(k) if r['arm'] in targets or (
                   k=='transfers' and r['category']=='ALL'))
        groups=defaultdict(list)
        for r in read('intervals'):
            groups[r['group'],r['metric']].append(r)
            if r['arm'] in targets:
                tables['intervals'].append(r)
        for (label,k),rows in groups.items():
            one=rows[0]
            require(len(rows)==int(one['family']) and len({v['radius'] for v in rows})==1,'family size')
            delta=np.asarray([float(r['delta']) for r in rows])
            for r in rows:
                q=cache[ds]
                val=float(q[r['arm']][k])-float(q[r['reference']][k])
                require(abs(float(r['delta'])-val)<1.e-12,'unmatched point contrast')
            tables['radii'].append(dict(dataset=ds,group=label,metric=k,n=len(rows),radius=one['radius'],
                valid=one['joint_valid'],higher=int((delta>1.e-12).sum()),lower=int((delta< -1.e-12).sum()),
                joint_positive=sum(float(r['joint_low'])>1.e-12 for r in rows),
                joint_negative=sum(float(r['joint_high'])< -1.e-12 for r in rows),
                minimum=delta.min(),median=np.median(delta),maximum=delta.max()))
    require(stamp==study.study.check(),'model source changed')
    for k,v in tables.items():
        print(k,checked_csv(m.OUT/(k+'.csv'),v,verify),flush=True)


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--verify',action='store_true')
    run(arg.parse_args().verify)
