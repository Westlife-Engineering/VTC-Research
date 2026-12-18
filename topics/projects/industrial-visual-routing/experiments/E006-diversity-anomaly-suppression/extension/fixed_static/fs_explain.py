"""Conditional failures and common support of candidate paths under the public static panel."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
import os
import numpy as np
from common6 import R,load,require,hashfile,digest
import fs_data as data
import fs_draw as draws
import fs_subsets as f
from fs_data import STATIC,DATASETS,HERE
sys.path.insert(0,str(HERE.parent/'operations'))
import paired_panels as pp

DEST=HERE/'results'
DIMS=('micro','fp','AUROC')
ROOT=R/'extension/fixed_static'


def joint_flags(v,target):
    if len(v)==1:
        return [v[0]>target[0]]
    return [v[0]>target[0],v[1]<=target[1],v[2]-target[2]>=-1e-14]


def pattern_count(v,base,panel,passed):
    """Partition the loss after adding requirements, including co-failures."""
    before=joint_flags(v,base)
    after=joint_flags(v,panel)
    active=np.logical_and.reduce(before)
    require(active[:,0].all(),'24 reference original')
    loss=np.zeros_like(active,dtype=np.uint8)
    for j,ok in enumerate(after):
        loss+=(~ok).astype('u1')<<j
    where=active[:,1:]
    require(np.array_equal(passed,np.packbits(where&(loss[:,1:]==0),axis=1)),'all draw event')
    return np.bincount(loss[:,1:][where],minlength=1<<len(after)).astype(np.int64)


def facets(study,d):
    data.stage('P43')  # also binds the legacy kernel helper for P35
    source=data.stage(study)
    positions=data.load_positions(study,('line',))[1]
    basis=data.load_bootstrap(source,d,positions)
    donor=None
    if study=='P35':
        other=data.stage('P43')
        donor=data.load_bootstrap(other,d,data.load_positions('P43',('line',))[1])
    statics=data.panel(basis,donor)
    all24=source.draw.extrema(basis.controls,np.arange(24))
    raw=tuple(np.vstack([statics[k][0][i]for k in STATIC])for i in range(len(all24)))
    require(raw[0].shape==(6,2001),'static pool size')
    targets={'six':source.draw.extrema(raw,np.arange(6)),STATIC[0]:statics[STATIC[0]][0]}
    signed=draws.read(study,d,position_fields=('line',))
    names=DIMS if d!='KSDD2' else ('AP',)
    rows=[]
    points=[]
    for role,values in [('24_envelope',all24),*[(k,statics[k][0])for k in STATIC],
                         ('six_envelope',targets['six'])]:
        for name,v in zip(names,values):
            points.append(dict(study=study,dataset=d,panel=role,metric=name,original=float(v[0]),
                mean=float(v[1:].mean()),p05=float(np.quantile(v[1:],.05)),p95=float(np.quantile(v[1:],.95))))
    for line in np.unique(positions['line']):
        ids=np.flatnonzero(positions['line']==line)
        total={k:np.zeros(1<<len(names),np.int64)for k in targets}
        expected={k:0 for k in targets}
        for at in range(0,len(ids),512):
            q=ids[at:at+512]
            v=basis.pool(basis.path_codes[:,q,0])
            before=signed.packed[q,draws.ALL24]
            require(np.array_equal(np.packbits(source.draw.compare(v,all24)[:,1:],axis=1),before),
                    'same pooled decisions')
            for tag,target in targets.items():
                passed=wins=np.bitwise_and.reduce(signed.packed[q,:7],axis=1) if tag=='six' else (
                    before&signed.packed[q,0])
                total[tag]+=pattern_count(v,all24,target,passed)
                expected[tag]+=int(draws.count(wins).sum())
        n=int(signed.counts[ids,draws.ALL24].sum())
        for tag,value in total.items():
            require(value.sum()==n and value[0]==expected[tag],'all causes counted')
            for k,num in enumerate(value):
                label='+'.join(name for j,name in enumerate(names) if k&(1<<j))or 'pass'
                rows.append(dict(study=study,dataset=d,background=f.BACKGROUNDS[int(line)],extra=tag,
                    routes=len(ids),original24_draw_wins=n,remaining=int(value[0]),loss=n-int(value[0]),
                    event=label,events=int(num),fraction_of_base=float(num/n)))
    print('pooled',study,d,len(rows),flush=True)
    return rows,points


def intervals(result):
    """All public survivors have distinct native P43 coordinates, but may share bootstrap events."""
    a=result.arrays
    p=result.positions(('state','loc','t_bounds','cp_bounds','cuts','owner','slot'))
    good=(a['counts'][:,63].min(1)>1000)&a['observed'][:,63].all(1)
    group=np.flatnonzero(good[p['slot']])
    require(len(group) and np.all(p['loc'][group,4]==2),'P43 public subset')
    ids=p['slot'][group]
    data_by={}
    for d in DATASETS:
        bitmap,n,ori=result.draws(d).intersection(STATIC,rows=ids)
        require(ori.all()and np.array_equal(n,a['counts'][ids,63,DATASETS.index(d)]),'public recount')
        data_by[d]=bitmap
    k=np.arange(len(group))
    state=p['state'][group]
    risk,cp=p['loc'][group,2:4].T
    def spans():
        yield 'all',k
        for r,part in pp.groups(risk):
            yield 'risk',part
            for _,chosen in pp.groups(cp[part]):
                use=part[chosen]
                for block in np.split(use,np.flatnonzero(np.diff(state[use])!=1)+1):
                    yield 'run',block
                    # Test every contiguous subinterval of the observed run, without new parameters.
                    for i in range(len(block)):
                        for stop in range(i+1,len(block)+1):
                            yield 'subrun',block[i:stop]
            levels=np.unique(cp[part])
            if len(levels)>1:
                common=set.intersection(*(set(state[part[cp[part]==v]])for v in levels))
                for first in sorted(common):
                    last=first
                    while last in common:
                        yield 'rectangle',part[(state[part]>=first)&(state[part]<=last)]
                        last+=1
    for tag,q in spans():
        z=group[q]
        t=p['t_bounds'][z]
        multiple=len(np.unique(risk[q]))>1
        counts={d:int(draws.count(np.bitwise_and.reduce(bits[q],axis=0)))for d,bits in data_by.items()}
        yield dict(kind=tag,risk='all'if multiple else 'TM%04d'%(int(risk[q[0]])+1),points=len(q),
           state_first=''if multiple else int(state[q].min()),state_last=''if multiple else int(state[q].max()),
           t_open=''if multiple else float(t[:,0].min()),t_closed=''if multiple else float(t[:,1].max()),
           cp_low=float(p['cuts'][z,1].min()),cp_high=float(p['cuts'][z,1].max()),
           levels=len(np.unique(cp[q])),all_strong=int(a['strong'][ids[q]].all()),
           point_min=int(a['counts'][ids[q],63].min()),**counts,intersection=min(counts.values()))


def witnesses(result):
    source=data.stage('P43')
    a=result.arrays
    p=result.positions(('state','loc','t_bounds','cp_bounds','cuts','owner','slot'))
    h=np.flatnonzero((a['counts'][:,63].min(1)>1000)&a['observed'][:,63].all(1))
    extra=[]
    for d in DATASETS:
        _,x=source.points.read(d,('observed',))
        extra.append(x['observed'][h,0][:,[0,1,7,8]])
    for i,route in enumerate(h):
        pos=p['owner'][route]
        loc=p['loc'][pos]
        v=dict(route=int(route),source_row=int(loc[1]),risk='TM%04d'%(int(loc[2])+1),
               state=int(p['state'][pos]),t_open=float(p['t_bounds'][pos,0]),
               t_closed=float(p['t_bounds'][pos,1]),cp=float(p['cuts'][pos,1]),
               min24=int(a['counts'][route,0].min()),min30=int(a['counts'][route,63].min()))
        for j,d in enumerate(DATASETS):
            v[d+'_24']=int(a['counts'][route,0,j])
            v[d+'_30']=int(a['counts'][route,63,j])
            for k,val in zip(('micro','fp','AUROC','AP'),extra[j][i]):
                v[d+'_'+k]=int(val)if k in ('micro','fp')else float(val)
        yield v


def export(verify):
    tables={}
    sources={name:hashfile(HERE/name)for name in ('fs_explain.py','fs_data.py','fs_subsets.py','fs_draw.py',
              '../operations/paired_panels.py')}
    def publish(name,rows):
        pp.public(DEST,name,rows,verify,tables)
    for study in ('P35','P43'):
        result=f.read(study)
        sources[study]=hashfile(f.output(study)/'accepted.json')
        for name in f.TABLES:
            path=result.table(name)
            with path.open() as file:
                rows=list(csv.DictReader(file))
            if rows:
                publish(study+'_'+name,rows)
                require(hashfile(path)==tables[study+'_'+name]['sha256'],'identical subset table')
            else:
                require(study=='P35'and name=='full_pass','expected empty')
        if study=='P43':
            publish('intervals',intervals(result))
            publish('witnesses',witnesses(result))
        causes,original=[],[]
        for d in DATASETS:
            by_group,points=facets(study,d)
            causes.extend(by_group);original.extend(points)
        publish(study+'_facets',causes)
        publish(study+'_static',original)
    report=dict(sources=sources,tables=tables)
    data.stage('P43').draw.fixed(ROOT/'explain.json',dict(report=report,stamp=digest(report)),verify)
    print('accepted',verify,digest(report),flush=True)


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
    export(args.verify)
