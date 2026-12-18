"""Publish all 219 configurations, with the full signed detail accessible by run."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby, product
from pathlib import Path
from statistics import median

import numpy as np

import factor_statistics as f
from common6 import ALL, DS, DIRECT, EXTERNAL, HERE, csv_rows, hashfile, load, require, run_dir, sha
from analysis6 import checked_csv, keyed
from design import ADDED, ALL_ROWS, COMBINED, DIR, PAIRS, REFS
from scales import axes

OUT = DIR/'results'/'factor'
KINDS = ('statistics', 'mechanisms')
NAMES = ('micro_tp', 'fp', 'tp', 'auroc', 'ap', 'micro_tp_at_05')
OLD = keyed(csv_rows(DIR/'results/initial_landscape.csv'), 'dataset', 'arm')
GRID = keyed(ALL_ROWS, 'arm')
HOST = tuple(a for a in COMBINED if a not in (*DIRECT, *EXTERNAL, 'D'))
require(len(HOST) == 213 and len(GRID) == 165 and len(COMBINED) == 219, 'factorial arms')


def passes(v, r, relaxed=False):
    return int(float(v['micro_tp']) > float(r['micro_tp']) and
               float(v['fp']) <= float(r['fp']) + 9 * relaxed and
               float(v['auroc']) - float(r['auroc']) >= (-.005-4*np.finfo(float).eps if relaxed else 0.))


def schema(arm):
    spec = GRID.get(arm, {})
    old = arm in ALL
    ref = OLD[DS[0], arm] if old else {}
    return dict(arm=arm, source='original' if old else 'new',
                scope=ref.get('scope', 'single_host_192'),
                family=ref.get('family') or spec['axis'] or spec['role'],
                **{k: spec.get(k, '') for k in ('role','axis','value','d','a','lam','b','c','strength')})


def pareto(q):
    x = np.array([[float(q[a][k]) for k in ('micro_tp','fp','auroc','ap','tp')] for a in HOST])
    x[:,1] *= -1
    result = defaultdict(dict)
    for dims in (3, 5):
        for a, row in zip(HOST, x, strict=True):
            diff = x[:, :dims] - row[:dims]
            result[a]['dominators_'+str(dims)] = int(((diff>=0).all(1) & (diff>0).any(1)).sum())
    return result


def robust(q,sens,leave):
    levels = ['alarms_lower','alarms_exact','alarms_upper']
    result={}
    for a,r in q.items():
        def at(arm,level):
            return dict(micro_tp=sens[arm,'micro'][level], fp=sens[arm,'normal'][level],
                        auroc=q[arm]['auroc'])
        actual=at(a,levels[1])
        require(all(int(float(actual[k]))==int(float(r[k])) for k in ('micro_tp','fp')),'alarm totals')
        def check(i,j):
            return passes(at(a,i),at('AP192',j))
        def double(i,j,k):
            return int(passes(at(a,i),at('ST',j),True) and passes(at(a,i),at('AN',k),True))
        omitted=list(leave.values())
        result[a]=dict(micro_lower=sens[a,'micro'][levels[0]],micro_upper=sens[a,'micro'][levels[-1]],
            fp_lower=sens[a,'normal'][levels[0]],fp_upper=sens[a,'normal'][levels[-1]],
            micro_ties=sens[a,'micro']['ties'],normal_ties=sens[a,'normal']['ties'],
            AP192_same=sum(check(i,i) for i in levels),
            AP192_independent=sum(check(i,j) for i,j in product(levels,repeat=2)),
            dual_same=sum(double(i,i,i) for i in levels),
            dual_independent=sum(double(i,j,k) for i,j,k in product(levels,repeat=3)),
            omitted_trials=len(omitted),
            omitted_strict=sum(passes(v[a],v['AP192']) for v in omitted) if omitted else '',
            omitted_dual=sum(passes(v[a],v['ST'],True) and passes(v[a],v['AN'],True)
                             for v in omitted) if omitted else '')
    return result


def build(ds,src):
    q=keyed(src['quality'],'arm')
    require(tuple(q)==COMBINED,'arm order')
    omit=defaultdict(dict)
    for v in src['leave_one_product']:
        if int(v['normal']) and int(v['micro']):
            omit[v['omitted']][v['arm']]=v
    sens=keyed([r for r in src['threshold_sensitivity'] if r['category']=='ALL' and r['phase']=='test'],
               'arm','subset')
    cover=keyed([r for r in src['factor_coverage'] if r['subset']=='micro' and r['prefix']=='192'],'arm')
    require(tuple(cover)==ADDED,'coverage order')
    checks=robust(q,sens,omit)
    ranks=pareto(q)
    gates=keyed([r for r in src.get('screening',[]) if r['omitted']=='ALL'],'arm')
    rows=[]
    for a,r in q.items():
        keep=OLD[ds,a] if a in ALL else cover[a]
        flags={v+'_strict':passes(r,q[v]) for v in REFS}
        flags.update({v+'_passes':passes(r,q[v],True) for v in ('ST','AN','AP192')})
        flags['dual']=flags['ST_passes']*flags['AN_passes']
        if a in gates:
            require(flags['dual']==int(gates[a]['status']=='pass'),'native gate mismatch')
        if a in ADDED:
            require(int(keep['tp'])==int(r['micro_tp']),'coverage totals')
        rows.append(dict(dataset=ds,**schema(a),
                         **{k:r[k] for k in r if k not in ('dataset','arm','category')},
                         **flags,**checks[a],**ranks[a],
                         **{k:keep.get(k,'') for k in ('area','any_hit','all_cells','full_but_missed')}))
    return rows


def axis_tables(ds,rows,output):
    by=keyed(rows,'arm')
    for key in axes.AXES:
        values=axes.AXES[key]
        records=[by[a] for a in values.values()]
        for i,(u,a) in enumerate(values.items()):
            item=by[a]
            output['axis_grid'].append(dict(dataset=ds,name=key,component=axes.PART[key],
                level=u,ordinal=i,arm=a,kind=axes.KINDS[key],main=int(key in axes.PRIMARY),
                **{v:item[v] for v in (*NAMES,'dual','AP192_passes','AP192_strict',
                    'AP192_independent','dual_independent','omitted_strict','omitted_dual')}))
        for gate in ('dual','AP192_passes','AP192_strict'):
            blocks=[]
            for ok,group in groupby(enumerate(records),lambda t: t[1][gate]):
                batch=list(group)
                if ok:
                    idx=[j for j,_ in batch]
                    blocks.append(idx)
            categorical=axes.KINDS[key]=='category'
            output['axis_regions'].append(dict(dataset=ds,name=key,main=int(key in axes.PRIMARY),
                kind=axes.KINDS[key],component=axes.PART[key],criterion=gate,n=len(values),
                passes=sum(map(len,blocks)),accepted='|'.join(str(t) for t,r in zip(values,records)
                    if r[gate]),blocks='' if categorical else len(blocks),
                longest='' if categorical else max(map(len,blocks),default=0),
                sampled_segments='' if categorical else '|'.join(
                    str(tuple(values)[ii[0]])+'..'+str(tuple(values)[ii[-1]]) for ii in blocks)))
    for family,selection in [('all_added',ADDED),('single_host_192',HOST)]+[
          (k,tuple(a for a in ADDED if by[a]['family']==k)) for k in sorted({by[a]['family'] for a in ADDED})]:
        pack=[by[a] for a in selection]
        out=dict(dataset=ds,family=family,n=len(pack))
        for k in ('dual','AP192_passes',*(x+'_strict' for x in REFS)):
            out[k]=sum(r[k] for r in pack)
        out['dual_independent']=sum(r['dual_independent']==27 for r in pack)
        out['AP192_independent']=sum(r['AP192_independent']==9 for r in pack)
        for k in NAMES:
            v=[float(r[k]) for r in pack]
            out.update({k+'_low':min(v),k+'_median':median(v),k+'_high':max(v)})
        output['families'].append(out)


def inspect(ds, kind, stamp, entries):
    name=f.name(ds,kind)
    folder=run_dir(name)
    accepted=folder/'accepted.json'
    meta=load(accepted)
    require(meta['experiment']==stamp and meta['parents']==f.provenance(ds) and
            meta['configuration']==hashfile(folder/'config.json') and meta['dataset']==ds
            and meta['kind']==kind and meta['run']==folder.name and meta['sources']==f.identity(),
            'factor receipt mismatch')
    bundle={}
    for k,v in sorted(meta['files'].items()):
        path=folder/(k+'.csv')
        require(hashfile(path)==v['sha256'] and path.stat().st_size==v['bytes'],'bad detail '+k)
        if k not in ('product_paired_intervals','arm_intervals','interpolation','availability'):
            bundle[k]=csv_rows(path)
            require(len(bundle[k])==v['rows'] and all(r['dataset']==ds for r in bundle[k]),'table shape')
        entries.append(dict(dataset=ds,kind=kind,run=folder.name,accepted=hashfile(accepted),
                            config=meta['configuration'],stamp=stamp,table=k,**v))
    return bundle


def collect(ds,out,stamp):
    tables={}
    for k in KINDS:
        data=inspect(ds,k,stamp,out['receipts'])
        require(not (tables.keys() & data.keys()),'name collision')
        tables.update(data)
    rows=build(ds,tables)
    axis_tables(ds,rows,out)
    out['comparison'].extend(rows)
    for name in ('by_product','thresholds','factor_effects','factor_background','factor_residual',
                 'factor_third','factor_coverage','factor_selection_order','factor_coverage_transitions',
                 'factor_readout','factor_selector_checks','factor_mechanism_audit','factor_localization',
                 'factor_maps_by_product','transitions','familywise_intervals','analysis'):
        out[name.removeprefix('factor_')].extend(tables[name])
    keep=(*NAMES[:5],'micro_at_05')
    for v in tables['paired_intervals']:
        out['pairs'].append({k:x for k,x in v.items()
              if k in ('dataset','left','right') or any(k.startswith(key+'_') for key in keep)})
    out['sensitivity'].extend(r for r in tables['threshold_sensitivity'] if r['category']=='ALL')
    if ds=='VisA':
        out['dual_screen'].extend(tables['screening'])
    require(len(tables['paired_intervals'])==len(PAIRS),'pair count')
    print('factor receipts',ds,len(tables),len(rows),'new dual',
          sum(v['dual'] for v in rows if v['source']=='new'),'new AP192 strict',
          sum(v['AP192_strict'] for v in rows if v['source']=='new'),flush=True)
    return keyed(rows,'arm')


def publish(verify,only):
    f.install()
    stamp=f.check()
    output=defaultdict(list)
    by={ds:collect(ds,output,stamp) for ds in DS if not only or ds==only}
    if only:
        return
    require(len(output['comparison'])==657 and len(output['effects'])==3*93*5 and
            len(output['axis_grid'])==3*578 and len(output['pairs'])==3*155*9,'main tables')
    for a in COMBINED:
        record=schema(a)
        for ds in DS:
            row=by[ds][a]
            record.update({ds+'_'+k:row[k] for k in (*NAMES,'dual','AP192_strict','AP192_passes',
                          'D_strict','AnomalyDINO672_strict','area','full_but_missed')})
        record.update({v:by['VisA'][a][v]*by['MVTec'][a][v] for v in
                       ('AP192_strict','AP192_passes','dual','D_strict')})
        output['cross'].append(record)
    require(f.check()==stamp,'experiment drift')
    for k,rows in output.items():
        print(k,checked_csv(OUT/(k+'.csv'),rows,verify),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify',action='store_true')
    parser.add_argument('--check-dataset',choices=DS)
    args=parser.parse_args()
    publish(args.verify,args.check_dataset)
