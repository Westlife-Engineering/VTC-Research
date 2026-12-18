"""P28b. Keep all aliases and make the weighting of repeated decisions explicit."""
from argparse import ArgumentParser
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
import st_transfer as tr
import st_compare as c
import st_run as st
from st_run import (ROOT,OUT,MODES,ROLES,REF,DS,V,M,K,REPS,METRICS,
        check,load,require,hashfile,run_dir,tag,columns,s,checked_csv,install)
from common6 import csv_rows,digest

THREE=('fixed','calibration_only','test_only','both')
FIELDS=('W_all','G_all','Bm_all','L_all','U_all','gain','lost','same_fp','same_all','AP192','beats_G','beats_Bm')
WEIGHTS=('segments','unique_W','unique_pair')
MEASURES=tuple(k for k,_,_ in tr.EFFECTS)


def source(d,stamp,rows):
    meta=load(c.DEST/(d+'.json'))
    require(meta['stamp']==stamp and meta['prior']==hashfile(run_dir(tag(d))/'accepted.json')
       and meta['code']==hashfile(c.__file__)and meta['archive']==hashfile(c.DEST/(d+'.npz')) and
       all(v['sha256']==hashfile(c.BASE/d/(k+'.csv'))for k,v in meta['files'].items()),'paired')
    info=load(tr.RAW/d/'accepted.json')
    desc=info['spec']
    require(digest(desc)==info['sha256']and desc['stamp']==stamp and desc['code']==hashfile(tr.__file__)
        and all(v['sha256']==hashfile(tr.OUT/k) for k,v in desc['tables'].items()),'transfers')
    a=csv_rows(tr.OUT/(d+'-library.csv'))
    u=csv_rows(tr.OUT/(d+'-products.csv'))
    require([k['case']for k in a]==[k['case']for k in rows]==desc['cases'],'transfer order')
    b={m:csv_rows(c.BASE/d/(m+'_cases.csv'))for m in MODES}
    for m,v in b.items():
        require([k['case']for k in v]==desc['cases'],'cases')
    for i,r in enumerate(rows):
        require(int(b['both'][i]['all'])==int(r[d+'_best24'])and int(b['both'][i]['AP192'])==int(r[d+'_AP192']),
           'replay rates')
        for k in ('micro_tp','fp','tp'):
            origin=float(a[i]['both_'+k+'_observed'])
            avg=float(a[i]['both_'+k+'_mean'])
            require(float(b['fixed'][i]['G_'+k])==origin and float(b['calibration_only'][i]['G_'+k])==avg,
                    'held-out answers')
            for suffix,want in (('observed',origin),('mean',avg)):
                k1=k+'_'+suffix
                require(abs(float(a[i]['threshold_at_g_'+k1])+float(a[i]['answer_at_w_'+k1])-want)<1.e-10
                     and abs(float(a[i]['answer_at_g_'+k1])+float(a[i]['threshold_at_w_'+k1])-want)<1.e-10,
                       'response decomposition')
    p=defaultdict(list)
    for r in u:
        p[r['case']].append(r)
    require(len(p)==len(a)and all(len(v)==2*len(desc['products'])for v in p.values()),'strata')
    return b,a,p


def groups(rows):
    groups=defaultdict(list)
    signals={r['code']:r for r in csv_rows(st.cp.OUT/'signals.csv')}
    directions={r['arm']:r for r in csv_rows(st.cp.OUT/'directions.csv')}
    for i,r in enumerate(rows):
        groups['group',r['group']].append(i)
        if r['group']!='complete':
            continue
        for k in ('extra_fp','extra_both','position','gate','code','side','arm','new','low','high'):
            groups[k,r[k]].append(i)
        f=signals[r['code']]
        groups['field',f['field']].append(i)
        groups['scale',f['top']+'/'+f['denominator']].append(i)
        u=directions[r['arm']]
        groups['change',u['changes']or 'outside_grid'].append(i)
    return groups


def deduplicate(ids,ix,weight):
    if weight=='segments':
        return np.array(ids)
    keep={}
    for i in ids:
        key=ix['W'][i] if weight=='unique_W'else (ix['W'][i],ix['G'][i])
        keep.setdefault(key,i)
    return np.array(list(keep.values()))


def conditions(rows,panels,deltas):
    z=[]
    for i,r in enumerate(rows):
        x={k:r[k]for k in ('case','group','cell','t','arm','low','high','position','side','new','extra_fp','extra_both')}
        for m in MODES:
            v={d:panels[d][m][i]for d in DS}
            x[m+'_rates']=int(all(int(v[d]['W_all'])>int(v[d]['G_all'])for d in DS))
            for arm in ('G','Bm'):
                def value(d,k):
                    return float(v[d][arm+'_'+k])
                micro=all(value(d,'micro_tp')>0 and value(d,'fp')<=0 for d in (V,M))
                auc=all(value(d,'auroc')>=-1.e-14 for d in (V,M))
                ap=value(K,'ap')>1.e-14
                x[m+'_'+arm+'_alarms']=int(micro)
                x[m+'_'+arm+'_all']=int(micro and auc and ap)
                x[m+'_'+arm+'_rank']=int(auc and ap)
            if m in ('fixed','calibration_only'):
                suffix='observed'if m=='fixed'else'mean'
                for effect in MEASURES:
                    def amount(d,k):
                        return float(deltas[d][i][effect+'_'+k+'_'+suffix])
                    x[m+'_'+effect]=int(all(amount(d,'micro_tp')>0 and amount(d,'fp')<=0 for d in (V,M)))
                require(x[m+'_both']==x[m+'_G_alarms'],'cross check')
        x['all_modes']=int(all(x[m+'_G_all']for m in MODES))
        z.append(x)
    return z


def subgroup(rows,ix,panels,cases):
    counts=[]
    flags=[]
    keys=list(cases[0])
    tally=keys[keys.index('fixed_rates'):]
    require(tally[0]=='fixed_rates','columns')
    for (k,v),idx in groups(rows).items():
        for weight in WEIGHTS:
            if weight!='segments'and k not in ('group','position','extra_fp','extra_both','new'):
                continue
            take=deduplicate(idx,ix,weight)
            common=dict(axis=k,level=v,weight=weight,points=len(take))
            flags.append(dict(**common,**{u:sum(cases[i][u]for i in take)for u in tally}))
            for d in DS:
                for m in MODES:
                    panel=panels[d][m]
                    a=np.asarray([[int(panel[j][key])for key in FIELDS]for j in take])
                    record=dict(**common,dataset=d,mode=m,draws=len(a)*REPS,
                           **{key:y for key,y in zip(FIELDS,a.sum(0),strict=True)},
                           net=(a[:,0]-a[:,1]).sum(),improve=(a[:,0]>a[:,1]).sum(),
                           tie=(a[:,0]==a[:,1]).sum(),lose=(a[:,0]<a[:,1]).sum(),
                           median=np.median(a[:,0])/REPS,at_least_half=(a[:,0]*2>=REPS).sum())
                    require(record['net']==record['gain']-record['lost'],'symmetric changes')
                    counts.append(record)
    return counts,flags


def aggregate(rows,ix,deltas,products):
    stats=[]
    components=[]
    x=groups(rows)
    for k,v in [('group','complete'),('group','better'),('group','grid'),('group','median'),
             ('extra_fp','1'),('extra_both','1'),('position','middle'),('new','1')]:
        for weight in ('segments','unique_pair'):
            take=deduplicate(x[k,v],ix,weight)
            for d in DS:
                pieces=defaultdict(list)
                for i in take:
                    for row in products[d][rows[i]['case']]:
                        pieces[row['product'],row['assignment']].append(row)
                values=[('ALL','all',[deltas[d][i]for i in take]),*[(a,b,u)for (a,b),u in pieces.items()]]
                for cat,group,parts in values:
                    require(len(parts)==len(take),'same denominator')
                    record=dict(axis=k,level=v,weight=weight,dataset=d,product=cat,assignment=group,
                                points=len(take))
                    for e in MEASURES:
                        for m in ('micro_tp','fp','tp'):
                            for suffix in ('observed','mean'):
                                key=e+'_'+m+'_'+suffix
                                record[key]=np.mean([float(r[key])for r in parts])
                    (stats if cat=='ALL'else components).append(record)
    return stats,components


def main(verify):
    stamp,spec=check()
    selection,ix=columns(spec)
    rows=csv_rows(st.cp.LOC/'overview.csv')
    require([r['case']for r in rows]==[r['case']for r in selection],'locations')
    panels,deltas,products={},{},{}
    for d in DS:
        panels[d],deltas[d],products[d]=source(d,stamp,rows)
    cases=conditions(rows,panels,deltas)
    totals,flags=subgroup(rows,ix,panels,cases)
    stages,parts=aggregate(rows,ix,deltas,products)
    tables={k:checked_csv(OUT/(k+'.csv'),v,verify)for k,v in [('cases',cases),('groups',totals),
                    ('improvements',flags),('transfer_totals',stages),('by_product',parts)]}
    require(max(r['bytes']for r in tables.values())<4800000,'table sizes')
    s.rs.fixed(ROOT/'results.json',dict(stamp=stamp,tables=tables,code=hashfile(__file__),
      sources={d:[hashfile(c.DEST/(d+'.json')),hashfile(tr.RAW/d/'accepted.json')]for d in DS}),verify)
    print({k:v['rows']for k,v in tables.items()},flush=True)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('--verify',action='store_true')
    a=cli.parse_args()
    install()
    main(a.verify)
