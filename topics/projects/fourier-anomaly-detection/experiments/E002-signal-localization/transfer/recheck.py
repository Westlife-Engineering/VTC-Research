"""Check the portable release with the Python standard library, no assets or Run required."""
from __future__ import annotations

from collections import defaultdict, Counter
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median

HERE=Path(__file__).resolve().parents[1]
OUT=HERE/'results/transfer'
ARMS='LMHN'
EPS=1e-12


def read(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


def rows(name):
    path=OUT/(name+'.csv')
    assert path.exists()!=Path(str(path)+'.gz').exists(),path
    handle=path.open('r') if path.exists() else gzip.open(str(path)+'.gz','rt')
    with handle as stream:
        return list(csv.DictReader(stream))


def near(a,b):
    assert abs(float(a)-float(b))<=EPS,(a,b)


def unique(data,keys):
    table={}
    for r in data:
        k=tuple(r[s] for s in keys.split())
        assert k not in table,k
        table[k]=r
    return table


def verify_hierarchy(tables,decision):
    index=unique(tables['support'],'db category')
    assert Counter((r['fold'],r['db']) for r in index.values())=={
        ('A','real'):12,('B','real'):6,('C','real'):9,('C','ad'):15,('C','visa'):12,('C','ksdd2'):1}
    assert all(int(r['cal'])==32 and int(r['normal'])+int(r['positive'])==int(r['queries']) for r in index.values())
    assert sum(int(r['queries']) for r in index.values())==8345
    assert sum(int(r['tiny']) for r in index.values())==1937
    classes=unique(tables['classes'],'fold db category arm method')
    macro=unique(tables['means'],'fold db arm method')
    wanted=set()
    for (db,c),r in index.items():
        fold=r['fold']
        for arm in ARMS:
            for m in decision[fold]['methods']:
                key=fold,db,c,arm,m
                wanted.add(key)
                rec=classes[key]
                for x,y in [('queries','queries'),('tiny','tiny_images'),('tiny_groups','tiny_groups'),
                            ('normal','normal_images'),('positive','anomaly_images')]:
                    assert r[x]==rec[y]
                assert (rec['coverage']!='')==(int(r['tiny'])>0)
                assert 0<=float(rec['all_gated'])<=min(float(rec['all_open']),float(rec['all_coverage']))+EPS
                assert int(rec['n'])==int(rec['queries']) and 0<int(rec['positive'])<int(rec['pixels'])
                assert 0<=float(rec['gated_actual'])<=float(rec['actual'])<=.1+EPS
                if rec['coverage']:
                    assert 0<=float(rec['gated_coverage'])<=min(float(rec['tiny_open']),float(rec['coverage']))+EPS
                    assert float(rec['coverage'])+float(rec['miss'])<=1+EPS
    assert wanted==classes.keys()
    fields=[k for k in next(iter(macro.values())) if k not in ('fold','db','arm','method')]
    for (f,d,a,m),r in macro.items():
        if d=='main':
            assert f=='C'
            refs=[macro[f,db,a,m] for db in ('real','visa')]
        else:
            refs=[classes[f,d,c,a,m] for (db,c),s in index.items() if db==d and s['fold']==f]
        assert refs
        for key in fields:
            near(mean(float(x[key]) for x in refs if x[key]!=''),r[key])
    return macro


def check_pairs(tables,macro,decision):
    paired=unique(tables['paired'],'fold db arm metric method control')
    metrics=('coverage miss auc_bg top01 region_miss first cov5 cov20 gated_coverage tiny_open '
             'false_open gated_actual all_coverage all_miss').split()
    expected={(fold,db,arm,k,m,c) for (fold,db,arm,c) in macro for k in metrics
              for m in ['Q11','Harmonic',*[x['method'] for x in decision[fold]['candidates']]] if c!=m}
    assert expected==set(paired)
    formal=[]
    for (fold,db,arm,k,m,c),row in paired.items():
        a,b=macro[fold,db,arm,m],macro[fold,db,arm,c]
        near(row['candidate_mean'],a[k])
        near(row['opponent_mean'],b[k])
        near(row['delta'],float(a[k])-float(b[k]))
        for prefix in ['group','image']:
            changed=int(row[prefix+'_increased'])+int(row[prefix+'_decreased'])
            assert changed+int(row[prefix+'_tied'])==int(row['paired_'+prefix+'s'])
            if prefix=='group':
                assert changed==int(row['change_groups'])
        ci=row['status']=='eligible'
        if ci:
            assert int(row['bootstrap_valid'])==2000 and int(row['change_groups'])>=5
            assert float(row['ci_low'])<float(row['ci_high'])
        else:
            assert row['ci_low']==row['ci_high']==''
        if row['formal']=='True':
            assert (fold,db,arm,k)==('C','main','M','coverage') and row['bonferroni_m']=='4'
            if ci:
                assert float(row['simultaneous_low'])<=float(row['ci_low'])
                assert float(row['simultaneous_high'])>=float(row['ci_high'])
            formal.append(row)
        else:
            assert row['formal']=='False' and row['bonferroni_m']=='0'
            assert row['simultaneous_low']==row['simultaneous_high']==''
    assert formal==tables['primary']
    assert {(r['method'],r['control']) for r in formal}=={
          (r['method'],r['control']) for r in decision['C']['confirm']}
    for r in tables['omission']:
        p=paired[r['fold'],r['db'],'M',r['metric'],r['method'],r['control']]
        assert float(r['max_error'])<=EPS
        for key in ['candidate_mean','opponent_mean','delta','paired_groups','paired_images','change_groups']:
            near(p[key],r[key])
        if r['worst_omission']:
            near(p['worst_omission'],r['worst_omission'])
    return paired


def check_decisions(decision,paired):
    def get(m,c,fold='A',db='real',k='coverage'):
        return paired[fold,db,'M',k,m,c]
    def diff(*args,**kwargs):
        return float(get(*args,**kwargs)['delta'])
    a0=decision['A0']
    h='Harmonic'
    assert a0['trigger_a1']==(diff(h,h+'Shift',k='top01')>EPS and any(
            diff(h,c)<=EPS or diff(h,c,k='miss')>EPS for c in ['Q19',h+'Weight']))
    assert a0['trigger_a2']==any(diff(m,c)<-EPS for m in [h,'Q11']
            for c in ['Q19','Q01','Q02','Q03','Q04',h+'Weight'])
    assert decision['A']['rounds']==['A0']+[s for s in ['A1','A2'] if a0['trigger_'+s.lower()]]
    for f,next_fold in [('A','B'),('B','C')]:
        passing=[]
        for row in decision[f]['screen']:
            rec=row['candidate']
            m,c=rec['method'],rec['parent']
            main=get(m,c,f)
            checks=dict(gain=float(main['delta'])>=.01-EPS,groups=int(main['change_groups'])>=5,
                        miss=diff(m,c,f,k='miss')<=EPS)
            if f=='A':
                checks['leave_one']=float(main['worst_omission'])>EPS
            else:
                checks['spatial']=diff(m,'Q19',f)>EPS
            assert checks==row['checks'] and row['passes']==all(checks.values())
            if row['passes']:
                passing.append((-float(main['worst_omission']),m,rec))
        winner=min(passing)[-1] if passing else None
        assert decision[f]['selected']==winner
        assert decision[next_fold]['candidates']==([winner] if winner else [])
        if winner is None:
            assert decision[next_fold]['methods']==a0['methods']
    final=decision['C']
    assert final['selected']==decision['B']['selected']
    expected=[('Q11','Q01'),(h,'Q19')]
    if final['selected']:
        candidate=final['selected']
        expected.extend((candidate['method'],rhs) for rhs in dict.fromkeys(('Q19',candidate['parent'])))
    assert [(r['method'],r['control']) for r in final['confirm']]==expected
    assert final['family']==4 and final['unused']==4-len(expected)
    for r in final['confirm']:
        m,c=r['method'],r['control']
        main=get(m,c,'C','main')
        for k,column in [('delta','delta'),('lower','simultaneous_low'),('upper','simultaneous_high'),
                         ('worst','worst_omission')]:
            if r[k] is not None:
                near(main[column],r[k])
            else:
                assert not main[column]
        for key in ('real','visa'):
            near(diff(m,c,'C',key),r[key])
        near(diff(m,c,'C','main','miss'),r['miss'])
        checks=dict(gain=r['delta']>=.01-EPS,lower=r['lower'] is not None and r['lower']>EPS,
                    real=r['real']>EPS,visa=r['visa']>EPS,miss=r['miss']<=EPS,leave_one=r['worst']>EPS)
        assert r['checks']==checks and r['passes']==all(checks.values())


def check_products(t):
    index=unique(t['products'],'sample metric method control')
    pairs=[('Q11','Q01'),('Q11','Q19'),('Harmonic','Q19'),('Harmonic','Q06'),
           ('Harmonic','HarmonicShift'),('Harmonic','HarmonicWeight')]
    samples='A-real B-real C-real BC-real ABC-real C-ad C-ksdd2 C-visa C-main'.split()
    assert set(index)=={(s,k,m,c) for s in samples for k in ('coverage','miss','top01') for m,c in pairs}
    classes=unique([x for x in t['classes'] if x['arm']=='M' and int(x['tiny_groups'])>0],
                   'fold db category method')
    for (s,k,m,c),r in index.items():
        fold,db=s.split('-')
        names=['real','visa'] if db=='main' else [db]
        by=defaultdict(list)
        for (f,d,cat,j),a in classes.items():
            if f in fold and d in names and j==m:
                by[d].append(float(a[k])-float(classes[f,d,cat,c][k]))
        assert set(by)==set(names) and int(r['libraries'])==len(names)
        change=sum(by.values(),[])
        assert len(change)==int(r['classes'])
        assert int(r['increased'])==sum(x>EPS for x in change)
        assert int(r['decreased'])==sum(x< -EPS for x in change)
        near(r['delta'],mean(mean(v) for v in by.values()))
        near(r['median'],mean(median(v) for v in by.values()))
        assert int(r['draws'])==(2000 if min(map(len,by.values()))>=2 else 0)


def diagnostics(t,macro,decision):
    for r in t['conditional']:
        assert sum(int(r[k]) for k in ['gained','lost','both','neither'])==int(r['high'])
        assert int(r['recovered_from_miss'])<=min(int(r['reference_missed']),int(r['gained']))
    for r in t['transitions']:
        assert sum(int(r[k]) for k in ['gained','lost','both','neither'])==int(r['regions'])
    for r in t['high']:
        assert sum(int(r[k]) for k in ['high_covered','high_partial','high_missed'])==int(r['high'])
    geometry={}
    for r in t['ties']:
        a=macro[r['fold'],r['db'],'M',r['method']]
        triple=tuple(float(r[k]) for k in ['random_coverage','random_miss','ceiling'])
        assert 0<=triple[0]<=triple[2]<=1+EPS and 0<=triple[1]<=1+EPS
        assert triple[0]+triple[1]<=1+EPS
        ref=geometry.setdefault((r['fold'],r['db']),triple)
        for x,y in zip(triple,ref):
            near(x,y)
        for k in ('coverage','miss'):
            near(a[k],r[k])
            assert float(r['min_'+k])-EPS<=float(r['expected_'+k])<=float(r['max_'+k])+EPS
        assert float(r['max_coverage'])<=float(r['ceiling'])+EPS
    assert set(unique(t['ties'],'fold db method'))=={(f,d,m) for f,d,a,m in macro if a=='M'}
    times=unique(t['timing'],'fold db arm method')
    assert set(times)=={key for key in macro if key[1]!='main'}
    for key in macro:
        if key[1]=='main':
            continue
        r=times[key]
        assert int(r['calls'])==4*int(r['groups']) and int(r['warmup_calls'])==5*int(r['first_calls'])
        assert 0<float(r['p50_ms'])<=float(r['p90_ms'])<=float(r['p95_ms']) and int(r['peak_bytes'])>0
    for f in 'ABC':
        blocks=[r for r in t['timing'] if r['fold']==f]
        rec=decision[f]['timing']
        for k,w in [('calls','records'),('first_calls','first'),('warmup_calls','warmups')]:
            assert sum(int(r[k]) for r in blocks)==rec[w]
        assert rec['exact_calls']==rec['records']+rec['first']
        assert rec['groups']==sum(int(r['groups']) for r in blocks if r['arm']=='M' and r['method']=='Q01')
        assert rec['tasks']==4*sum(r['fold']==f for r in t['support'])
        for a in ARMS:
            assert len({r['gpu'] for r in blocks if r['arm']==a})==1
        for db in {r['db'] for r in blocks}:
            assert len({(r['normal_groups'],r['abnormal_groups'],r['groups']) for r in blocks if r['db']==db})==1
    check_products(t)
    for r in t['products']:
        assert int(r['increased'])+int(r['decreased'])+int(r['tied'])==int(r['classes'])
        if int(r['draws']):
            assert int(r['draws'])==2000 and float(r['product_low'])<=float(r['product_high'])
        else:
            assert r['product_high']==r['product_low']==''
        fold,db=r['sample'].split('-')
        k,m,c=r['metric'],r['method'],r['control']
        if len(fold)==1:
            near(r['delta'],float(macro[fold,db,'M',m][k])-float(macro[fold,db,'M',c][k]))


def validate():
    assert __debug__
    manifest=read('evidence')
    info=read('inventory')
    for folder,key in [(OUT,'published'),(HERE,'versions')]:
        for f,expected in manifest[key].items():
            assert sha256((folder/f).read_bytes()).hexdigest()==expected,f
    assert {f.removesuffix('.gz').removesuffix('.csv') for f in manifest['published']
            if f.endswith(('.csv','.csv.gz'))}==set(manifest['rows'])
    t={k:rows(k) for k in manifest['rows']}
    assert {k:len(v) for k,v in t.items()}==manifest['rows']
    assert info['orientations']['pairs']==5354*8004
    assert info['orientations']['evaluated']==8*5354*8004
    assert info['orientations']['unique_hits']==0
    assert info['cohort']['cross_library_edges']==0
    assert info['controls']['all_pairs']==27515*27514//2
    extra=info['active_real_followup']
    assert extra['pairs']==4320*4319//2+4320*(10105-4320)
    assert extra['cross_fold']==1920*960+(1920+960)*(10105-2880)
    assert extra['exact']==0 and extra['effective']['distinct_all']==4*10105
    assert extra['matches']=={'strict':2,'isolate':2,'loose':4}
    assert all(r['normal'] and r['scope'].split('/')[1] in ('A-A','C-C') for r in extra['hits'])
    assert {r['category'] for r in extra['hits'] if r['strict']}=={'u_block','button_battery'}
    assert sum(int(r['queries']) for r in t['classes'])==manifest['counts']['maps']
    assert manifest['counts']['pairs']==3*manifest['counts']['maps']
    for s,v in manifest['stages'].items():
        count=sum(int(r['accepted']) for r in t['sessions'] if r['kind']=='quality' and r['stage']==s)
        assert count==v['quality_packets'] and all(abs(e['abs_error'])<=EPS for e in v['cpu'])
    hardware=manifest['hardware']
    near(hardware['gpu_hours'],hardware['probe_gpu_hours']+sum(float(r['gpu_hours']) for r in t['sessions']))
    decision=read('decisions')
    macro=verify_hierarchy(t,decision)
    pairs=check_pairs(t,macro,decision)
    check_decisions(decision,pairs)
    diagnostics(t,macro,decision)
    return manifest,decision,t


if __name__=='__main__':
    meta,decisions,data=validate()
    print('Verified',meta['run'],len(data['paired']),'paired rows,',
          len(data['primary']),'formal comparisons,',sum(r['passes'] for r in decisions['C']['confirm']),'passed')
