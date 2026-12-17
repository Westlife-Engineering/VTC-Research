"""Portable validation for E006's public material. Python 3.10+, standard library only."""
import csv
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/'results'
POPULATION={'VisA':(12,6932,962,1200,722),'MVTec':(15,2908,467,1258,123),'KSDD2':(1,1668,894,110,8)}
OLD={'D','V','AN','ST','DY'}


def check(value,label):
    if not value:
        raise ValueError(label)


def rows(path):
    with path.open(encoding='utf-8',newline='') as f:
        return list(csv.DictReader(f))


def read(name):
    return rows(OUT/(name+'.csv'))


def index(data,*columns):
    out={tuple(row[k] for k in columns):row for row in data}
    check(len(data)==len(out),f'duplicate key {columns}')
    return out


def equal(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)


def verify_manifest():
    data=json.loads((OUT/'execution.json').read_text(encoding='utf-8'))
    check(data['plan_sha']=='1abc5c96142d351597480445ed64cf8f4562d4c9','wrong plan')
    for fname,spec in data['tables'].items():
        path=(HERE/fname).resolve()
        check(path.is_relative_to(OUT) and path.stat().st_size==spec['bytes']
              and hashlib.sha256(path.read_bytes()).hexdigest()==spec['sha256'],fname)
    for fname,digest in data['metadata']['files'].items():
        path=(HERE/fname).resolve()
        check(path.is_relative_to(HERE) and hashlib.sha256(path.read_bytes()).hexdigest()==digest,fname)
    scripts={p.relative_to(HERE).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
             for mask in ('*.py','*.cpp','*.sh','experts/*.py','experts/*.txt','experts/*.json')
             for p in HERE.glob(mask)}
    raw=json.dumps(scripts,sort_keys=True,separators=(',',':')).encode()
    check(hashlib.sha256(raw).hexdigest()==data['source_sha256'],'release source')
    runs=read('run_index')
    ids={row['run_id'] for row in runs}
    check(len(runs)==len(ids)==len(data['files']),'run roster')
    for row in runs:
        meta=json.loads((OUT/'runs'/(row['run_id']+'.json')).read_text(encoding='utf-8'))
        audit=meta['acceptance']
        check(audit['tag']==row['tag'] and audit['receipt_sha256']==row['receipt_sha256']
              and audit['manifest_sha256']==row['manifest_sha256']==data['files'][row['tag']]['sha256']
              and row['config_hash']==meta['config_hash'] and meta['git_commit']==data['plan_sha']
              and row['status']==meta['status'] and equal(row['gpu_hours'],meta['gpu_hours'])
              and row['parents']=='|'.join(meta['parent_run_ids']),row['tag'])
    total=read('gpu_summary')[0]
    for table in (runs,read('gpus'),read('gpu_sessions'),read('resources')):
        check(equal(sum(float(r['gpu_hours']) for r in table),total['gpu_hours']),'GPU time')
    n=read('population')
    for column,count in dict(images=17030,groups=17026,historical=85150,native_new=919620,
                             expert_direct=34060,expert_qwen=51090,qwen_new=970710,total_rows=1089920).items():
        check(sum(int(r[column]) for r in n)==count,column)
    check(len(read('calibration_gates'))==3 and
          all(float(r['seconds_before_first_test'])>=0 for r in read('calibration_gates')),'calibration order')
    print(f"Verified {len(data['tables'])} files, {len(runs)} run references, {total['gpu_hours']} GPU hours.")


def verify_screening(by_product,comp,main):
    screen=index(read('screening'),'arm','omitted')
    labels={k[2] for k in by_product if k[:2]==('VisA','ST')}
    leave=index(read('statistics/leave_one_product'),'dataset','arm','omitted')
    check(len(screen)==46*13 and len(labels)==12,'VisA omissions')
    for omitted in sorted(labels|{'ALL'}):
        kept=sorted(labels-{omitted})
        values={}
        for a in main|{'ST','AN'}:
            source=[by_product['VisA',a,label] for label in kept]
            actual=comp['VisA',a] if omitted=='ALL' else leave['VisA',a,omitted]
            v={k:sum(int(x[k]) for x in source) for k in ('micro_tp','fp','normal','micro')}
            v['auroc']=math.fsum(float(x['auroc']) for x in source)/len(source)
            check(all(equal(actual[k],v[k]) for k in v),('leave-one-out',a,omitted))
            values[a]=v
        for a in main:
            row=screen[a,omitted]
            flags={}
            for ref in ('ST','AN'):
                delta={k:values[a][k]-values[ref][k] for k in ('micro_tp','fp','auroc')}
                check(all(equal(row[ref.lower()+'_'+k+'_delta'],v) for k,v in delta.items()),(a,ref,omitted))
                flags[ref]=delta['micro_tp']>0 and delta['fp']<=9 and delta['auroc']>=-.005-1e-15
            status=('pass' if flags['AN'] else 'st_only') if flags['ST'] else 'fail'
            check(row['status']==status,(a,omitted,'status'))
    for a in main:
        check(screen[a,'ALL']['status']==comp['VisA',a]['test_gate'],('screen',a))
        check(int(comp['VisA',a]['omissions_pass'])==sum(screen[a,k]['status']=='pass' for k in labels),
              ('omissions',a))
    return {a for a in main if screen[a,'ALL']['status']=='pass'}


def compare():
    design=rows(HERE/'matrix.csv')
    experts=rows(HERE/'industrial.csv')
    all_arms={r['id'] for r in design+experts}
    main={r['id'] for r in design if r['role'] in ('anchor','sensitivity')}
    anchors={r['id'] for r in design if r['role']=='anchor'}
    controls=all_arms-OLD-main
    check((len(all_arms),len(main),len(anchors),len(controls))==(64,46,11,13),'design')
    comp=index(read('comparison'),'dataset','arm')
    quality=index(read('quality'),'dataset','arm')
    prod=index(read('statistics/by_product'),'dataset','arm','category')
    cuts=index(read('statistics/thresholds'),'dataset','arm','category')
    old=index(rows(HERE.parent/'E005-divprune-anomaly-routing/results/quality.csv'),'dataset','arm')
    check(len(comp)==len(quality)==192 and len(prod)==1792 and prod.keys()==cuts.keys(),'roster')
    for ds,(classes,cal,normal,pos,micro) in POPULATION.items():
        for arm in all_arms:
            key=ds,arm
            q=quality[key]
            c=comp[key]
            check(tuple(int(q[x]) for x in ('normal','positive','micro'))==(normal,pos,micro),key)
            products=[k for k in prod if k[:2]==key]
            check(len(products)==classes and int(c['cal_n'])==cal==sum(int(cuts[k]['n']) for k in products),key)
            check(c['source']==('reuse_verified' if arm in OLD else 'new'),key)
            for k in products:
                r=cuts[k]
                check(int(r['rank'])==(95*int(r['n'])+99)//100 and int(r['ties'])>=1
                      and int(r['false_positives'])<=int(r['n'])//20 and math.isfinite(float(r['cutoff'])),k)
            for x in ('micro_tp','tp','fp','micro','normal','positive','auroc','ap'):
                total=sum(float(prod[p][x]) for p in products)
                expected=total/classes if x in ('auroc','ap') else total
                check(equal(expected,q[x]) and equal(q[x],c[x]),(key,x))
                if arm in OLD and x!='ap':
                    check(equal(q[x],old[key][x]),('E005',key,x))
            for ref in ('ST','AN','D','V','AP192'):
                if arm==ref:
                    continue
                for subset,x in [('micro','micro_tp'),('normal','fp'),('positive','tp')]:
                    delta=int(c[x])-int(comp[ds,ref][x])
                    prefix=ref.lower()+'_'+subset+'_'
                    net=int(c[prefix+'rescued'])-int(c[prefix+'lost'])
                    check(net==(-delta if x=='fp' else delta),(key,ref,x))
    passed=verify_screening(prod,comp,main)
    pairs=index(read('anchor_controls'),'dataset','left','right')
    check(set(pairs)=={(ds,a,b) for ds in POPULATION for a in anchors|passed for b in controls},
          'anchor and passing comparisons')
    curves=read('curves')
    seen=Counter((r['dataset'],r['arm']) for r in curves if r['curve_role']!='endpoint')
    check(len(curves)==162 and len({r['axis'] for r in curves})==12
          and all(seen[ds,a]==(2 if a=='B4' else 1) for ds in POPULATION for a in main),'curves')
    for series in read('stability'):
        for ds in POPULATION:
            points=[p for p in curves if p['axis']==series['axis'] and p['dataset']==ds]
            arms=[p['arm'] for p in points if p['curve_role']!='endpoint']
            x=[float(p['parameter_value']) for p in points]
            adjacent=[a+'+'+b for a,b in zip(arms,arms[1:]) if a in passed and b in passed]
            check(x==sorted(set(x)) and '|'.join(arms)==series['new_members_in_order']
                  and '|'.join(p['arm'] for p in points)==series['members_in_order']
                  and '|'.join(adjacent)==series['pass_pairs'],('axis',series['axis'],ds))
            for p in points:
                check(all(equal(p[k],quality[ds,p['arm']][k]) for k in ('micro_tp','fp','tp','auroc','ap')),
                      ('point',ds,p['arm']))
    trace=read('mechanisms/beta_timing_micro')
    steps=index(trace,'dataset','arm','pick')
    check(len(steps)==len(POPULATION)*16*192,'beta time series')
    for ds,arm in {(r['dataset'],r['arm']) for r in trace}:
        total=0.
        for i in range(1,193):
            r=steps[ds,arm,str(i)]
            total+=float(r['mean_deduction'])
            check(int(r['images'])==POPULATION[ds][-1] and equal(total,r['mean_cumulative_deduction']),
                  ('penalties',ds,arm,i))
    print(f"Verified {len(comp)} comparisons, {len(cuts)} thresholds, {len(pairs)} control pairs.")
    print('VisA pass',len(passed),sorted(passed))


if __name__=='__main__':
    verify_manifest()
    compare()
