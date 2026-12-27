"""Offline audit for the gpu39 E002 development tables. Standard library, no Run directory."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[4]
RESULTS = HERE/'results'
ARMS = 'LMHN'
LIMIT = 1e-12
KEY = ('arm','method')
PAIR = (*KEY,'control')
INPUT = '1e6036696de82592c79fb371f28b7bfb4a45df0123e3726b4da4dc6413180ab8'
BASELINE = '970d749d34b866815169cec7f4c70072fa2914c6'
STUDIES = {'redistribution':(32,14,11,157,{'DPhaseLow':7,'DLapLow':6,'K16xCross':10}),
           'harmonics':(42,26,15,191,{'Harmonic':12,'K16Bis':8,'K16NearScale':7})}


def read(p):
    return json.loads(p.read_bytes())


def check(base,key,want):
    path = (base/key).resolve(strict=True)
    assert base in path.parents and sha256(path.read_bytes()).hexdigest()==want, key
    return path


def rows(p):
    opener = gzip.open if p.suffix=='.gz' else open
    with opener(p,'rt',encoding='utf8',newline='') as f:
        yield from csv.DictReader(f)


def keyed(items,keys=KEY):
    result = {}
    for r in items:
        k = tuple(r[x] for x in keys)
        assert k not in result,k
        result[k] = r
    return result


def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=3.e-12,abs_tol=3.e-12),(x,y)


def flag(v):
    assert v in ('True','False'),v
    return v=='True'


def pairing(r):
    assert int(r['bootstrap_valid'])==2000
    for k in ('images','groups'):
        assert int(r['paired_'+k])==int(r['expected_'+k])
        assert sum(int(r[k[:-1]+'_'+s]) for s in ('increased','decreased','tied'))==int(r['paired_'+k])
    assert int(r['group_increased'])+int(r['group_decreased'])==int(r['change_groups'])
    if int(r['change_groups'])<5:
        assert not r['ci_low'] and not r['ci_high']
    close(float(r['candidate_mean'])-float(r['opponent_mean']),r['delta'])


def equivalence(data,root):
    """Recreate the two-level macro and leave-Vial-out arithmetic from separate class rows."""
    group = defaultdict(lambda:defaultdict(dict))
    for r in rows(root/'tables/class_metrics.csv.gz'):
        k = r['arm'],r['method']
        if float(r['area'])==10 and float(r['hot'])==1 and k in data:
            d = group[k][r['db']]
            assert r['category'] not in d
            d[r['category']] = r
    assert group.keys()==data.keys()
    metrics = ['coverage','miss','gated_coverage','gated_actual','false_open','ap']
    def avg(db,name,omit=''):
        return mean(float(x[name]) for c,x in db.items() if c!=omit)
    parts = {}
    for k,sub in group.items():
        assert set(sub['a2'])=={'fabric','rice','sheet_metal','vial'}
        assert set(sub['real'])=={'bottle_cap','mint','usb_adaptor'}
        for m in metrics:
            close(mean(avg(d,m) for d in sub.values()),data[k][m])
        parts[k] = dict(a2=avg(sub['a2'],'coverage'),real=avg(sub['real'],'coverage'),
            without_vial=mean(avg(d,'coverage','vial') for d in sub.values()))
    return parts


def verify_pairs(data,parts,root,n):
    contrasts = keyed(rows(root/'contrasts.csv'),PAIR)
    trans = keyed(rows(root/'transitions.csv'),PAIR)
    assert contrasts.keys()==trans.keys() and len(trans)==4*n
    seen = set()
    for name in ('paired','ranking_paired'):
        for r in rows(root/f'tables/{name}.csv.gz'):
            k = tuple(r[x] for x in PAIR)
            p = (k,int(float(r.get('area',10))),r['metric'])
            assert k in contrasts and p not in seen
            seen.add(p)
            pairing(r)
            if p[1:] == (10,'coverage'):
                assert int(r['paired_images'])==388 and int(r['paired_groups'])==212
                for label in ('candidate_mean','opponent_mean','delta','ci_low','ci_high'):
                    if r[label]:
                        close(r[label],contrasts[k][label])
                    else:
                        assert not contrasts[k][label]
    expected = {(area,m) for area in (5,10,20) for m in ('coverage','miss')}
    expected.update((10,m) for m in ('first','region_miss','gated_coverage','gated_actual','false_open',
                                     'tiny_open','auc','top01'))
    assert seen=={(k,a,m) for k in contrasts for a,m in expected}
    for k,r in contrasts.items():
        a,m,c = k
        x,y = (a,m),(a,c)
        assert m!=c and data[x]['family']==data[y]['family']
        for label in ('coverage','miss','gated_coverage','gated_actual','false_open','first','region_miss','tiny_open'):
            close(float(data[x][label])-float(data[y][label]),r['delta' if label=='coverage' else label])
        for field in ('a2','real','without_vial'):
            close(parts[x][field]-parts[y][field],r[field])
        f = bool(r['ci_low']) and float(r['ci_low'])>0 and r['status']=='eligible' and int(r['change_groups'])>=5
        f = f and min(float(r[h]) for h in ('a2','real','without_vial'))>LIMIT and float(r['miss'])<=LIMIT
        g = f and float(r['gated_coverage'])>LIMIT and float(r['gated_actual'])<=LIMIT and float(r['false_open'])<=.02+LIMIT
        assert f==flag(r['fixed_support']) and g==flag(r['gated_support']),k
        t = trans[k]
        for prefix in ('','gated_'):
            assert sum(int(t[prefix+col]) for col in ('gains','losses','retained','missed_both'))==784
        assert sum(int(t[col]) for col in ('different_windows','same_order','swapped'))==388
        for metric in ('auc','top01'):
            assert sum(int(t[metric+'_'+s]) for s in ('up','same','down'))==784
    return contrasts


def decisions(data,root,pairs,focus,timing):
    best = keyed(rows(root/'strongest.csv'))
    final = keyed(rows(root/'decision.csv'))
    assert set(best)=={k for k,r in data.items() if r['role']=='method'}
    assert set(final)=={(a,m) for m in focus for a in ARMS}
    for (a,m),r in best.items():
        pool = [k for k,v in data.items() if k[0]==a and v['family']==r['family'] and v['role']=='control'
                and not (root.name=='redistribution' and k[1]=='FLapEnergy')]
        c = min(pool,key=lambda k:(-float(data[k]['coverage']),float(data[k]['miss']),
                                   float(timing[k]['p50_ms']),k[1]))[1]
        assert c==r['control']
        for metric in ('fixed','gated'):
            key = metric+'_support'
            assert r[key]==pairs[a,m,c][key]
            if (a,m) in final:
                out = final[a,m]
                assert out['control']==c and out[key]==r[key]
                specified = [p for (arm,method,_),p in pairs.items() if (a,m)==(arm,method) and flag(p['focal'])]
                assert len(specified)==focus[m]==int(out['n_controls'])
                assert flag(out[metric+'_all'])==all(flag(p[key]) for p in specified)
                assert flag(out[metric+'_passed'])==(flag(out[metric+'_all']) and flag(r[key]))
    return sum(flag(r['fixed_passed']) for r in final.values())


def readout(data,root):
    counter = defaultdict(int)
    for r in rows(root/'readout-total.csv'):
        assert r['status'] in ('covered','tied','strict','unreachable')
        assert 0<=int(r['high_recall'])<=int(r['domains'])
        counter[r['arm'],r['method']] += int(r['domains'])
    assert counter.keys()==data.keys() and set(counter.values())=={784}
    moves = keyed(rows(root/'readout-moves.csv'),(*KEY,'rule'))
    assert set(moves)=={(*k,t) for k in data for t in ('joint','alternate')}
    for r in moves.values():
        assert sum(int(r[k]) for k in ('gained','lost','kept','missed_both'))==784
        assert int(r['changed'])<=926 and int(r['tiny_changed'])<=388
    effects = keyed(rows(root/'readout-effects.csv'),(*KEY,'rule','metric'))
    assert set(effects)=={(*k,m) for k in moves for m in ('coverage','miss','gated_coverage')}
    for (a,m,_,field),r in effects.items():
        assert r['control']=='greedy' and int(r['paired_groups'])==212
        close(r['opponent_mean'],data[a,m][field])
        pairing(r)


def check_history(root):
    audit = list(rows(root/'all-controls.csv'))
    assert len(keyed(audit,('category','arm','method')))==308
    assert sum(int(x['n']) for x in audit)==40744
    for x in audit:
        for name in ('ap','threshold'):
            a,b = float(x[name+'_39']),float(x[name+'_41'])
            close(a-b,x[name+'_delta'])
            assert abs(a-b)<=1.e-6+1.e-5*abs(a)
        assert int(x['switched_if_historical_cut'])==0
    b = read(root/'backend.json')
    assert b['status']=='passed' and all(b[a]['passed'] for a in ARMS)
    for a in ARMS:
        n = 926 if a=='M' else 4
        assert b[a]['queries']==n
        for m in ('Q01','Q11'):
            assert b[a][m]['same_both']==n and b[a][m]['queries']['outside']==0
    ap = b['fabric_ap']
    assert ap['cpu']['pixels']==782106624 and ap['cpu']['positive']==5647380 and ap['abs_error']<=1.e-12


def published(study):
    root = RESULTS/study
    item = read(root/'evidence.json')
    assert item['study']==study and item['status']=='passed' and item['development_only']
    assert item['model'] is None and item['split']=='P2b dev' and item['host']=='gpu39'
    for name,fp in item['published'].items():
        check(root,name,fp)
    for name,fp in read(root/'sources.json').items():
        check(HERE,name,fp)
    return root,item


def verify(study):
    root,e = published(study)
    n,controls,packets,pairs,focus = STUDIES[study]
    assert e['methods']==n and e['controls']==controls and e['diagnostic_pairs']==pairs*4
    assert e['responses']['panels']==28*n and e['responses']['packets']==28*packets
    assert e['bootstrap']['rows']==pairs*4*14 and e['bootstrap']['max_error']<3.e-12
    for k,v in dict(queries=926,calibration_scores=234,window_pairs=926*3,ranked_images=388,ranked_regions=784).items():
        assert e['responses'][k]==v*4*n
    hard = e['hardware']
    assert hard['disk']['disk_min']>=30*2**30 and max(hard['query_bytes'],hard['ap_bytes'])<11*2**30
    assert hard['gpu_hours']>0 and e['timing']['records']==104*4*4*n
    assert e['timing']['exact_calls']==e['timing']['records']+28*n
    memory = list(rows(root/'memory.csv'))
    assert len(memory)==28*packets and all(r['query_gpu']!=r['pixel_gpu'] for r in memory)
    for field in ('query_bytes','ap_bytes'):
        assert max(int(r[field]) for r in memory)==hard[field]
    allrows = keyed(rows(root/'main.csv'))
    data = {k:r for k,r in allrows.items() if r['role']!='geometry'}
    assert len(data)==4*n and len(allrows)==len(data)+12
    assert all({a for a,m in data if m==name}==set(ARMS) for name in {m for _,m in data})
    timing = keyed(rows(root/'timing.csv'))
    ranks = keyed(r for r in rows(root/'ranking_macro.csv') if r['db']=='equal-db')
    assert timing.keys()==ranks.keys()==data.keys()
    devices = {}
    for (a,m),r in data.items():
        assert tuple(int(r[k]) for k in ('images_available','tiny_images_scored',
            'tiny_groups_scored','tiny_regions_scored'))==(926,388,212,784)
        t = timing[a,m]
        assert int(t['samples'])==104 and int(t['calls'])==416 and 0<float(t['p50_ms'])<=float(t['p95_ms'])
        assert devices.setdefault((a,r['family']),t['gpu'])==t['gpu']
        b = ranks[a,m]
        assert [int(b[k]) for k in ('images','groups','regions')]==[388,212,784]
        close(float(b['win'])+float(b['tie'])/2,b['auc'])
        assert all(0<=float(z)<=1 for z in [b['auc'],b['top01'],r['ap'],r['coverage'],r['miss']])
    parts = equivalence(data,root)
    contrasts = verify_pairs(data,parts,root,pairs)
    passed = decisions(data,root,contrasts,focus,timing)
    rec = read(RESULTS/'runs'/(e['run']+'.json'))
    assert rec['config_hash']==e['protocol'] and rec['git_commit']==BASELINE
    assert rec['dataset_revision']['manifest']==INPUT and rec['status']=='passed'
    assert rec['acceptance']['p3_used'] is False and rec['acceptance']['contrasts']==4*pairs
    assert rec['acceptance']['evidence_sha256']==sha256((root/'evidence.json').read_bytes()).hexdigest()
    for name,fp in rec['authored_source_sha256'].items():
        check(REPO,name,fp)
    for metric in rec['metrics']:
        a,m = metric['arm'].split('/')
        assert metric['split']=='P2b-dev' and m in focus
        close(data[a,m][metric['name']],metric['value'])
    assert len(rec['metrics'])==len(focus)*4*5
    if study=='redistribution':
        check_history(root)
        readout(data,root)
        assert e['readout']['regions']==784*4*n and e['readout']['pairs']==6*4*n
    else:
        prior,old = published('redistribution')
        assert e['parent_id']==old['run'] and rec['parent_run_ids']==[old['run']]
        base = keyed(r for r in rows(prior/'main.csv') if r['role']!='geometry')
        shared = data.keys()&base.keys()
        assert len(shared)==4*24 and e['replay']['identical_maps']==len(shared)*926
        assert e['replay']['identical_calibration']==len(shared)*234 and e['replay']['ap_max']<=1e-12
        assert e['replay']['query_indices']==4*926
        for key in shared:
            for metric in ('coverage','miss','gated_coverage','ap','false_open'):
                close(data[key][metric],base[key][metric])
        cross = keyed(rows(root/'tables/prior_comparisons.csv.gz'),PAIR)
        tails = keyed(rows(root/'tables/prior_paired.csv.gz'),(*PAIR,'metric'))
        assert e['prior']['score']==old['receipts']['scored/score.json']
        prior_parts = equivalence(base,prior)
        assert len(cross)==e['prior']['pairs']==64 and len(tails)==e['prior']['rows']==320
        assert e['prior']['max_error']<3.e-12
        assert set(cross)=={(a,m,c) for a in ARMS for m in ('K16Bis','K16NearScale')
                            for arm,c in base if a==arm and c.startswith('K16x')}
        for (a,m,c),v in cross.items():
            for field in ('coverage','miss','gated_coverage','gated_actual','false_open'):
                item = tails[a,m,c,field]
                pairing(item)
                close(item['candidate_mean'],data[a,m][field])
                close(item['opponent_mean'],base[a,c][field])
                close(v['delta' if field=='coverage' else field],item['delta'])
            for d in ('a2','real','without_vial'):
                close(v[d],parts[a,m][d]-prior_parts[a,c][d])
            test = (v['status']=='eligible' and float(v['ci_low'])>0 and int(v['change_groups'])>=5
                    and min(float(v[h]) for h in ('a2','real','without_vial'))>LIMIT and float(v['miss'])<=LIMIT)
            assert flag(v['fixed_support'])==test
            gated = (test and float(v['gated_coverage'])>LIMIT and float(v['gated_actual'])<=LIMIT
                     and float(v['false_open'])<=.02+LIMIT)
            assert flag(v['gated_support'])==gated
    print('Verified',study,e['run'],len(data),'methods x scales,',len(contrasts),'comparisons,',
          passed,'of',len(focus)*4,'pass all fixed-window checks.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without Python optimization flags')
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('study',nargs='*')
    for name in cli.parse_args().study or STUDIES:
        verify(name)
