"""Audit the score-only tie sensitivity and whole-image caps from aggregate CSVs."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from redistribution.recheck import (ARMS,BASELINE,INPUT,LIMIT,KEY,PAIR,REPO,RESULTS,check,close,
                                    flag,keyed,pairing,published,read,rows,sha256)


def estimate(r,p):
    for k in ('status','change_groups'):
        assert r[k]==p[k]
    for k in ('ci_low','ci_high'):
        if p[k]:
            close(r[k],p[k])
        else:
            assert not r[k]


def audit():
    folder = RESULTS/'ties'
    e = read(folder/'evidence.json')
    assert e['study']=='ties' and e['status']=='passed' and e['development_only'] and e['gpu_hours']==0
    assert e['kind']=='score-only' and e['disk']['disk_min']>=30*2**30
    for k,h in e['published'].items():
        check(folder,k,h)
    for k,h in read(folder/'sources.json').items():
        check(REPO,k,h)
    record = read(RESULTS/'runs'/(e['run']+'.json'))
    assert record['config_hash']==e['protocol'] and record['git_commit']==BASELINE and record['status']=='passed'
    assert record['acceptance']['p3_used'] is False and record['dataset_revision']['manifest']==INPUT
    assert record['acceptance']['evidence_sha256']==sha256((folder/'evidence.json').read_bytes()).hexdigest()
    for k,h in record['authored_source_sha256'].items():
        check(REPO,k,h)
    ids,controls,before = [],{},{}
    for name in ('redistribution','harmonics'):
        loc,item = published(name)
        parent = e['parents'][name]
        assert item['protocol']==parent['protocol'] and item['run']==parent['run']
        check(loc,'evidence.json',parent['evidence'])
        check(RESULTS/'runs',parent['run']+'.json',parent['registered'])
        ids.append(item['run'])
        for k,r in keyed(rows(loc/'main.csv')).items():
            if r['role']!='geometry':
                controls.setdefault(k,r)
        before.update(keyed(rows(loc/'decision.csv')))
    agg = RESULTS/'aggregation'
    r = e['parents']['aggregation']
    appended = read(check(agg,'evidence.json',r['evidence']))
    check(RESULTS/'runs',r['run']+'.json',r['registered'])
    assert r['run']==appended['run'] and appended['parent']==ids[0] and r['protocol']==appended['protocol']
    assert record['parent_run_ids']==ids+[r['run']] and record['kind']=='score-only'
    b,s,t = (e['stages'][k] for k in ('blind','scored','tables'))
    assert b['maps']==s['images']==926*200 and s['replayed']==784*200 and s['prior_replayed']==784*128
    assert t['bootstrap_error']<3.e-12 and t['draws']==2000 and b['cells']==1400
    data = keyed(rows(folder/'main.csv'))
    assert set(data)==set(controls)=={(a,m) for a in ARMS for m in e['methods']} and len(data)==200
    classes = defaultdict(dict)
    for line in rows(folder/'tables/classes.csv.gz'):
        block = classes[line['arm'],line['method']]
        assert line['category'] not in block
        block[line['category']] = line
    assert set(classes)==set(data)
    def avg(k,v,db=None,omit=None):
        recs = classes[k]
        def one(d):
            return mean(float(x[v]) for c,x in recs.items() if x['db']==d and c!=omit)
        return one(db) if db else mean(one(x) for x in ('a2','real'))
    for k,r in data.items():
        assert len(classes[k])==7
        for v in ('coverage','miss','gated_coverage'):
            close(controls[k][v],r[v])
        for v in ('coverage','miss','expected','miss_expected','gated_coverage','gated_expected','alternate',
                  'lo','hi','miss_lo','miss_hi','cap','joint','joint_lo','joint_hi'):
            close(avg(k,v),r[v])
        for prefix,n in [('',926),('tiny_',388)]:
            assert sum(int(r[prefix+x]) for x in ('same','swapped','different'))==n
            assert int(r[prefix+'different'])<=int(r[prefix+'multiple'])<=int(r[prefix+'tied'])<=n
        assert int(r['coverage_varies'])<=int(r['tiny_multiple'])
        assert int(r['joint_varies'])<=int(r['tiny_joint_multiple'])
        raw = ('geometry_gap','objective_gap','ordering_gap','joint_domains')
        assert sum(int(r[x]) for x in raw)==int(r['domains'])==784
        for v in (*raw,'domains','gained','lost'):
            assert sum(int(q[v]) for q in classes[k].values())==int(r[v])
        for names in [('lo','coverage','hi'),('lo','expected','hi'),('miss_lo','miss_expected','miss_hi'),
                      ('joint_lo','joint','joint_hi','cap')]:
            x = [float(r[q]) for q in names]
            assert x==sorted(x)
    assert len({r['geometry_gap'] for r in data.values()})==1
    for metric in record['metrics']:
        a,m = metric['arm'].split('/')
        close(metric['value'],data[a,m][metric['name']])
    assert len(record['metrics'])==84
    tests = keyed(rows(folder/'contrasts.csv'),PAIR)
    details = keyed(rows(folder/'tables/paired.csv.gz'),(*PAIR,'metric'))
    assert len(tests)==len(e['contrasts']) and len(details)==3*len(tests)
    assert set((a,m,c,r['part']) for (a,m,c),r in tests.items())==set(map(tuple,e['contrasts']))
    kinds = Counter(r['part'] for r in tests.values())
    assert kinds['specified']==200 and kinds['prior']==64 and kinds['diagnostic']==8
    for k,r in tests.items():
        a,m,c = k
        x,y = (a,m),(a,c)
        for v in ('expected','miss_expected','gated_expected'):
            p = details[(*k,v)]
            pairing(p)
            assert int(p['paired_images'])==388 and int(p['paired_groups'])==212
            close(p['candidate_mean'],data[x][v])
            close(p['opponent_mean'],data[y][v])
            close(p['delta'],r['delta' if v=='expected' else v])
        estimate(r,details[(*k,'expected')])
        for v,f1,f2 in [('observed','coverage','coverage'),('alternate','alternate','alternate'),
                        ('outer_low','lo','hi'),('outer_high','hi','lo')]:
            close(float(data[x][f1])-float(data[y][f2]),r[v])
        for db in ('a2','real'):
            close(avg(x,'expected',db)-avg(y,'expected',db),r[db])
        for drop in ('fabric','sheet_metal','vial'):
            close(avg(x,'expected',omit=drop)-avg(y,'expected',omit=drop),r['without_'+drop])
        if r['part']=='diagnostic':
            continue
        fixed = r['status']=='eligible' and float(r['ci_low'])>0 and int(r['change_groups'])>=5
        fixed = fixed and min(float(r[h]) for h in ('a2','real','without_vial'))>LIMIT and float(r['miss_expected'])<=LIMIT
        gated = fixed and float(r['gated_expected'])>LIMIT and float(r['gated_actual'])<=LIMIT and float(r['false_open'])<=.02+LIMIT
        assert flag(r['fixed_expected'])==fixed and flag(r['gated_expected_pass'])==gated
    out = keyed(rows(folder/'decision.csv'))
    assert set(out)==set(before) and len(out)==24
    for k,r in out.items():
        block = [q for p,q in tests.items() if p[:2]==k and q['part'] in ('specified','best')]
        assert len(block)==int(r['comparisons']) and r['opponent']==before[k]['control']
        for x,field in [('fixed','fixed_expected'),('gated','gated_expected_pass')]:
            assert r[x+'_before']==before[k][x+'_passed']
            assert flag(r[x+'_expected'])==all(flag(q[field]) for q in block)
    for x in ('fixed','gated'):
        assert sum(r[x+'_before']!=r[x+'_expected'] for r in out.values())==t[x+'_changed']
    assert b['peak_maps']==s['peak_images']==16*926 and s['peak_replayed']==16*784 and t['peak_error']<3.e-12
    appendix(folder,e,agg,appended)
    print('Verified ties',e['run'],len(data),'panels,',len(tests),'paired comparisons,',len(details),'endpoints')


def appendix(folder,e,agg,source):
    pins = read(check(agg,'sources.json',source['published']['sources.json']))
    code = read(folder/'sources.json')
    for name in ('aggregation/__init__.py','aggregation/grids.py','aggregation/peaks.py',
                 'aggregation/axes.py','aggregation/score.py','additional/export.py'):
        path = (RESULTS.parent/name).relative_to(REPO).as_posix()
        assert pins[path]==code[path]
    orig = keyed(rows(check(agg,'contrasts.csv',source['published']['contrasts.csv'])),
                 ('arm','method','rule','control'))
    prior = keyed(rows(check(agg,'main.csv',source['published']['main.csv'])),(*KEY,'rule'))
    main = keyed(rows(folder/'main.csv'))
    base = keyed(rows(folder/'peak.csv'))
    levels = keyed(rows(folder/'peak_classes.csv'),(*KEY,'category'))
    tests = keyed(rows(folder/'peak_effects.csv'),PAIR)
    detail = keyed(rows(folder/'peak_paired.csv'),(*PAIR,'metric'))
    assert len(base)==24 and len(levels)==168 and len(tests)==16 and len(detail)==48
    fixed = {(a,m+'_Peak',c) for a in ARMS for m in ('Q01','Q11') for c in (m,m+'_Mean')}
    assert set(tests)==fixed and len(e['peak'])==len(fixed)
    assert {tuple(x) for x in e['peak']}=={(*k,'peak') for k in fixed}
    assert set(base)=={(a,x) for a,m,c in fixed for x in (m,c)}
    for (a,m),r in base.items():
        detector,_,rule = m.partition('_')
        old = prior[a,detector,(rule or 'Raw')+'_G']
        for k in ('coverage','miss','gated_coverage'):
            close(r[k],old[k])
        close(r['tiny_tied'],old['tiny_ties'])
        if not rule:
            assert r==main[a,m]
        labels = [v for (arm,x,_),v in levels.items() if (arm,x)==(a,m)]
        assert Counter(v['db'] for v in labels)=={'a2':4,'real':3}
        for key in ('expected','miss_expected','gated_expected','lo','hi'):
            close(r[key],mean(mean(float(q[key]) for q in labels if q['db']==db) for db in ('a2','real')))
    for (a,m,c),r in tests.items():
        detector = m.split('_')[0]
        old = orig[a,detector,'Peak_G','Raw_G' if c==detector else 'Mean_G']
        close(r['observed'],old['delta'])
        assert r['fixed_before']==old['fixed_support'] and r['gated_before']==old['gated_support']
        for k in ('unique_gain','unique_loss'):
            close(r[k],old[k])
        close(float(base[a,m]['lo'])-float(base[a,c]['hi']),r['outer_low'])
        close(float(base[a,m]['hi'])-float(base[a,c]['lo']),r['outer_high'])
        estimate(r,detail[a,m,c,'expected'])
        for metric in ('expected','miss_expected','gated_expected'):
            d = detail[a,m,c,metric]
            pairing(d)
            assert int(d['paired_images'])==388 and int(d['paired_groups'])==212
            close(d['candidate_mean'],base[a,m][metric])
            close(d['opponent_mean'],base[a,c][metric])
            close(float(base[a,m][metric])-float(base[a,c][metric]),d['delta'])
            close(d['delta'],r['delta' if metric=='expected' else metric])
        def db(what,omit=''):
            return mean(float(v['expected'])-float(levels[a,c,label]['expected'])
                for (arm,x,label),v in levels.items() if (arm,x,v['db'])==(a,m,what) and label!=omit)
        for name in ('a2','real'):
            close(db(name),r[name])
        for k in ('fabric','vial'):
            close((db('a2',k)+db('real'))/2,r['without_'+k])
        test = r['status']=='eligible' and float(r['ci_low'])>0 and int(r['change_groups'])>=5
        test = test and min(float(r[k]) for k in ('a2','real','without_vial','without_fabric'))>LIMIT
        test = test and float(r['miss_expected'])<=LIMIT and int(r['unique_gain'])>int(r['unique_loss'])
        assert test==flag(r['fixed_expected'])
        assert (test and float(r['gated_expected'])>LIMIT)==flag(r['gated_expected_pass'])
    print('Verified R peak sensitivity',len(tests),'paired comparisons,',len(detail),'endpoints')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    audit()
