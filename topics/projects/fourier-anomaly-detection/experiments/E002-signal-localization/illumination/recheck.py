"""Verify released A2 matched-light summaries using only the Python standard library."""
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from redistribution.recheck import (ARMS,BASELINE,INPUT,KEY,LIMIT,REPO,RESULTS,check,close,
                                    keyed,published,read,rows,sha256)

SCENES = {'fabric':(11,14),'rice':(7,12),'sheet_metal':(4,8),'vial':(5,1)}
LEVELS = ('shift_1','shift_2','shift_3','underexposed','overexposed')
METRICS = ('normal_open','tiny_open','coverage','miss','gated','expected','gated_expected')
PARTS = ('gate','position','gate_expected','position_expected')
METHODS = {'redistribution':('Q01','Q11','DPhaseLow','DLapLow','K16xCross','K16xRaw','K16Near'),
           'harmonics':('Harmonic','K16Bis','K16NearScale')}
PANEL = (*KEY,'category')


def provenance():
    folder = RESULTS/'illumination'
    e = read(folder/'evidence.json')
    assert e['study']=='illumination' and e['kind']=='score-only' and e['status']=='passed'
    assert e['development_only'] and e['gpu_hours']==0 and e['disk']['disk_min']>=30*2**30
    assert {k:tuple(v) for k,v in e['methods'].items()}==METHODS
    for name,h in e['published'].items():
        check(folder,name,h)
    for name,h in read(folder/'sources.json').items():
        check(REPO,name,h)
    a,b,c = (e['stages'][k] for k in ('blind','scored','tables'))
    assert a['cells']==160 and a['calibrated']==5520 and a['images']==b['replayed']==21680
    assert b['used']==15120 and b['tiny']==211 and b['normal']==167 and b['groups']==62
    assert c['draws']==2000 and c['bootstrap_error']<3.e-12
    assert c['rows']==dict(contrasts=840,classes=160,main=40,decision=280)
    reg = read(RESULTS/'runs'/(e['run']+'.json'))
    assert reg['git_commit']==BASELINE and reg['run_id']==e['run'] and reg['config_hash']==e['protocol']
    assert reg['dataset_revision']['manifest']==INPUT and not reg['acceptance']['p3_used']
    assert e['inputs']==reg['acceptance']['inputs']==c['inputs']
    assert set(e['inputs'])=={'score','threshold','coverage','expected'}
    assert reg['acceptance']['evidence_sha256']==sha256((folder/'evidence.json').read_bytes()).hexdigest()
    for path,fp in reg['authored_source_sha256'].items():
        check(REPO,path,fp)
    assert reg['status']=='passed' and reg['kind']=='score-only' and reg['gpu_hours']==0
    ids = []
    for name in (*METHODS,'ties'):
        p = e['parents'][name]
        source = read(check(RESULTS/name,'evidence.json',p['evidence']))
        check(RESULTS/'runs',p['run']+'.json',p['registered'])
        assert p['run']==source['run'] and p['protocol']==source['protocol']
        assert source['development_only'] and source['status']=='passed'
        ids.append(p['run'])
        if name in METHODS:
            published(name)
        else:
            check(RESULTS/name,'tables/classes.csv.gz',source['published']['tables/classes.csv.gz'])
    assert ids==reg['parent_run_ids']
    return folder,e,reg


def counter(q,src):
    a,m,c,level = [q[k] for k in (*PANEL,'light')]
    for name,n in zip(('normal','tiny'),SCENES[c]):
        def val(k):
            v = int(q[name+'_'+k])
            assert 0<=v<=n
            return v
        assert n==val('n')==sum(val(k) for k in ('00','01','10','11'))==sum(val(k) for k in ('up','same','down'))
        assert val('up')>=val('01') and val('down')>=val('10')
        close((val('10')+val('11'))/n,q[name+'_open_base'])
        close((val('01')+val('11'))/n,q[name+'_open_other'])
    normal,tiny = SCENES[c]
    assert int(q['pairs'])==normal*tiny
    for light,s in [('standard','base'),(level,'other')]:
        w,t = int(q['win_'+s]),int(q['tie_'+s])
        assert min(w,t)>=0 and w+t<=normal*tiny
        close((w+t/2)/(normal*tiny),q['auc_'+s])
        old = src[a,m,c,light]
        assert int(old['normal_images'])==normal and int(old['tiny_images'])==tiny
        for name,key in [('normal_open','false_open'),('coverage','tiny_coverage'),('miss','tiny_miss')]:
            close(q[name+'_'+s],old[key])
        for v in METRICS:
            assert 0<=float(q[v+'_'+s])<=1
        for key,ref in [('gated','coverage'),('gated_expected','expected')]:
            assert float(q[key+'_'+s])<=min(float(q[ref+'_'+s]),float(q['tiny_open_'+s]))+LIMIT
    for suff in ('','_expected'):
        metric = 'gated'+suff
        close(float(q[metric+'_other'])-float(q[metric+'_base']),q[metric+'_delta'])
        close(float(q['gate'+suff])+float(q['position'+suff]),q[metric+'_delta'])


def audit():
    folder,e,reg = provenance()
    orig,thresholds,old = {},{},{}
    for study,group in METHODS.items():
        for key,table,cols in [('light',old,(*PANEL,'light')),('thresholds',thresholds,PANEL),('class_metrics',orig,PANEL)]:
            table.update(keyed((r for r in rows(RESULTS/study/('tables/'+key+'.csv.gz'))
                if r['category'] in SCENES and r['method'] in group
                and float(r.get('area',10))==10 and float(r.get('hot',1))==1),cols))
    ties = keyed(rows(RESULTS/'ties/tables/classes.csv.gz'),PANEL)
    main = keyed(rows(folder/'main.csv'))
    cls = keyed(rows(folder/'tables/classes.csv.gz'),PANEL)
    items = keyed(rows(folder/'contrasts.csv'),(*PANEL,'light'))
    decisions = keyed(rows(folder/'decision.csv'),(*KEY,'metric'))
    assert (len(items),len(cls),len(main),len(decisions))==(840,160,40,280)
    assert set(main)==set(product(ARMS,sum(METHODS.values(),())))
    for k,r in cls.items():
        a,m,c = k
        block = [items[(*k,label)] for label in LEVELS+(('shift_4',) if c=='vial' else ())]
        for q in block:
            counter(q,old)
            close(q['threshold'],thresholds[k]['threshold'])
            for kind in ('normal','tiny'):
                key = kind+'_margin_'
                assert all(isfinite(float(q[key+tag])) for tag in ('base','other'))
                close(q[key+'base'],block[0][key+'base'])
                assert q['win_base']==block[0]['win_base'] and q['tie_base']==block[0]['tie_base']
        for v in (*METRICS,'auc'):
            x,y = (mean(float(q[v+'_'+tag]) for q in block) for tag in ('base','other'))
            close(x,r[v+'_base'])
            close(y,r[v+'_other'])
            close(y-x,r[v+'_delta'])
            for q in block:
                close(x,q[v+'_base'])
            if v=='auc':
                continue
            field = dict(normal_open='false_open',gated='gated_coverage').get(v,v)
            origin = (ties if 'expected' in v else orig)[k]
            close((x+y*len(block))/(1+len(block)),origin[field])
        for term in PARTS:
            close(mean(float(q[term]) for q in block),r[term])
    n = 0
    for k,r in main.items():
        for name in r:
            if name not in KEY:
                close(mean(float(cls[(*k,c)][name]) for c in SCENES),r[name])
        for v in METRICS:
            row = decisions[(*k,v)]
            diff = {c:float(cls[(*k,c)][v+'_delta']) for c in SCENES}
            close(mean(diff.values()),row['delta'])
            for drop in ('fabric','vial'):
                close(mean(x for c,x in diff.items() if c!=drop),row['without_'+drop])
            assert sum(x>LIMIT for x in diff.values())==int(row['classes_up'])
            assert sum(x<-LIMIT for x in diff.values())==int(row['classes_down'])
            assert sum(abs(x)<=LIMIT for x in diff.values())==int(row['classes_same'])
            assert int(row['bootstrap_valid'])==2000 and float(row['bootstrap_error'])<3.e-12
            assert int(row['groups'])==(27 if v=='normal_open' else 35)
            assert 0<=int(row['change_groups'])<=int(row['groups'])
            if row['status']=='eligible':
                n += 1
                assert int(row['change_groups'])>=5 and float(row['ci_low'])<float(row['ci_high'])
            else:
                assert row['status']==('too-few-change-groups' if int(row['change_groups'])<5 else 'degenerate-bootstrap')
                assert not row['ci_low'] and not row['ci_high']
    assert n==e['stages']['tables']['eligible'] and len(reg['metrics'])==48
    for value in reg['metrics']:
        close(value['value'],main[tuple(value['arm'].split('/'))][value['name']])
    print('Verified illumination',e['run'],len(items),'condition pairs,',n,'estimable scene intervals')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    audit()
