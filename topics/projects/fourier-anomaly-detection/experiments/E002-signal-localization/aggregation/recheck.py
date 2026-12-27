"""Validate the published secondary diagnostics without accessing predictions or a GPU."""
from collections import Counter, defaultdict
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from redistribution.recheck import (BASELINE,INPUT,REPO,RESULTS,check,close,flag,keyed,
                                    pairing,published,read,rows,sha256)


def audit():
    root = RESULTS/'aggregation'
    src = read(root/'evidence.json')
    assert src['gpu_hours']==0 and src['development_only'] and src['status']=='passed'
    assert src['kind']=='score-only' and src['disk']['disk_min']>=30*2**30
    for key,fp in src['published'].items():
        check(root,key,fp)
    for key,fp in read(root/'sources.json').items():
        check(REPO,key,fp)
    parent,baseline = published('redistribution')
    check(parent,'evidence.json',src['parent_evidence'])
    assert src['parent']==baseline['run'] and src['parent_protocol']==baseline['protocol']
    run = read(RESULTS/'runs'/(src['run']+'.json'))
    assert run['status']=='passed' and run['gpu_hours']==0 and run['git_commit']==BASELINE
    assert run['config_hash']==src['protocol'] and run['run_id']==src['run']
    assert run['acceptance']['evidence_sha256']==sha256((root/'evidence.json').read_bytes()).hexdigest()
    assert run['acceptance']['p3_used'] is False and run['dataset_revision']['manifest']==INPUT
    assert run['parent_run_ids']==[src['parent']] and run['kind']=='score-only'
    for key,fp in run['authored_source_sha256'].items():
        check(REPO,key,fp)
    meta = src['stages']
    assert meta['blind']['raw']==926*32 and meta['blind']['ordered_pairs']==926*32*14
    assert meta['scored']['scored_pairs']==784*32*14 and meta['tables']['bootstrap_error']<3.e-12
    assert len(src['methods'])==8 and len(src['rules'])==len(src['contrasts'])==14
    main = keyed(rows(root/'main.csv'),('arm','method','rule'))
    data = keyed(rows(parent/'main.csv'))
    joint = keyed((r for r in rows(parent/'readout-effects.csv') if r['rule']=='joint'),('arm','method','metric'))
    assert len(main)==32*14
    for (a,m,r),v in main.items():
        assert a in 'LMHN' and m in src['methods'] and r in src['rules']
        assert 0<=int(v['recovered'])<=int(v['strict_high'])<=int(v['high'])<=784
        assert int(v['covered'])==int(main[a,m,'Raw_J']['covered'])+int(v['gained_original'])-int(v['lost_original'])
        if r=='Raw_J':
            assert int(v['recovered'])==0
        for col in ('coverage','miss','gated_coverage'):
            assert 0<=float(v[col])<=1
            if r=='Raw_G':
                close(v[col],data[a,m][col])
            if r=='Raw_J':
                close(v[col],joint[a,m,col]['candidate_mean'])
    assert len(run['metrics'])==48
    for v in run['metrics']:
        assert v['split']=='P2b-dev'
        close(v['value'],main[tuple(v['arm'].split('/'))][v['name']])
    classes = keyed(rows(root/'tables/classes.csv.gz'),('arm','method','rule','db','category'))
    assert len(classes)==len(main)*7
    cls = defaultdict(list)
    for (a,m,r,db,c),v in classes.items():
        cls[a,m,r,db].append((c,float(v['coverage'])))
    def mean(key,db,exclude=''):
        full = cls[(*key,db)]
        assert len(full)==(3 if db=='real' else 4)
        values = [z for k,z in full if k!=exclude]
        return sum(values)/len(values)
    counts = Counter()
    checks = keyed(rows(root/'contrasts.csv'),('arm','method','rule','control'))
    paired = keyed(rows(root/'tables/paired.csv.gz'),('arm','method','rule','control','metric'))
    assert len(paired)==4*len(checks)==32*14*4
    passing = defaultdict(list)
    for key,v in checks.items():
        a,m,r,c = key
        assert [r,c] in src['contrasts']
        x,y = (a,m,r),(a,m,c)
        for metric in ('coverage','miss','gated_coverage','first'):
            row = paired[(*key,metric)]
            pairing(row)
            assert int(row['paired_groups'])==212 and int(row['paired_images'])==388
            close(main[x][metric],row['candidate_mean'])
            close(main[y][metric],row['opponent_mean'])
            close(v['delta' if metric=='coverage' else metric],row['delta'])
        for db in ('real','a2'):
            close(v[db],mean(x,db)-mean(y,db))
        for omit in ('vial','fabric'):
            close(v['without_'+omit],(float(v['real'])+mean(x,'a2',omit)-mean(y,'a2',omit))/2)
        assert sum(int(v[k]) for k in ('gain','loss','both','neither'))==784
        assert int(v['gain'])-int(v['loss'])==int(main[x]['covered'])-int(main[y]['covered'])
        test = bool(v['ci_low']) and float(v['ci_low'])>0 and int(v['change_groups'])>=5 and v['status']=='eligible'
        test = test and min(float(v[k]) for k in ('real','a2','without_vial','without_fabric'))>1.e-12
        test = test and float(v['miss'])<=1.e-12 and int(v['unique_gain'])>int(v['unique_loss'])
        assert flag(v['fixed_support'])==test
        assert flag(v['gated_support'])==(test and float(v['gated_coverage'])>1.e-12)
        passing[x].append(v)
    decisions = keyed(rows(root/'decision.csv'),('arm','method','rule'))
    assert len(decisions)==128 and decisions.keys()==passing.keys()
    for k,r in decisions.items():
        assert len(passing[k])==int(r['n_controls'])
        for m in ('fixed','gated'):
            ok = all(flag(x[m+'_support']) for x in passing[k])
            assert flag(r[m+'_all'])==ok
        assert flag(r['primary'])==(k[1]=='Q11' and k[2].endswith('_J'))
        if flag(r['primary']):
            counts[flag(r['fixed_all'])]+=1
    assert sum(counts.values())==8 and counts[True]==meta['tables']['passed']
    print('Verified aggregation',src['run'],len(main),'panels,',len(paired),'paired endpoints,',
          counts[True],'of 8 pass all fixed-window checks.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without optimization flags')
    audit()
