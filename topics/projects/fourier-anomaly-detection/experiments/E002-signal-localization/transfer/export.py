"""Compact, deterministic releases for the registered transfer Run. No UID or group keys."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json

import pandas as pd

from redistribution.space import guard
from signalops.provenance import HERE, ROOT, digest, read, sha, checked, write
from . import stage, infer, sensitivity, products

DEST=HERE/'results/transfer'
ST=stage.ST
FOLDS=('A','B','C')
COMPRESS={'classes','paired','high_classes','strata','tie_classes','tie_comparisons','omission','interactions'}


def supplement():
    """Post-lock image audit only. Never changes a membership or a score."""
    base=ROOT/'screen_real'
    record=read(base/'summary.json')
    checked(HERE/'transfer/screen_real.py',record['code'])
    inputs=read(checked(base/'inputs.json',record['inputs']))
    checked(ROOT/'meta/cohort.json',inputs['cohort'])
    checked(ROOT/'overlap/scan.json',inputs['scan'])
    checked(HERE/'transfer/overlap.py',inputs['overlap'])
    for name,fp in inputs['files'].items():
        checked(base/name,fp)
    roster=read(ROOT/'private/roster.json')
    assert sum(inputs['rows'].values())==len(roster)
    with checked(base/'detail.csv',record['detail']).open() as f:
        details=list(csv.DictReader(f))
    assert len(details)==record['finalists']
    found=[]
    for d in details:
        a,b=[roster[d[k]] for k in ('uid_a','uid_b')]
        s=d['scope'].split('/')
        assert s[1]=='-'.join(sorted([a['fold'],b['fold']]))
        assert s[2]=='-'.join(sorted([a['role'],b['role']]))
        if d['loose']=='True':
            assert a['category']==b['category'] and a['group']!=b['group']
            found.append(dict(category=a['category'],scope=d['scope'],
                              normal=not(a['positive'] or b['positive']),
                              strict=d['strict']=='True',isolate=d['isolate']=='True'))
    cross=sum(v['pairs'] for k,v in record['counts'].items() if k.split('/')[1] in ('A-B','A-C','B-C'))
    assert sum(v['pairs'] for v in record['counts'].values())==record['pairs']
    assert record['matches']==dict(loose=len(found),strict=sum(x['strict'] for x in found),
                                   isolate=sum(x['isolate'] for x in found))
    return dict(pairs=record['pairs'],cross_fold=cross,hits=found,effective=inputs['effective'],
                exact=inputs['exact'],matches=record['matches'],finalists=record['finalists'])


def data_summary():
    c=read(ROOT/'meta/cohort.json')
    for name,fp in c['audit']['fingerprints'].items():
        checked(ROOT/name,fp)
    overlap=read(ROOT/'overlap/summary.json')
    screen=read(ROOT/'overlap/screen.json')
    real=read(ROOT/'real/summary.json')
    o=read(ROOT/'orientation/summary.json')
    assert sha(HERE/'transfer/orientation.py')==o['code']
    counts=read(ROOT/'overlap/check.json')
    assert sum(p['pairs'] for p in screen['pairs'].values())==counts['all_pairs']
    assert o['pairs']==screen['pairs']['MVTec-AD|MVTec-AD-2']['pairs']
    assert o['evaluated']==8*o['pairs']
    return dict(overlap={k:v for k,v in overlap.items() if k not in ('files','workers','code')},
                real={k:v for k,v in real.items() if k not in ('files','inputs')},
                pairs=screen['pairs'],controls=counts,active_real_followup=supplement(),
                orientations={k:o[k] for k in ['evaluated','pairs','unique_hits','orientations','minimum','margin']},
                cohort={k:v for k,v in c['audit'].items() if k!='fingerprints'},
                inputs=c['inputs'],historical=read(ROOT/'meta/past.json')['rows'])


def prepare_source(folds):
    """Preserve scientific files byte-for-byte. Check the A0 panel survived the A2 join."""
    tables=defaultdict(list)
    decisions={}
    receipts={}
    def register(target):
        path=str(target.relative_to(ROOT))
        receipts[path]=sha(target)
        return read(target)

    def collect(tag,key,file,fp):
        df=pd.read_csv(checked(file,fp),float_precision='round_trip')
        assert not set(df.columns).intersection(['uid','path','group','mask','key','image_id'])
        assert len(df) and 'fold' not in df
        tables[key].append(df.assign(fold=tag))

    a0=register(ST/'A0/decision.json')
    assert a0['code']==infer.code() and a0['rounds']==['A0']
    decisions['A0']={k:a0[k] for k in ['trigger_a1','trigger_a2','top01_above_shift',
                    'coverage_or_miss_deficits','negative_pairs','methods','rounds']}
    for name in folds:
        path=ST/name
        index=register(path/'decision.json')
        assert index['stage']==name and index['status']=='passed' and index['code']==infer.code()
        assert index['rounds']==infer.rounds(name)
        assert all(sha(ST/k/'score-accepted.json')==fp for k,fp in index['parents'].items())
        decisions[name]={k:v for k,v in index.items() if k in ('selected','screen','confirm','family','unused',
                             'rounds','methods','candidates')}
        for what in ['decision','tie-accepted','diagnostics-accepted']:
            rec=register(path/(what+'.json'))
            assert read(path/rec['attempt']/'verified.json')==rec
            if what!='decision':
                assert rec['decision']==sha(path/'decision.json')
            if what=='diagnostics-accepted':
                assert all(sha(HERE/'transfer'/f)==h for f,h in rec['code'].items())
                decisions[name]['replication']=rec['replication']
            if what=='tie-accepted':
                assert rec['code']==sensitivity.code()
            for filename,fp in rec['files'].items():
                source=checked(path/rec['attempt']/filename,fp)
                if filename.endswith('.csv'):
                    collect(name,source.stem,source,fp)
        timer=register(path/'timing-accepted.json')
        assert timer['status']=='passed' and timer['stage']==name
        for target,h in timer['files'].items():
            checked(path/target,h)
        assert timer['lock']==sha(path/'timing-lock.json') and timer['plan']==sha(path/'timing-plan.json')
        timer_lock=register(path/'timing-lock.json')
        assert digest(timer_lock)==timer['protocol'] and timer_lock['decision']==sha(path/'decision.json')
        for rel,fp in timer_lock['files'].items():
            checked(HERE.parent/rel,fp)
        assert timer_lock['methods']==index['methods']
        assert len(timer['receipts'])==timer['tasks']
        for key,fp in timer['receipts'].items():
            proof=read(checked(ROOT/'tasks'/key/'accepted.json',fp))
            assert proof['task']==key and proof['session']==timer['session']
            for filename,h in proof['files'].items():
                checked(ROOT/'tasks'/key/proof['attempt']/filename,h)
        collect(name,'timing',path/'timing.csv',timer['files']['timing.csv'])
        decisions[name]['timing']={k:timer[k] for k in ['tasks','records','exact_calls','first','warmups','groups']}
    for key in ('classes','means','paired','strata','transitions'):
        df=tables[key][0].drop(columns='fold')
        earlier=pd.read_csv(infer.table('A0',key),float_precision='round_trip')
        keep=df.method.isin(a0['methods'])
        if 'control' in df:
            keep &= df.control.isin(a0['methods'])
        keys=[k for k in ['db','category','arm','metric','attribute','level','method','control'] if k in df]
        def sorted_table(table):
            return table.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(sorted_table(df[keep]),sorted_table(earlier),
                                      check_exact=False,rtol=1e-13,atol=1e-14)
    merged={}
    for k,v in tables.items():
        assert all(z.columns.equals(v[0].columns) for z in v)
        tab=pd.concat(v,ignore_index=True)
        merged[k]=tab[['fold']+[n for n in tab.columns if n!='fold']]
    if 'C' in folds:
        primary=merged['paired'].loc[merged['paired'].formal].copy()
        assert set(primary.db)=={'main'} and set(primary.arm)=={'M'} and set(primary.fold)=={'C'}
        assert set(primary.metric)=={'coverage'} and len(primary)==len(decisions['C']['confirm'])
        merged['primary']=primary
        prereg=register(ROOT/'meta/products.json')
        assert prereg['A']==sha(ST/'A/decision.json') and prereg['B']==sha(ST/'B/lock.json')
        assert all(sha(HERE/'transfer'/k)==v for k,v in prereg['files'].items())
        assert prereg['time']<read(ST/'B/decision.json')['attempt'][:16]
        merged['products']=products.panel(merged['classes'])
    return merged,decisions,receipts


def equipment(names):
    rows=[]
    hardware=read(ROOT/'meta/hardware.json')
    assert hardware['env']==sha(ROOT/'meta/pip.freeze')
    for session in sorted((ROOT/'logs').glob('*-gpu39-*/start.json')):
        start=read(session)
        if start['stage'] not in names:
            continue
        folder=session.parent
        # Fail closed. A missing device lifetime cannot be charged as zero.
        if not (folder/'finish.json').exists():
            raise RuntimeError(f'incomplete GPU ledger, cannot publish hours for {folder.name}')
        finish=read(folder/'finish.json')
        for file,fp in finish['files'].items():
            checked(folder/file,fp)
        cards=[read(p) for p in folder.glob('gpu[0-9]*.json')]
        assert abs(sum(v['seconds'] for v in cards)/3600-finish['gpu_hours'])<1e-12
        assert all(hardware['devices'][str(c['gpu'])]==c['uuid'] for c in cards)
        for rel,fp in start['source']['files'].items():
            checked(ROOT/'source'/folder.name/rel,fp)
        assert digest(start['source']['files'])==start['source']['source']
        rows.append(dict(session=folder.name,stage=start['stage'],kind=start['kind'],status=finish['status'],
                 cards=len(cards),seconds=finish['execution']['seconds'],gpu_hours=finish['gpu_hours'],
                 attempted=finish['attempted'],accepted=finish['accepted']))
    return pd.DataFrame(rows),dict(type='GeForce RTX 2080 Ti',arch='sm_75',cards=len(hardware['devices']),
            probe_gpu_hours=hardware['gpu_hours'],gpu_hours=sum(x['gpu_hours'] for x in rows)+hardware['gpu_hours'],
            probe=sha(ROOT/'meta/hardware.json'),builds=hardware['builds'],env=hardware['env'])


def content(folds):
    totals=Counter()
    files,decisions,receipts=prepare_source(folds)
    rounds=[k for f in folds for k in decisions[f]['rounds']]
    stages={}
    for name in rounds:
        path=ST/name
        frozen=read(path/'frozen.json')
        for key,v in frozen.items():
            checked(path/key,v)
        protocols=stage.validate(name)
        cert=read(path/'certified.json')
        assert cert['protocol']==protocols and cert['stage']==name and cert['code']==sha(HERE/'transfer/certify.py')
        for key in ('pilot','quality','score'):
            assert cert[key]==sha(path/(key+'-accepted.json'))
            record=read(path/(key+'-accepted.json'))
            if key=='score':
                for table,fp in record['files'].items():
                    checked(path/record['attempt']/(table+'.pkl'),fp)
            else:
                assert stage.verify_jobs(stage.get_jobs(name,key),key)==record['receipts']
        for key in ['certified','score-accepted','lock','frozen','pilot-accepted','quality-accepted']:
            receipts[f'stages/{name}/{key}.json']=sha(path/(key+'.json'))
        stages[name]={k:cert[k] for k in ['protocol','counts','pilot_maps','pilot_packets','quality_packets','peak','cpu']}
        totals.update(cert['counts'])
    sessions,hardware=equipment(set(folds)|set(rounds))
    files['sessions']=sessions
    files['support']=pd.read_csv(ROOT/'meta/support.csv')
    assert totals['maps']==files['classes'].n.sum()
    assert totals['calibration']==sum(int(x)*len(decisions[k]['methods'])*4
                 for k,x in files['support'].groupby('fold').cal.sum().items() if k in folds)
    for file in ['meta/cohort.json','meta/past.json','overlap/scan.json','overlap/summary.json',
                 'overlap/check.json','overlap/screen.json','real/summary.json','orientation/summary.json',
                 'screen_real/inputs.json','screen_real/summary.json','screen_real/detail.csv',
                 'meta/support.csv','private/roster.json','blind/frames.json','meta/pip.freeze']:
        receipts[file]=sha(ROOT/file)
    blobs={}
    for key,frame in files.items():
        raw=frame.to_csv(index=False,lineterminator='\n').encode()
        if key in COMPRESS:
            blobs[key+'.csv.gz']=gzip.compress(raw,compresslevel=9,mtime=0)
        else:
            blobs[key+'.csv']=raw
    for name,value in [('decisions',decisions),('inventory',data_summary())]:
        blobs[name+'.json']=(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    protocol=digest({name:record['protocol'] for name,record in stages.items()})
    meta=dict(run=ROOT.name,protocol=protocol,stages=stages,counts=totals,hardware=hardware,receipts=receipts,
              versions={str(f.relative_to(HERE)):sha(f) for f in sorted((HERE/'transfer').glob('*.py'))
                        if f.name not in ('archive.py','viewer.py','recheck.py','viewcheck.py')},
              rows={k:len(v) for k,v in files.items()})
    return blobs,meta


def run(check):
    guard()
    blobs,meta=content(FOLDS)
    if not check:
        DEST.mkdir(exist_ok=True,parents=True)
    for file,raw in blobs.items():
        path=DEST/file
        if not check and not path.exists():
            with path.open('xb') as f:
                f.write(raw)
        assert raw==path.read_bytes(),file
    meta['published']={file:sha(DEST/file) for file in sorted(blobs)}
    if check:
        assert read(DEST/'evidence.json')==meta
    else:
        stage.once(DEST/'evidence.json',meta)
    print('checked' if check else 'exported',meta['counts'],meta['rows'],digest(meta))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--check',action='store_true')
    run(parser.parse_args().check)
