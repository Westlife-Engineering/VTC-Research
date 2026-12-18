"""Immutable P5 arm inventory, versioned jobs and evidence prerequisites."""
import argparse
import math
from pathlib import Path
import re
import shutil
import sys
import time
import unittest

from common6 import ALL, DS, R, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir
from contract6 import items_for, worklist
from challenger_fleet import DIR, ROOT, fleet
from design import BASE
from freeze import check as factor_stamp, install, original, PHASES, LOCK as FACTOR_LOCK
from nested_reference import paths as context_paths
from novel_routes import ARMS, ANCHORS, facility_binary
from stages import immutable, ready

SEAL=ROOT/'protocol.json'
NORMAL='adaptive-normal-responses'
OMNI='all'
PHASES=(*PHASES[:2],('normal',OMNI),*PHASES[2:])
SCORED=ALL+ARMS
FILES=('PLAN.md','nested_reference.py','patch_routes.py','dpp_routes.py','novel_routes.py',
       'facility.cpp','lane6.py','challenger_fleet.py','challenger_plan.py',
       'challenger_session.py','confirm.py','process.py','test_novel.py',
       'test_patch_routes.py','test_dpp_routes.py','../adaptive/normal_support.py',
       '../severity/risk.py','../adaptive/response_audit.py','../adaptive/response_plan.py')


def files():
    return {name:hashfile(DIR/name) for name in FILES}


def tests():
    baseline=files()
    suites=unittest.defaultTestLoader.discover(str(DIR),pattern='test_*.py')
    result=unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(suites)
    require(result.wasSuccessful() and result.testsRun>=16 and not result.skipped and
            files()==baseline,'incorrect tests or version')
    print('PASSED',result.testsRun,digest(baseline),flush=True)


def fits():
    return {ds+'/'+cat:hashfile(context_paths(ds,cat)[1]) for ds in DS
            for cat in sorted(cohort(ds,'cal')[0])}


def cell_fingerprints():
    return {'severity-'+original(p,d):hashfile(run_dir('severity-'+original(p,d))/'accepted.json')
            for p,d in PHASES if p not in ('normal','smoke')}


def seal(tests):
    parent=install()
    require(not SEAL.exists(),'challenge seal already exists')
    testlog=tests.read_text().strip().splitlines()
    record=re.fullmatch(r'PASSED (\d+) ([a-f0-9]{64})',testlog[-1])
    require(record and int(record[1])>=16 and testlog[-2]=='OK' and record[2]==digest(files())
            and sum(t.endswith(' ... ok') for t in testlog)==int(record[1]),'wrong tests')
    scope=dict(factorial=factor_stamp(),base=BASE,parent=parent,manifest=hashfile(FACTOR_LOCK),
               extension_sources=files(),binary=hashfile(facility_binary()),arms=list(ARMS),
               anchors=list(ANCHORS),phases=[list(f) for f in PHASES],
               tests=str(tests),test_sha256=hashfile(tests),normal=hashfile(run_dir(NORMAL)/'accepted.json'),
               reference_index=hashfile(run_dir(NORMAL)/'index.json'),scales=fits(),cell=cell_fingerprints(),
               profile='per-product reference-only nested leave-one-out',replicates=2000,seed=42,
               inference='original 7B 192-row B1 BF16 / FP32 first-response yes-no score')
    stamp=digest(scope)
    directory=ROOT/'snapshot'/stamp
    directory.mkdir(parents=True)
    for name,sha in scope['extension_sources'].items():
        rel=(DIR/name).resolve().relative_to(DIR.parent)
        dst=directory/rel
        dst.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(DIR/name,dst)
        dst.chmod(0o400)
        require(sha==hashfile(dst),'snapshot drift')
    put(SEAL,dict(stamp=stamp,spec=scope,snapshot=str(directory),sealed=time.time()),pretty=True)
    print('P5 locked',check(),flush=True)


def check(full=True):
    record=load(SEAL)
    spec=record['spec']
    require(record['stamp']==digest(spec) and spec['base']==BASE
            and spec['arms']==list(ARMS) and spec['phases']==[list(f) for f in PHASES]
            and spec['extension_sources']==files() and spec['binary']==hashfile(facility_binary())
            and spec['manifest']==hashfile(FACTOR_LOCK)
            and spec['normal']==hashfile(run_dir(NORMAL)/'accepted.json'),'challenge specification drift')
    if full:
        require(spec['factorial']==factor_stamp() and spec['parent']==load(FACTOR_LOCK)['spec']['parent_stamp']
                and spec['scales']==fits() and spec['cell']==cell_fingerprints()
                and spec['reference_index']==hashfile(run_dir(NORMAL)/'index.json')
                ==load(run_dir(NORMAL)/'accepted.json')['index_sha256']
                and hashfile(spec['tests'])==spec['test_sha256'],'parent evidence drift')
        folder=Path(record['snapshot'])
        for name,sha in spec['extension_sources'].items():
            require(sha==hashfile(folder/(DIR/name).resolve().relative_to(DIR.parent)),'snapshot changed')
    return record['stamp']


def tag(phase,ds):
    return 'challenge-'+original(phase,ds)


def dependencies(phase,ds):
    dep=['banks',NORMAL,'synthesis']
    if phase!='normal':
        dep.append(original(phase,ds))
    if phase!='smoke':
        dep.append(tag('smoke','KSDD2'))
    if phase in ('cal','test'):
        dep.extend((tag('dev','KSDD2'),tag('normal',OMNI)))
    if phase=='test':
        dep.append(tag('cal',ds))
    return dep


def gates(phase,ds):
    items={p:hashfile(run_dir(p)/'accepted.json') for p in dependencies(phase,ds)}
    if phase=='test':
        where=run_dir(tag('cal',ds))
        rec=load(where/'accepted.json')
        cuts=where/'cuts.json'
        require(rec['thresholds']==len(cohort(ds,'cal')[0])*len(SCORED) and
                hashfile(cuts)==rec['cuts_sha256'] and not cuts.stat().st_mode & 0o222,
                'no test without sealed thresholds')
        items['cuts']=rec['cuts_sha256']
    return items


def parts(phase,dataset):
    normal=phase=='normal'
    mode='bank' if normal else 'quality'
    size={'smoke':16,'normal':16,'dev':32,'cal':48,'test':32}[phase]
    for ds in DS if normal else (dataset,):
        groups=worklist(ds,'bank' if normal else phase,mode)
        for cat,images in sorted(groups.items()):
            if normal:
                require(len(set(v['group_id'] for v in images))==len(images)
                        and all(s['split']=='dev' and not s['gold'] and s['official']=='train' for s in images),
                        'normal profile group membership')
            n=math.ceil(len(images)/size)
            if phase=='dev':
                n=24
            for j in range(n):
                first,last=len(images)*j//n,len(images)*(j+1)//n
                require(0<last-first<=size,'bad shard size')
                yield ds,cat,mode,first,last,keyset(images[first:last])


def tasks(phase,ds,stamp,folder):
    i=PHASES.index((phase,ds))
    bound=gates(phase,ds)
    config=hashfile(folder/'config.json')
    for j,(source,cat,mode,first,last,keys) in enumerate(parts(phase,ds)):
        name=f'{i:02}-{tag(phase,ds)}-{j:04}.json'
        yield name,dict(mode=mode,phase=phase,dataset=source,category=cat,experiment=stamp,
                        start=first,stop=last,keyset=keys,config=config,run=folder.name,
                        folder=str(folder),gates=bound)


def check_job(job,key,stamp):
    phase,ds=job['phase'],OMNI if job['phase']=='normal' else job['dataset']
    folder=run_dir(tag(phase,ds))
    require((phase,ds) in PHASES and job['experiment']==stamp and job['run']==folder.name
            and job['folder']==str(folder) and job['gates']==gates(phase,ds)
            and load(folder/'config.json')['scope']['experiment']==stamp
            and hashfile(folder/'config.json')==job['config'] and load(folder/'jobs.json')[key]==job,
            'unregistered shard or wrong parent gate')
    return samples(job)


def samples(job):
    return items_for(dict(job,phase='bank') if job['phase']=='normal' else job)


def submit(phase,ds,stamp):
    parents=dependencies(phase,ds)
    require(check()==stamp and all(ready(p) for p in parents),'prerequisite missing')
    folder=allocate(tag(phase,ds),[run_dir(p).name for p in parents],experiment=stamp,phase=phase,
                    dataset=ds,archive=BASE,dependencies=gates(phase,ds),protocol=hashfile(SEAL))
    plan=dict(tasks(phase,ds,stamp,folder))
    immutable(folder/'jobs.json',plan)
    for key,job in plan.items():
        fleet.enqueue(key,job)
    print('submitted',phase,ds,len(plan),folder.name,time.time(),flush=True)
    return plan


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('test','freeze','validate'))
    ap.add_argument('--tests',type=Path)
    args=ap.parse_args()
    if args.action=='test':
        tests()
    elif args.action=='freeze':
        seal(args.tests)
    else:
        install()
        print('valid',check())
