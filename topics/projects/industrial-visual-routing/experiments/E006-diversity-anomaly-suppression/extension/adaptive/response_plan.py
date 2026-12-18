"""Normal-only development measurements. No calibration or test rows are scored."""
import argparse
from pathlib import Path
import time

from common6 import (DS, HERE, R, allocate, cohort, digest, hashfile, keyset, load, put, require, run_dir)
from contract6 import bank_source
from gpu_queue import ADIR, ROOT, active_fleet, transfer, restore, end_or_retry
from verification.archived import install

# All within-host controls, all five double-screened settings or their relevant
# endpoints, plus deterministic spread and low-strength controls.
OLD=('V','AN','ST','DY')
NEW=('AN16','AP192','SETS_VLM','ADORE_SINGLE','ADORE_RANK','KEEP_GRID',
     'D1_neighbors_5','D1_neighbors_10','D2_slope_1p5','D3_high_count_96',
     'A2_block_8','A2_block_16','A2_block_24','A3_mid_weight_0p75',
     'B1','B_progress_linear_max_0p2','B_progress_linear_max_1','B_local_count_scale_2')
ARMS=OLD+NEW
TAG='adaptive-normal-responses'
LOCK=ROOT/'response-lock.json'
SOURCES=('gpu_queue.py','lane6.py','bank_response.py','response_plan.py','normal_support.py',
         'REFERENCE.md','test_reference.py')
FLEET=active_fleet()


def sources():
    return {p:hashfile(ADIR/p) for p in SOURCES}


def partitions():
    for ds in ('KSDD2','VisA','MVTec'):
        for category,samples in sorted(cohort(ds,'cal')[0].items()):
            require(len(samples)==len(set(s['group_id'] for s in samples)) and
                    all(s['split']=='dev' and not s['gold'] and s['official']=='train' for s in samples),
                    'not independent normal images')
            for first in range(0,len(samples),8):
                yield ds,category,first,min(first+8,len(samples)),samples


def create(tests):
    parent=install()
    require(not LOCK.exists(),'already registered')
    require(tests.read_text().splitlines()[-1]=='SUCCESS '+digest(sources()),'tests predate sources')
    spec=dict(parent=parent,base=hashfile(HERE/'results/execution.json'),extension=hashfile(R/'extension/manifest.json'),
              sources=sources(),arms=list(ARMS),scope='development, leave each bank image out',
              test_log=hashfile(tests),log=str(tests),batches=8,max_gpu_hours=2,
              references={f'{d}/{c}':keyset(q) for d in DS for c,q in cohort(d,'cal')[0].items()},
              banks=hashfile(run_dir('banks')/'accepted.json'))
    stamp=digest(spec)
    put(LOCK,dict(spec=spec,stamp=stamp,start=time.time()),pretty=True)
    check(parent)
    print('reference seal',stamp,flush=True)


def check(parent):
    data=load(LOCK)
    spec=data['spec']
    require(spec['parent']==parent and data['stamp']==digest(spec) and
            hashfile(HERE/'results/execution.json')==spec['base'] and
            hashfile(R/'extension/manifest.json')==spec['extension'] and
            sources()==spec['sources'] and spec['arms']==list(ARMS) and
            spec['banks']==hashfile(run_dir('banks')/'accepted.json'),'reference drift')
    return data['stamp']


def jobs(folder,parent):
    stamp=check(parent)
    families={}
    blocks={}
    for ds,cat,first,end,refs in partitions():
        key=f'{ds}-{cat}'
        if key not in families:
            path,h=bank_source(ds,cat,parent)
            families[key]=dict(bank_meta=h,bank=load(path/'bank.json')['sha256'])
        name=f'normal-{key}-{first:03d}.json'
        blocks[name]=dict(dataset=ds,category=cat,start=first,stop=end,keys=keyset(refs[first:end]),
                          reference=keyset(refs),run=folder.name,folder=str(folder),experiment=stamp,
                          config=hashfile(folder/'config.json'),**families[key])
    require(len(families)==28 and sum(j['stop']-j['start'] for j in blocks.values())==876,
            'normal dataset drift')
    return blocks


def submit():
    parent=install()
    stamp=check(parent)
    folder=allocate(TAG,[run_dir(p).name for p in ('synthesis','banks')],
                    extension=hashfile(R/'extension/manifest.json'),experiment=stamp,
                    scope_name='normal-reference ablation',manifest=hashfile(LOCK))
    tasks=jobs(folder,parent)
    target=folder/'jobs.json'
    if not target.exists():
        put(target,tasks)
    require(load(target)==tasks,'jobs drift')
    for key,payload in tasks.items():
        FLEET.enqueue(key,payload)
    print('queued normal references',len(tasks),time.time(),flush=True)


def follow(first):
    FLEET.init()
    folder=run_dir(TAG)
    require(load(folder/'jobs.json')==jobs(folder,install()),'unregistered job')
    if first:
        transfer(FLEET)
    todo=load(folder/'jobs.json')
    while True:
        require(time.time()-(FLEET.CONTROL/'heartbeat').stat().st_mtime<25,'reference heartbeat')
        require(not (FLEET.CONTROL/'pause').exists() and not (FLEET.CONTROL/'stop').exists(),
                'inspect reference fleet')
        if not list(FLEET.P.glob('*.json')) and len(list(FLEET.DONE.glob('*.json')))+len(
                list(FLEET.ACTIVE.glob('*.json')))==len(todo):
            # The final worker must own a CUDA context before parking the queue.
            live=[p for p in FLEET.SLOTS.glob('g*-*') if not (p/'end.json').exists()]
            if all((p/'loaded.json').exists() for p in live):
                restore(FLEET)
        if all((FLEET.DONE/k).is_file() for k in todo):
            restore(FLEET)
            end_or_retry(FLEET)
            if all((p/'end.json').exists() for p in FLEET.SLOTS.glob('g*-*')):
                (FLEET.CONTROL/'stop').touch()
                print('GPU references complete',time.time(),flush=True)
                return
        time.sleep(.4)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('create','submit','start','continue'))
    ap.add_argument('--tests',type=Path)
    args=ap.parse_args()
    if args.action=='create':
        create(args.tests)
    elif args.action=='submit':
        submit()
    else:
        follow(args.action=='start')
