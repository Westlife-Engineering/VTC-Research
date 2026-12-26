"""Immutable stage and task plans. Job receipts, services and resource guards follow D."""
from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import math
import os
from pathlib import Path
import shutil
import subprocess

from harmonics import local
from redistribution.dispatch import launch
from redistribution.space import guard
from signalops.dispatch import active, completed, task_dir
from signalops.provenance import ARMS, HERE, ROOT, checked, digest, new_id, read, sha, stamp, write
from .axis import NAMES as AXIS

META=ROOT/'meta'
ST=ROOT/'stages'
STAGES=('A0','A1','A2','B','C')
BASE=[['Q01','Q02','Q03','Q04','Q06'],['Q11','Q13','Q16','Q19','LogGabor'],list(local.READOUTS)]


def once(path,obj):
    if path.exists():
        assert read(path)==obj, ('frozen file changed',path)
    else:
        write(path,obj)
    return sha(path)


def source_files(transfer):
    files=set()
    for group in ('signalops','expansion','redistribution','harmonics','aggregation'):
        files.update(p for p in (HERE/group).glob('*') if p.suffix in {'.py','.cu','.sh','.txt'})
    parent=HERE.parent/'E001-resolution-sensitivity'
    files.update((parent/'fad').glob('*.py'))
    files.update(HERE/'transfer'/item for item in transfer)
    files.update(HERE/item for item in ['PLAN.md','harmonics/LOCAL.md','harmonics/PLAN.md',
                 'redistribution/PLAN.md'])
    return {str(f.relative_to(HERE.parent)):sha(f) for f in sorted(files)}


def snapshot(label):
    """A session snapshot includes untracked code and tests. The lock specifies what may affect it."""
    dest=ROOT/'source'/label
    dest.mkdir(parents=True)
    files=source_files([str(p.relative_to(HERE/'transfer')) for p in (HERE/'transfer').rglob('*')
                        if p.suffix in {'.py','.md','.sh','.txt'}])
    for rel,fp in files.items():
        (dest/rel).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(checked(HERE.parent/rel,fp),dest/rel)
        checked(dest/rel,fp)
    for name,args in [('git.diff',['diff','--binary']),('git.state',['status','-sb','-uall']),
                      ('git.head',['rev-parse','HEAD'])]:
        (dest/name).write_bytes(subprocess.check_output(['git',*args],cwd=HERE))
    assert (dest/'git.head').read_bytes().strip()==(META/'git-head').read_bytes().strip()
    write(dest/'fingerprints.json',files)
    return dict(id=label,source=digest(files),files=files)


def data():
    meta=read(META/'cohort.json')
    for key,path in dict(key=META/'anonymous.key',source=HERE/'transfer/cohort.py',
                          intent=HERE/'transfer/DESIGN.md',support=META/'support.csv').items():
        checked(path,meta[key])
    roster=read(checked(ROOT/'private/roster.json',meta['roster']))
    frames=read(checked(ROOT/'blind/frames.json',meta['frames']))
    assert set(roster)==set(frames) and meta['inputs']==len(roster)
    return roster,frames


def route(name):
    upstream={}
    if name=='A0':
        return BASE,None,upstream
    src={'A1':'A0','A2':'A0','B':'A','C':'B'}[name]
    file=ST/src/'decision.json'
    decision=read(file)
    assert decision['stage']==src and decision['status']=='passed'
    upstream[str(file.relative_to(ROOT))]=sha(file)
    if name=='A1':
        assert decision['trigger_a1']
        return [list(AXIS)],dict(method='AxisPhase',parent='Harmonic',stage=name),upstream
    if name=='A2':
        assert decision['trigger_a2']
        from .challenger import NAMES, PARENT
        assert PARENT in sum(BASE,[]) and 1<len(NAMES)<=6 and len(set(NAMES))==len(NAMES)
        assert not set(NAMES).intersection(sum(BASE,[])+list(AXIS))
        return [list(NAMES)],dict(method=NAMES[0],parent=PARENT,stage=name),upstream
    selected=decision['selected']
    if selected is None:
        return BASE,None,upstream
    assert selected['stage'] in ('A1','A2')
    extra,record,parents=route(selected['stage'])
    assert record==selected
    upstream.update(parents)
    lock=ST/selected['stage']/'lock.json'
    assert read(lock)['packs']==extra and read(lock)['candidate']==selected
    upstream[str(lock.relative_to(ROOT))]=sha(lock)
    return BASE+extra,record,upstream


def config(name):
    assert __debug__ and name in STAGES and os.uname().nodename=='gpu39'
    packs,candidate,parents=route(name)
    inputs={f:sha(ROOT/f) for f in ['meta/cohort.json','meta/hardware.json','meta/pip.freeze',
              'meta/git-head','build/integrals.so','build/nearest.so']}
    for lib,expected in read(META/'hardware.json')['builds'].items():
        assert inputs['build/'+lib]==expected
    modules=['DESIGN.md','AXIS.md','SHAPE.md','PIXELS.md','REAL.md','OVERLAP.md','__init__.py',
             'axis.py','cohort.py','history.py','overlap.py','paired.py','pixels.py','real.py',
             'shape.py','stage.py','worker.py','replay.py']
    if candidate and candidate['stage']=='A2':
        modules.extend(['challenger.py','CHALLENGER.md'])
    if name in ('B','C'):
        modules.extend(['evaluate.py','aggregate.py','infer.py','decide.py'])
    files=source_files(modules)
    if name!='A0':
        # Neither code for original methods nor protocol nor cohort may drift across stages.
        first=read(ST/'A0/lock.json')
        assert inputs==first['inputs'] and all(files[k]==v for k,v in first['files'].items())
    if name in ('B','C') and candidate:
        frozen=read(ST/candidate['stage']/'lock.json')
        assert all(files[k]==v for k,v in frozen['files'].items())
    if name=='C':
        assert all(files[k]==v for k,v in read(ST/'B/lock.json')['files'].items())
    return dict(stage=name,fold=name[0],arms=ARMS,packs=packs,candidate=candidate,inputs=inputs,
                protocol_version=1,files=files,parents=parents,seed=42,bootstrap=2000,family=4,
                primary_arm='M',primary_area=10,hot_per_mille=10,ap_atol=1e-12)


def validate(name):
    lock=read(ST/name/'lock.json')
    assert config(name)==lock, 'lock mismatch'
    return digest(lock)


def classes(roster,fold):
    table=defaultdict(dict)
    for uid,row in sorted(roster.items()):
        if row['fold']==fold:
            assert uid==row['uid']
            table[row['db']+'/'+row['category']][uid]=row
    return dict(sorted(table.items()))


def key(frame,arm):
    return {**{k:v for k,v in frame.items() if k!='arms'},**frame['arms'][arm]}


def packet(lock,kind,cat,arm,methods,support,queries,**extra):
    assert queries and arm in ARMS
    size=[max(k['size'][n] for k in support+queries) for n in (0,1)]
    req=dict(round=lock['stage'],arm=arm,methods=methods,protocol=digest(lock),
             size=size,support=support,queries=queries,**extra)
    return dict(kind=kind,cat=cat,op=methods[0],arm=arm,methods=methods,
                task=digest([kind,req]),request=req)


def plan(lock,roster,frames,kind):
    table=classes(roster,lock['fold'])
    assert len(table)=={'A':12,'B':6,'C':37}[lock['fold']]
    jobs=[]
    # The pilot uses extreme native sizes per database and no label information.
    if kind=='pilot':
        dataset=defaultdict(list)
        for members in table.values():
            for uid,row in members.items():
                if row['role']=='query':
                    dataset[row['db']].append(uid)
        for db,ids in sorted(dataset.items()):
            ids.sort(key=lambda u:(frames[u]['width']*frames[u]['height'],u))
            for arm in ARMS:
                for methods in lock['packs']:
                    jobs.append(packet(lock,kind,db,arm,methods,[],[key(frames[u],arm) for u in [ids[0],ids[-1]]]))
    else:
        assert kind=='quality'
        representative={}
        for cat,members in table.items():
            pixels=sum(r['height']*r['width'] for r in members.values() if r['role']=='query')
            representative.setdefault(cat.split('/')[0],[]).append((pixels,cat))
        audit={max(pairs)[1] for pairs in representative.values()}
        for cat,members in table.items():
            for arm in ARMS:
                cal,q=([key(frames[u],arm) for u,r in members.items() if r['role']==role]
                       for role in ('cal','query'))
                assert 19<=len(cal)<=32 and len(cal)+len(q)==len(members)
                for methods in lock['packs']:
                    job=packet(lock,kind,cat,arm,methods,cal,q)
                    job['audit']=cat in audit and arm=='N' and methods==lock['packs'][0]
                    jobs.append(job)
    assert len({j['task'] for j in jobs})==len(jobs)
    return sorted(jobs,key=lambda j:-math.prod(j['request']['size'])*len(j['methods'])*len(j['request']['queries']))


def get_jobs(name,kind):
    return read(ST/name/(kind+'.json'))


def freeze(name):
    guard()
    roster,frames=data()
    lock=config(name)
    stage=ST/name
    once(stage/'lock.json',lock)
    for kind in ('pilot','quality'):
        tasks=plan(lock,roster,frames,kind)
        once(stage/(kind+'.json'),tasks)
        print(name,kind,len(tasks),'jobs',sum(len(j['request']['queries'])*len(j['methods']) for j in tasks),'map evaluations')
    index={f:sha(stage/f) for f in ('pilot.json','quality.json','lock.json')}
    once(stage/'frozen.json',index)
    print('locked',digest(lock),flush=True)


def replay(j,folder,scratch):
    if j['audit']:
        from .replay import check
        write(folder/'cpu.json',check(folder,scratch,j['op']))


def verify_jobs(jobs,kind):
    receipts={}
    for j in jobs:
        assert j['kind']==kind and completed(j)
        folder=active(j)
        receipt=task_dir(j)/'accepted.json'
        proof=read(receipt)
        assert proof==read(folder/'done.json') and proof['task']==j['task']
        assert proof['kind']==kind and proof['attempt']==folder.name
        assert proof['request']==digest(j['request'])==digest(read(folder/'request.json'))
        for role in (kind,'pixel') if kind=='quality' else (kind,):
            result=read(folder/(role+'-worker.json'))
            assert result['ok'] and result['pid'] in proof['pids'] and not result['tf32']
        if kind=='quality':
            assert proof['gpu']!=proof['pixel_gpu'] and proof['uuid']!=proof['pixel_uuid']
            assert read(folder/'pixel.json')['seal']==sha(folder/'seal.json')
            assert j['audit']==(folder/'cpu.json').exists()
            if j['audit']:
                assert read(folder/'cpu.json')['status']=='passed'
        if kind=='pilot':
            cases=read(folder/'pilot.json')['cases']
            assert [c['uid'] for c in cases]==[k['uid'] for k in j['request']['queries']]
            assert all(set(c['values'])==set(j['methods']) for c in cases)
        receipts[j['task']]=sha(receipt)
    assert len(receipts)==len(jobs)
    return receipts


def run(name,kind,limit,consumers):
    stage=ST/name
    for path,fp in read(stage/'frozen.json').items():
        checked(stage/path,fp)
    fp=validate(name)
    jobs=get_jobs(name,kind)
    if kind=='quality':
        assert read(stage/'pilot-accepted.json')['protocol']==fp
        assert verify_jobs(get_jobs(name,'pilot'),'pilot')==read(stage/'pilot-accepted.json')['receipts']
    ident=launch(kind,jobs,stage,snapshot,lambda:validate(name),module='transfer.worker',
                 consumers=consumers,limit=limit,on_pixel=replay)
    receipts=verify_jobs(jobs,kind)
    assert fp==validate(name)
    once(stage/(kind+'-accepted.json'),dict(protocol=fp,receipts=receipts))
    print('accepted',name,kind,len(receipts),ident,stamp(),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=STAGES)
    parser.add_argument('task',choices=('lock','pilot','quality'))
    parser.add_argument('--limit',type=int,default=10,choices=range(1,11))
    parser.add_argument('--consumers',type=int,default=3,choices=range(1,10))
    args=parser.parse_args()
    with (META/'transfer.lck').open('a') as file:
        fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.task=='lock':
            freeze(args.stage)
        else:
            run(args.stage,args.task,args.limit,args.consumers)


if __name__=='__main__':
    main()
