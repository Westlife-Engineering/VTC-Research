"""Freeze scientific inputs before dispatch and anchor every read to a private receipt."""
from __future__ import annotations

import base64
import functools
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

from common6 import (ALL, ANCHORS, DS, ENGINE, EXTERNAL, GUARD, HERE, HISTORY, INDUSTRIAL,
                     PLAN, R, REV, ROOT, SELECTORS, SNAP, STUDY, cohort, digest, encode, grouped,
                     hashfile, keyset, load, p, plan_check, publish, put, require, run_dir, sha)
from fleet6 import DONE

LOCK = R/'manifest/science.json'
FILES = ('PLAN.md','IMPLEMENTATION.md','matrix.csv','industrial.csv','common6.py',
         'history6.py','inputs6.py','features6.py','routes.py','routes.cpp','industrial6.py',
         'expert.py','expert_assets.py','expert_maps.py','expert_verify.py','experts/assets.json',
         'statistics6.py','stats_bootstrap6.py','stats_tables6.py','worker6.py','contract6.py','stage6.py')
QWEN_NEW = SELECTORS + EXTERNAL


def freeze():
    """Only a separately verified smoke can unlock the full quality runs."""
    from history6 import Archive
    from routes import prepare_kernel
    base = plan_check()
    archive = Archive(validate=True)
    require(archive.audit['base']==base and archive.audit['rows']==85150,'old evidence')
    prior = {k:hashfile(run_dir(k)/'accepted.json') for k in ('history','inputs','expert-smoke')}
    checks = load(R/'control/tests.json')
    hashes = {f:hashfile(HERE/f) for f in FILES}
    require(checks['passed'] and checks['sources']==hashes,'CPU tests for this revision required')
    kernel=prepare_kernel()
    meta = dict(plan=PLAN,base=base,history=prior,original_tree='557f5bfedf91d9c969f87308a80681df2a1f81d5',
                assets=load(p.LOCK)['data'],arm_ids=ALL,anchors=ANCHORS,grid=STUDY,industrial=INDUSTRIAL,
                files=hashes,engine=ENGINE,revision=REV,seed=42,batch_size=1,backend='sdpa',
                shared=p.version(),geometry='direct 672x672',precision='BF16 original, FP32 search and routing',
                prompt=p.PROMPT,answer_ids=[9454,2753],generation='entire prefill projection; raw Python float logP(Yes)-logP(No)',
                selection='original 24x24 cells, 192 ascending IDs, original M-RoPE at 28 layers',
                weights=dict(lam=4,neighborhood=8,merge_chunk=2048,patch_chunk=4608),
                diagnostic_edges='Gram[j,i] FP32 row j: NW N NE W E SW S SE, off-grid 0',
                pca='one FP32 CPU symmetric eigendecomposition per product; descending directions',
                external=load(run_dir('expert-smoke')/'accepted.json')['protocol'],
                external_precision='FP32 backbones and FAISS, FP64 PC means/overlap and DINO top-23 mean',
                sampling='E005 rank; all KSDD2 dev, fixed product libraries, all cal and test',
                calibration='per product and arm, order statistic ceil(.95*n), strictly greater',
                uncertainty='paired 2000 seed 42, stratified groups, independent resampling of calibration',
                checks=checks,budget=GUARD,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
                kernel_sha=hashfile(kernel))
    source = R/'code'/digest(meta)
    source.mkdir(exist_ok=True)
    for f,h in hashes.items():
        target=source/f
        target.parent.mkdir(exist_ok=True,parents=True)
        if not target.exists():
            shutil.copyfile(HERE/f,target)
            target.chmod(0o400)
        require(hashfile(target)==h,'snapshot drift')
    if LOCK.exists():
        require(load(LOCK)['stamp']==digest(meta), 'frozen protocol changed')
    else:
        put(LOCK,dict(stamp=digest(meta),time=time.time(),spec=meta),pretty=True)
    return check()


def check():
    seal=load(LOCK)
    spec=seal['spec']
    require(seal['stamp']==digest(spec) and spec['base']==plan_check()
            and list(ALL)==spec['arm_ids'] and spec['plan']==PLAN, 'invalid protocol lock')
    require(all(hashfile(HERE/f)==h for f,h in spec['files'].items()), 'scientific source drift')
    require(all(hashfile(run_dir(k)/'accepted.json')==h for k,h in spec['history'].items()),
            'changed prior acceptance')
    return seal['stamp']


def runtime_snapshot():
    paths=['runtime.sh','prepare.sh','fleet6.py','lane6.py','pipeline6.py','stage6.py']
    files={f:hashfile(HERE/f) for f in paths if (HERE/f).exists()}
    path=R/'code'/('operational-'+digest(files))
    path.mkdir(exist_ok=True)
    for f,h in files.items():
        if not (path/f).exists():
            shutil.copyfile(HERE/f,path/f)
        require(hashfile(path/f)==h,'runtime file changed')
    return dict(path=str(path),files=files)


def gated(paths):
    return {str(x):hashfile(x) for x in paths}


def check_job(job,stamp):
    require(stamp==job['stamp'] and job['dataset'] in DS, 'job protocol')
    folder=Path(job['folder'])
    require(folder==run_dir(job['tag']) and folder.parent==R/'runs'
            and load(folder/'config.json')['scope']['stamp']==stamp, 'job run identity')
    require(all(hashfile(f)==h for f,h in job['gates'].items()),'dependent stage changed')
    if job['phase']=='test':
        cal=run_dir('cal-'+job['dataset'])
        cuts=cal/'cuts.json'
        require(str(cuts) in job['gates'] and str(cal/'accepted.json') in job['gates']
                and hashfile(cuts)==load(cal/'accepted.json')['cuts_sha256']
                and not (cuts.stat().st_mode & 0o222), 'test requires sealed calibration')
    if job['mode']=='quality' and job['phase']!='smoke':
        require(str(run_dir('smoke')/'accepted.json') in job['gates'], 'smoke gate')
    if job['mode']=='quality':
        replay_phase='smoke' if job['phase']=='dev' else job['phase']
        require(str(run_dir('replay-'+replay_phase+'-'+job['dataset'])/'accepted.json')
                in job['gates'], 'missing replay gate')
        import industrial6
        expected=industrial6.tag(job['dataset'],job['phase'])
        require(str(run_dir(expected)/'accepted.json') in job['gates'],'missing external acceptance')
    if job['phase'] in ('cal','test'):
        require(str(run_dir('dev')/'accepted.json') in job['gates']
                and str(run_dir('banks')/'accepted.json') in job['gates'], 'development not accepted')
    if job['phase']=='test':
        require(str(run_dir('inputs-test-'+job['dataset'])/'accepted.json') in job['gates'],
                'test images not checked')


def job_key(priority,tag,product,i=0):
    return f'{priority:03d}-{tag}-{product}-{i:04d}.json'


def elected(key,stamp):
    receipt=load(DONE/key)
    folder=Path(receipt['attempt'])
    done=load(folder/'done.json')
    require(receipt['job']['stamp']==stamp and receipt['fingerprint']==digest(receipt['job'])
            and done['fingerprint']==receipt['fingerprint'] and done['stamp']==stamp
            and done['key']==key and hashfile(folder/'done.json')==receipt['sha256']
            and folder.resolve().is_relative_to(Path(receipt['job']['folder']).resolve()),
            'wrong elected shard')
    return folder,done,receipt['job']


def bank_source(ds,cat,stamp):
    key=job_key(0 if ds=='KSDD2' else (10 if ds=='VisA' else 12),'banks',cat)
    folder,done,job=elected(key,stamp)
    require(job['dataset']==ds and job['category']==cat and job['mode']=='bank'
            and hashfile(folder/'bank.json')==done['bank_sha'], 'wrong selected library')
    return folder,done['bank_sha']


@functools.lru_cache(maxsize=32)
def worklist(ds,phase,mode):
    banks, query = cohort(ds,'cal' if phase=='bank' else phase)
    if mode=='bank':
        return banks
    if phase=='dev':
        pilot = {s['id'] for s in cohort(ds,'smoke')[1]}
        query = [s for s in query if s['id'] not in pilot]
    parts=grouped(query)
    return ({k:v[:2] for k,v in parts.items()}
            if mode=='replay' and phase!='smoke' else parts)


def items_for(job):
    rows = worklist(job['dataset'],job['phase'],job['mode'])[job['category']]
    selected = rows[job['start']:job['stop']]
    require(len(selected)==job['stop']-job['start'] and keyset(selected)==job['keyset'],
            'wrong partition members')
    return selected


_step=np.array([[-1,-1],[-1,0],[-1,1],[0,-1],[0,1],[1,-1],[1,0],[1,1]])
_center=np.stack(np.divmod(np.arange(576),24),axis=1)
_xy=_center[:,None,:]+_step[None,:,:]
_inside=((_xy>=0)&(_xy<24)).all(axis=-1)
_neighbors=np.where(_inside,_xy[:,:,0]*24+_xy[:,:,1],0)


def pack_edges(sim):
    # Read a separate host copy once. No new Gram calculation and no influence on inference.
    x=sim.detach().cpu().numpy()
    require(x.shape==(576,576) and x.dtype==np.float32,'wrong Gram for edge export')
    near=x[np.arange(576)[:,None],_neighbors]
    near[~_inside]=0.
    return base64.b64encode(near.tobytes()).decode('ascii')


def unpack_edges(payload):
    near=np.frombuffer(base64.b64decode(payload,validate=True),dtype='<f4').reshape(576,8)
    require(np.isfinite(near).all() and np.abs(near).max()<=1.0001 and
            not near[~_inside].any(),'invalid neighborhood export')
    return near


def packet(vector):
    x=np.ascontiguousarray(vector)
    require(x.shape==(576,) and x.dtype in (np.float32,np.float64) and np.isfinite(x).all(),
            'expected finite raw 576-vector')
    return dict(dtype=x.dtype.str, data=base64.b64encode(x.tobytes()).decode('ascii'))


def unpack(obj):
    require(obj['dtype'] in ('<f4','<f8'), 'invalid encoded map')
    arr=np.frombuffer(base64.b64decode(obj['data'],validate=True),dtype=obj['dtype'])
    require(arr.shape==(576,) and np.isfinite(arr).all(), 'invalid map')
    return arr


def save_row(folder,i,row,fp):
    # Per-image commit points allow an interrupted shard to skip only verified work.
    name=f'{i:04d}.json.gz'
    temp=folder/(name+'.partial')
    with temp.open('xb') as raw:
        raw.write(gzip.compress(encode(row),compresslevel=1,mtime=0))
    temp.chmod(0o400)
    rec=dict(path=str(folder/name),sha=hashfile(temp),nbytes=temp.stat().st_size,
             id=row['id'],fingerprint=fp)
    publish(temp,folder/name)
    put(folder/(name+'.ok'),rec)
    return rec


def read_row(receipt):
    path=Path(receipt['path'])
    require(path.resolve().is_relative_to(R/'runs') and path.stat().st_size==receipt['nbytes']
            and hashfile(path)==receipt['sha'], 'raw prediction digest')
    row=json.loads(gzip.decompress(path.read_bytes()))
    require(row['id']==receipt['id'] and row['fingerprint']==receipt['fingerprint'],'row key')
    return row


def recover(folder,i,s,fp):
    name=f'{i:04d}.json.gz.ok'
    for prev in sorted(folder.parent.glob('attempt-*')):
        if prev==folder or not (prev/name).is_file():
            continue
        rec=load(prev/name)
        require(rec['id']==s['id'] and rec['fingerprint']==fp,'different recovery identity')
        try:
            read_row(rec)
        except (OSError,ValueError,EOFError) as error:
            # Only skip a corrupt payload for an otherwise matching attempt. Never
            # overwrite the old receipt and never relax sample or protocol checks.
            put(folder/f'rejected-{prev.name}-{i:04d}.json',
                dict(receipt=str(prev/name),sha256=hashfile(prev/name),reason=repr(error)))
            continue
        return rec
    return None

