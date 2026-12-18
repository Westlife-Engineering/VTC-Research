"""Bind every P5 score, trajectory, reference and calibrated threshold to the parent."""
import argparse
from pathlib import Path
import time

import numpy as np

from common6 import (ALL, DS, cohort, digest, hashfile, keyset, load, require,
                     run_dir, verify_entry)
from contract6 import bank_source, read_row, unpack
from stage6 import load_scores as parent_scores
from statistics6 import calibrate, read_calibration, write_calibration
from challenger_plan import (ANCHORS, ARMS, NORMAL, OMNI, PHASES, SCORED, SEAL, check, check_job,
                             fleet, immutable, install, original, tag, tasks)
from challenger_session import evidence, parents, reference_key
from nested_reference import read as scales
from novel_routes import CA, DP, FL, PATCH, signal
from stages import array_file


def identifiers(phase,ds):
    if phase=='normal':
        stack=[]
        for d in DS:
            for cat,refs in sorted(cohort(d,'cal')[0].items()):
                stack.extend((reference_key(s,i),s) for i,s in enumerate(refs))
        require(len(stack)==876,'wrong number of normal images')
        return [k for k,_ in stack],[s for _,s in stack]
    obs=cohort(ds,phase)[1]
    return [s['id'] for s in obs],obs


def cell_scores(phase,ds):
    part='dev' if phase=='smoke' else phase
    folder=run_dir('severity-'+original(part,ds))
    receipt=load(folder/'accepted.json')
    path=folder/'scores.npy'
    q=cohort(ds,part)[1]
    require(receipt['order']==keyset(q) and hashfile(path)==receipt['scores_sha256'],
            'P3 development/calibration/test binding')
    col=receipt['arms'].index('DET_cell_three_3_0')
    values=np.load(path,mmap_mode='r',allow_pickle=False)[:,col]
    return {s['id']:v for s,v in zip(q,values,strict=True)}


def accepted(phase,ds,stamp):
    folder=run_dir(tag(phase,ds))
    rec=load(folder/'accepted.json')
    ids,q=identifiers(phase,ds)
    require(rec['experiment']==stamp and rec['order']==keyset(q) and rec['dataset']==ds
            and rec['phase']==phase and rec['run']==folder.name and rec['images']==len(ids)
            and rec['jobs_sha256']==hashfile(folder/'jobs.json'),'stage drift')
    return folder,rec,ids,q


def scores(phase,ds,stamp):
    folder,rec,ids,q=accepted(phase,ds,stamp)
    where=folder/'scores.npy'
    arms=ARMS if phase=='normal' else SCORED
    require(rec['scores_sha256']==hashfile(where) and tuple(rec['arms'])==arms,'wrong score table')
    x=np.load(where,allow_pickle=False)
    require(x.shape==(len(ids),len(arms)) and np.isfinite(x).all() and x.dtype==np.float64,
            'incomplete data')
    return q,x


def index(phase,ds,stamp):
    folder,rec,ids,_=accepted(phase,ds,stamp)
    where=folder/'index.json'
    require(rec['index_sha256']==hashfile(where),'wrong raw index')
    x=load(where)
    require(len(x)==len(ids) and set(x)==set(ids),'incomplete index')
    return x


def validate(row,s,held,job,parent,prior,bank):
    require(row['held']==held==prior.get('excluded') and row['run']==job['run']
            and row['phase']==job['phase'] and row['experiment']==job['experiment']
            and row['fingerprint']==digest(job) and row['parent_row']==parent['sha']
            and row['parent_run']==prior['run'] and row['image']==s['sha256']==prior['image']
            and row['mapping']==prior['mapping'] and row['end']>row['start']
            and row['library']==prior['library']==bank
            and all(row[k]==s[k]==prior[k] for k in ('source','id','category','group_id','split')),
            'wrong parent or query')
    anchor={a:prior['outputs'][a]['selection_order'] for a in ANCHORS}
    require(row['anchors']==digest(anchor) and set(row['outputs'])==set(row['timings']['by_arm'])==set(ARMS),
            'missing anchor or output')
    data=row['diagnostics']
    refs=cohort(s['source'],'cal')[0][s['category']]
    p=data['patch']
    require(p['bank_images']==len(refs)-int(held is not None) and p['soft_tau_squared_l2']>=9.9e-9
            and 0<=p['nearest_image_index']<p['bank_images'] and p['top5_boundary_repairs']>=0,
            'patch diagnostics')
    if held is not None:
        remain=refs[:held]+refs[held+1:]
        require(prior['membership']==keyset(remain) and prior['template']==remain[0]['id']
                and s==refs[held],'wrong excluded group')
    require(set(data['maps'])=={*PATCH,'field','question'} and set(data['dpp'])==set(DP)
            and set(data['cell'])==set(CA),'map inventory')
    maps={k:unpack(v) for k,v in data['maps'].items()}
    field=signal(evidence(prior),scales(s['source'],s['category'])[0 if held is None else held+1])
    np.testing.assert_array_equal(field,maps['field'])
    require(data['cell'][CA[0]]['top3']==np.sort(field)[-3:].mean()
            and data['cell'][CA[2]]['max_step_candidate_mass_error']<=1.e-9
            and data['facility']['first']==row['outputs'][FL[0]]['selection_order'][0],
            'cell or facility invariant')
    for a in DP:
        t=data['dpp'][a]
        require(t['greedy_steps']+t['fallback_steps']==192
                and t['first']==row['outputs'][a]['selection_order'][0],'DPP trace')
    for a in (*PATCH,CA[0]):
        x=maps['field' if a==CA[0] else a]
        require(row['outputs'][a]['selection_order']==np.argsort(-x,kind='stable')[:192].tolist(),
                'top-k selector mismatch')
    equal={}
    for a,r in (prior['outputs']|row['outputs']).items():
        if a in ARMS:
            verify_entry(r,192)
        value=tuple(r[k] for k in ('s','yes','no','position_hash','generated_ids'))
        require(equal.setdefault(tuple(r['selected']),value)==value,'identical row sets, different answer')
    repeat=held==0 or (job['phase']=='smoke' and
                       s['id'] in {cohort('KSDD2','smoke')[1][j]['id'] for j in (0,8)})
    wanted={a:digest(row['outputs'][a]) for a in ARMS} if repeat else {}
    require(row['repeats']==wanted,'missing or unequal reversed evaluation')
    return [row['outputs'][a]['s'] for a in ARMS],len(wanted),len(set(
            tuple(prior['outputs'][a]['selected']) for a in prior['outputs']))+len(ARMS)-len(equal)


def confirm(phase,ds,stamp,verify):
    require(check()==stamp and (phase,ds) in PHASES,'wrong stage')
    folder=run_dir(tag(phase,ds))
    plan=dict(tasks(phase,ds,stamp,folder))
    require(load(folder/'jobs.json')==plan,'shard drift')
    base=load(SEAL)['spec']['parent']
    old=parents(phase,ds,base)
    control=cell_scores(phase,ds) if phase!='normal' else {}
    ids,q=identifiers(phase,ds)
    refs={}
    vals={}
    repeats=aliases=peak=reserved=total=0
    start=end=None
    first=float('inf')
    for j,(key,job) in enumerate(plan.items()):
        rec=load(fleet.DONE/key)
        attempt=Path(rec['attempt'])
        marker=load(attempt/'done.json')
        origin=load(attempt/'task.json')
        group=check_job(job,key,stamp)
        require(rec['job']==job==origin['job'] and marker['experiment']==stamp
                and digest(job)==rec['fingerprint']==marker['fingerprint']==origin['fingerprint']
                and attempt.parent==folder/'jobs'/key[:-5] and rec['sha256']==hashfile(attempt/'done.json')
                and key==marker['key']==origin['key'] and marker['uuid']==origin['uuid']
                and marker['physical']==origin['physical'] and marker['run']==folder.name
                and rec['created']<=marker['start']<marker['end'] and marker['keys']==job['keyset']
                and marker['phase']==phase and marker['dataset']==job['dataset']
                and marker['category']==job['category'] and len(marker['rows'])==marker['images']==len(group),
                'replaced shard or incomplete query set')
        bank=load(bank_source(job['dataset'],job['category'],base)[0]/'bank.json')['sha256']
        require(marker['bank']==bank,'bank binding')
        first=min(first,rec['created'])
        start=min(start or marker['start'],marker['start'])
        end=max(end or marker['end'],marker['end'])
        peak=max(peak,marker['peak_allocated'])
        reserved=max(reserved,marker['peak_reserved'])
        for i,(s,r) in enumerate(zip(group,marker['rows'],strict=True)):
            held=job['start']+i if phase=='normal' else None
            k=reference_key(s,held)
            src=Path(r['path'])
            device=load(src.parent/'task.json')
            row=read_row(r)
            require(k not in refs and r['id']==s['id'] and src.parent.parent==attempt.parent
                    and src.name==f'{i:04d}.json.gz' and device['physical']==row['physical']
                    and device['uuid']==row['uuid'] and device['fingerprint']==rec['fingerprint'],
                    'misplaced query or GPU')
            vals[k],count,same=validate(row,s,held,job,old[k],read_row(old[k]),bank)
            if held is None:
                require(row['diagnostics']['cell'][CA[0]]['top3']==control[k],
                        'three-layer field differs from P3')
            refs[k]=r
            repeats+=count
            aliases+=same
            total+=1
        if not (j+1)%20:
            print('validated',phase,ds,j+1,total,time.time(),flush=True)
    if phase=='dev':
        pilot=index('smoke',ds,stamp)
        pq,ps=scores('smoke',ds,stamp)
        require(len(pilot)==16 and not set(refs)&set(pilot),'repeated pilot')
        refs.update(pilot)
        for sample,out in zip(pq,ps,strict=True):
            vals[sample['id']]=out[len(ALL):].tolist()
    require(set(refs)==set(vals)==set(ids) and len(ids)==len(refs)==len(q)
            and repeats=={'normal':336,'smoke':24}.get(phase,0),'missing rows or repeats')
    table=np.array([vals[k] for k in ids],dtype=np.float64)
    arms=ARMS
    if phase!='normal':
        prior,ps=parent_scores(original(phase,ds),base)
        require(q==prior,'prior order drift')
        table=np.column_stack((ps,table))
        arms=SCORED
    require(table.shape==(len(ids),len(arms)) and np.isfinite(table).all(),'score count')
    if verify:
        require((folder/'index.json').exists() and (folder/'accepted.json').exists(),'unsealed')
    info=dict(experiment=stamp,run=folder.name,phase=phase,dataset=ds,arms=list(arms),images=len(ids),
              order=keyset(q),jobs=len(plan),images_new=total,scored_new=total*len(ARMS),extra_forwards=repeats,
              equal_entries=aliases,start=start,end=end,first_job_created=first,peak_allocated=peak,
              peak_reserved=reserved,jobs_sha256=hashfile(folder/'jobs.json'),
              index_sha256=immutable(folder/'index.json',refs),
              scores_sha256=array_file(folder/'scores.npy',table,verify))
    if phase=='cal':
        cuts=calibrate(ds,q,table,arm_ids=arms)
        oldcuts=read_calibration(run_dir(original(phase,ds))/'cuts.json')
        require(all(cuts.cuts[cat][a]==value for cat,v in oldcuts.cuts.items()
                    for a,value in v.items()),'drifting control thresholds')
        path=folder/'cuts.json'
        if not path.exists() and not verify:
            write_calibration(path,cuts)
            path.chmod(0o400)
        require(read_calibration(path)==cuts and not path.stat().st_mode & 0o222,'cut drift')
        info.update(cuts_sha256=hashfile(path),thresholds=len(cuts.rows),calibration_sha256=cuts.digest)
    if phase=='test':
        cal=load(run_dir(tag('cal',ds))/'accepted.json')
        require(cal['sealed']<=first,'early test')
        info.update(calibration_sha256=cal['calibration_sha256'],after_cal_s=first-cal['sealed'])
    target=folder/'accepted.json'
    require(stamp==check(),'changed protocol')
    info['sealed']=load(target)['sealed'] if target.exists() else time.time()
    immutable(target,info)
    print('accepted',phase,ds,len(plan),len(ids),total,aliases,repeats,info['sealed'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase')
    parser.add_argument('ds')
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    install()
    confirm(args.phase,args.ds,check(),args.verify)
