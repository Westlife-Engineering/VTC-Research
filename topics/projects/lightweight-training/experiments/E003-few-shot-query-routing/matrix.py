"""Resolve explicit E003 stage specs. This module never launches jobs."""
from pathlib import Path
import argparse
import copy
import json

import engine as e
from engine import TRAIN, ROOT, check, write
from dispatch import new_id

BUDGETS = (16,64)
SEEDS = (42,43,44)
A2 = e.file_names(TRAIN)
ROOT_SPECS = ROOT/'specs'


def parent_at(root):
    p = Path(root)
    check(p.is_dir() and (p/'dispatch.json').exists() and e.read(p/'dispatch.json')['passed'],f'not accepted {p}')
    return p


def lookup(roots):
    fits = {}
    for root in roots:
        for file in sorted(Path(root).glob('worker-*/*/fit.json')):
            path = file.parent
            if not (path.parent/'done.json').exists():
                continue
            result = e.read(file)
            config = e.read(path.parent/'resolved.json')['job']
            if config.get('action')!='train':
                continue
            s, = [item for item in config['runs'] if item['name']==path.name]
            check(path.name not in fits and result['steps'] in (96,384),f'wrong/duplicate {path.name}')
            fits[path.name] = dict(path=str(path), spec=s, final=result['checkpoints'][-1])
    return fits


def newfit(kind, seed, k, mode, which, *, tag=None, pos='p0', head=None, inp=None, fits=None, **extra):
    if kind=='t1':
        name = f't1-s{seed}'
    else:
        tag = tag or mode+'_'+which.lower()
        name = f'{kind}-k{k}-{tag}-s{seed}'
    entry = dict(name=name, type=kind, seed=seed, mode=mode, k=k, which=which, position=pos, **extra)
    if head:
        entry['head'] = head
    if inp:
        entry['input_mode'] = inp
    if kind in ('t2','t3'):
        init = fits[f't1-s{seed}']
        entry.update(parent=init['path'],parent_sha256=init['final']['sha256'])
    return entry


def training_spec(label, hypothesis, lanes, *, parents=(), r3=False):
    nonempty = [lane for lane in lanes if lane]
    jobs = [dict(module='full',action='train',runs=lane) for lane in nonempty]
    files = list(A2)
    if r3:
        files.append(TRAIN+'-masks.jsonl')
        jobs.append(dict(module='full',action='r3'))
    check(1<=len(jobs)<=8,'device count')
    return dict(label=label,hypothesis=hypothesis,files=files,jobs=jobs,parents=list(parents),
                train=dict(step_objects=8, LR=.0001, wd=0, optimizer='AdamW', fields=list(e.SINGLES),
                           image_batch=1,text_batch=3,loss='candidate-CE mean over questions and objects',
                           trainable='new heads only in T2, m512 + optional heads in T3, fresh m512 in T1/T4',
                           r3='mask pair loss, fixed positive grid, images 8/step or partial final step, LR .001'))


def initial():
    lanes = [[newfit('t1',s,256,'full','')] for s in SEEDS]
    for k in BUDGETS:
        lanes.extend([[newfit('t4',42,k,'wide',w)] for w in ('A','AB')])
    return training_spec('T1, planned Wide specialists and R3 supervision',
          'Independent full parents at fixed seeds. Train Wide(A) and Wide(A+B) at deployment budgets as matched controls. Fit mask heads separately.',
          lanes, r3=True)


def positions(fits, *, seed=42, lanes=6):
    # P4 stays in processes that do not train other position types.
    independent, rotation = [], []
    for k in BUDGETS:
        for head, modes in [('p2',('coords','constant','shuffled')),
                            ('p3',('coords_dynamic','coords','shuffled_dynamic')),
                            ('p4',('coords_dynamic','coords','global'))]:
            for m in modes:
                s = newfit('t2',seed,k,'wide','AB',tag=head+'_'+m,head=head,inp=m,fits=fits)
                (rotation if head=='p4' else independent).append(s)
    return training_spec('T2 position-only heads',
          'Hold T1 and selected Wide(A+B) cells fixed. Compare coordinate hints, geometry-conditioned hints and direct rotary offsets against equal-exposure controls.',
          [independent[i::lanes] for i in range(lanes)]+[rotation[i::2] for i in range(2)])


def crossed(fits, seed=42, *, controls=True, r3_path=None, extras=()):
    lanes = [[],[],[],[]]
    for i,(k,mode) in enumerate((k,m) for k in BUDGETS for m in ('wide','r2')):
        variants = [('p0',None,None),('p2','p2','coords')]
        if controls:
            variants.extend([('p2_constant','p2','constant'),('p2_shuffled','p2','shuffled'),
                             ('shift',None,None),('scale',None,None)])
        variants.extend(extras)
        for tag,head,inp in variants:
            lanes[i].append(newfit('t3',seed,k,mode,'AB',tag=f'{mode}_{tag}',head=head,inp=inp,
                                   pos=tag if head is None else 'p0',fits=fits))
    if r3_path:
        heads = e.read(r3_path)['heads']
        for k in BUDGETS:
            lanes.append([newfit('t3',seed,k,'r3_'+m,'AB',tag='r3_'+m,router_head=heads[m]['final'],fits=fits)
                          for m in ('wide','r2','r2_center')])
    return training_spec('T3 matched continued training',
          'Wide and R2 crossed with P0/P2 from identical T1, with fresh optimizer and identical first 768 objects.',
          lanes)


def fitted(fits, name):
    f = fits[name]
    return dict(weights=f['final'], **{k:f['spec'][k] for k in ('seed','head','input_mode') if k in f['spec']})


def arm(k, tag, model, mode='wide', which='AB', **more):
    return dict(k=k,name=f'k{k}.{tag}',mode=mode,which=which,model=model,**more)


def primary(fits, r3_path, seed=42, *, include_native=True, four=True):
    model = fitted(fits,f't1-s{seed}')
    native = dict(native=True)
    result = [arm(256,'full',model,'full','')]
    if include_native:
        result.append(arm(256,'T0_full',native,'full',''))
    for k in BUDGETS:
        if include_native:
            result.extend(arm(k,'T0_wide_'+w.lower(),native,'wide',w) for w in ('A','AB'))
        result += [arm(k,'pool',model,'pool',''),arm(k,'div',model,'div','')]
        for mode in ('global','wide','r2'):
            choices = ['A','AB']
            if mode!='global':
                choices.append('B')
            if four:
                choices.append('ABCD')
            result.extend(arm(k,mode+'_'+w.lower(),model,mode,w) for w in choices)
        for mode in ('mixed','average','r2_periphery_weight','r2_periphery_joint','r2_shuffle','r2_mean'):
            result.append(arm(k,mode,model,mode))
        if r3_path:
            heads = e.read(r3_path)['heads']
            for mode in ('wide','r2','r2_center'):
                result.append(arm(k,'r3_'+mode,model,'r3_'+mode,router_head=heads[mode]['final']))
        for pos in ('shift','shift26','text_shift','global_shift','scale','scale_shuffle'):
            result.append(arm(k,'p1_'+pos,model,position=pos))
    return result


def quality_spec(label, hypothesis, arms, n, *, split='dev1', seed=42, reorder=False, freeze=None,
                 keep_maps=False, require_cache=True, batch=3):
    check(batch in (1,3), 'one question or three separate questions')
    check(len({a['name'] for a in arms})==len(arms) and 1<=n<=8,'duplicate arm or worker count')
    if split=='dev2':
        check(freeze is not None,'dev2 lock')
    jobs, files = [], set()
    for rank in range(min(n,len(arms))):
        group = arms[rank::n]
        four = any('D' in a['which'] for a in group)
        files.update(e.file_names(split,seed,four))
        job = dict(module='study',action='evaluate',split=split,support_seed=seed,reorder=reorder,
                   arms=group,keep_maps=keep_maps,require_cache=require_cache,
                   batch=batch,
                   decoder=f'BF16 SDPA B{batch}: one workpiece, vis/type/loc separately, full-vocabulary greedy first ID')
        if freeze:
            job.update(freeze=str(freeze),freeze_hash=e.digest(freeze))
        jobs.append(job)
    return dict(label=label,hypothesis=hypothesis,files=sorted(files),jobs=jobs)


def freeze_arms(arms, path, rationale, *, thresholds, seed=42, reorder=False, sources, batch=3):
    check(len({a['name'] for a in arms})==len(arms),'duplicate frozen arms')
    check(set(thresholds)=={a['name'] for a in arms},'threshold keys')
    write(path,dict(arms=arms,decision=rationale,created_utc=e.time.time(),sources=list(sources),
                    thresholds=thresholds,support_seed=seed,reorder=reorder,batch=batch))


def save_spec(name, spec, *, gpus=None):
    if gpus is not None:
        check(len(gpus)==len(spec['jobs']),'workers')
        spec.update(gpus=gpus)
    spec['run_id']=new_id()
    path = ROOT_SPECS/(name+'.json')
    write(path,spec)
    print(name,spec['run_id'],len(spec['jobs']),flush=True)
    return path


def additional_p1(fits, seed=42):
    lanes=[]
    for k in BUDGETS:
        for mode in ('wide','r2'):
            lanes.append([newfit('t3',seed,k,mode,'AB',tag=f'{mode}_{pos}',pos=pos,fits=fits)
                          for pos in ('shift26','text_shift','global_shift','scale_shuffle')])
    return training_spec('Matched P1 stress and numerical controls',
       'Test whether fixed-rule controls remain distinct from P0 and their active counterparts after equal extra exposure.',
       lanes)


def head_extension(fits, head, *, seed=42, controls=True):
    """Use independent workers for each budget and route, never patch an ordinary training worker."""
    choices={'p3':('coords_dynamic','coords','shuffled_dynamic'), 'p4':('coords_dynamic','coords','global')}
    inputs=choices[head]
    lanes=[]
    for k in BUDGETS:
        for mode in ('wide','r2'):
            lanes.append([newfit('t3',seed,k,mode,'AB',tag=f'{mode}_{head}'+('' if i==0 else '_'+inp),
                          head=head,inp=inp,fits=fits) for i,inp in enumerate(inputs) if i==0 or controls])
    return training_spec('Matched '+head+' continued training',
       'Does the dev1 position effect survive joint adapter adaptation and transfer to R2?',lanes)
