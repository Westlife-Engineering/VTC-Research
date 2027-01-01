"""Matched 96-step studies of visible type separation and training-only defect pooling."""
from pathlib import Path
import random
import numpy as np
import torch

import engine as e
import matrix as m
import type_losses
from engine import check


def spec(fits, modes, *, k=16, seed=42, route='wide'):
    check(len(set(modes))==len(modes)>0 and set(modes)<=set(type_losses.MODES),'type loss modes')
    check(route in ('wide','r2') and k in m.BUDGETS and seed in m.SEEDS, 'route, budget or parent')
    use_masks=any(n.startswith('pool_') for n in modes)
    check(all(n.startswith('pool_')==use_masks for n in modes), 'separate supervision costs')
    runs=[m.newfit('t3',seed,k,route,'AB',tag=route+'_'+n,fits=fits,type_loss=n) for n in modes]
    plan=m.training_spec('Matched type supervision, '+route+' K'+str(k),
        'Can specific-category training or a mask-pooled readout repair remaining type errors at unchanged deployment?', [runs])
    train=plan['train']
    train['loss']='Per object (CE_vis+CE_type+CE_loc+L)/3. L only on visible examples. '+(
        'L is eight-way type CE on the same mask-hit subset, pooling by the stated rule.' if use_masks else
        'L is the original type CE (full_type) or CE only on specific types (specific_type).')
    train['trainable']='T1 m512 continued for 96 steps'+(
        ' with a training-only zero-initialized 3584 to 8 linear classifier on LayerNorm(mean(z)).' if use_masks else '.')
    if use_masks:
        plan['files'].append(e.TRAIN+'-masks.jsonl')
        train['codes']=type_losses.CODES
        train['supervision']='384 visible masks from the first 768 training workpieces only'
    return plan


def inspect(rows, path, arm, fit):
    """Check activation, pooling, coefficient, class-head isolation and checkpoint identity."""
    from panels import training_mask_grid
    from r3_train import _ordered_masks
    mode=arm['type_loss']
    pool=mode.startswith('pool_')
    desc=fit['type_loss']
    check(mode in type_losses.MODES and fit['steps']==96 and desc['coefficient']==1/3
          and desc['extra_trainable']==(28680 if pool else 0), 'wrong objective')
    masks={r['view_id']:v for r,v in _ordered_masks(rows,e.MAN/(e.TRAIN+'-masks.jsonl'))} if pool else {}
    active=0
    total=0.
    matched=0
    used=0
    for row,raw in zip(rows[:768],e.lines(path/'inputs.jsonl'),strict=True):
        visible=row['visibility']=='visible'
        item=raw['type_loss']
        group=raw['idx']
        chosen=None
        pos=None
        if visible and pool:
            source=masks[row['view_id']]
            check(source['mask_sha256']==item['mask_sha256'], 'wrong training mask')
            grid=training_mask_grid(source).reshape(-1)
            hits=[x for x in group if grid[x]]
            pos=len(hits)
            if hits:
                if mode=='pool_all':
                    chosen=group
                elif mode=='pool_random':
                    rng=random.Random(str(arm['seed'])+'/'+row['group_id'])
                    chosen=sorted(rng.sample(group,pos))
                else:
                    chosen=hits
                used+=len(chosen)
                matched+=len(set(chosen).intersection(hits))
        expected=visible and (not pool or pos>0)
        check(item['active']==expected and item['pool']==chosen and item['positive']==pos
              and np.isfinite(item['loss']) and item['loss']>=0 and (expected or item['loss']==0), 'type activation')
        if expected:
            ref=raw['ce'][e.SINGLES.index('type')]
            if mode=='full_type':
                check(item['loss']==ref,'wrong type loss')
            if mode=='specific_type':
                check(item['loss']<=ref+1e-5,'specific CE cannot exceed full CE')
            active+=1
            total+=item['loss']
    check(active==desc['active'] and abs(total/active-desc['mean_active'])<1e-6
          and abs(fit['mean_ce']+total/(3*768)-desc['mean_objective'])<1e-6, 'auxiliary loss denominator')
    for rec in fit['checkpoints']:
        saved=torch.load(Path(rec['path']),map_location='cpu',weights_only=True)
        check(('type_readout' in saved)==pool and all(k.startswith('adapter.') for k in saved['model']),
              'readout entered deployment')
        if pool:
            c=torch.nn.Linear(3584,8)
            c.load_state_dict(saved['type_readout'])
            check(all(torch.isfinite(t).all() for t in c.parameters()),'nonfinite type head')
            if rec['step']==0:
                check(e.weights(c)==desc['readout_initial'] and all((t==0).all() for t in c.parameters()),
                      'readout start')
            if rec['step']==96:
                check(e.weights(c)==desc['readout_final']!=desc['readout_initial'],'readout end')
    return dict(mode=mode,masks=384 if pool else 0,selected_training_cells=used,
                selected_positive_cells=matched,**desc)
