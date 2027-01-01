"""Training and shared-adapter QA specifications for additive reference scores."""
from pathlib import Path

import engine as e
import matrix as m
import r3_train


def training():
    return dict(label='R4 additive mask-supervised router',
        hypothesis='Can a shared score residual move beyond reference averaging at matched supervision?',
        files=[*m.A2,e.TRAIN+'-masks.jsonl'],jobs=[dict(module='full',action='r4')],
        train=dict(steps=192,objects=1536,step_objects=8,algorithm='AdamW',lr=.001,weight_decay=0,
                   criterion='Within-image positive-negative cell pair softplus, temperature 0.1.',
                   models=['r2','wide'],parameters_each=97,answer_training=False))


def heads(attempt, matched):
    path=Path(attempt)/'worker-0/r4'
    result=e.read(path/'r4.json')
    base=e.read(matched)
    for k in ('optimizer','lr','weight_decay','seed','panel','mask_stream_sha256','mask_manifest',
              'positive_cells','negative_cells','eligible_images','full_batch','steps'):
        e.check(result[k]==base[k],f'unmatched R3 exposure {k}')
    e.check(result['steps']==192 and result['eligible_images']==1536 and result['family']=='r4' and
            result['mask_stream_sha256']==e.digest(path/'inputs.jsonl') and
            result['steps_sha256']==e.digest(path/'steps.jsonl'),'wrong R4 training stream')
    finals={}
    for route in ('wide','r2'):
        head=result['heads'][route]
        e.check(head['checkpoints'][0]['weights']==base['heads'][route]['checkpoints'][0]['weights']
                and head['final']==head['checkpoints'][-1] and head['final']['step']==192
                and head['final']['family']=='r4' and head['parameters']==97
                and head['nonzero_gradient_steps']>0,'unmatched R4 endpoint')
        r3_train.load_head(head['final'],'cpu')
        finals[route]=head['final']
    return finals


def evaluate(fits, checkpoints, *, seed=42, routes=('wide','r2')):
    model=m.fitted(fits,f't1-s{seed}')
    arms=[]
    for k in m.BUDGETS:
        for route in routes:
            for suffix in ('','_project'):
                name='r4_'+route+suffix
                arms.append(m.arm(k,name,model,name,'AB',router_head=checkpoints[route]))
    return arms
