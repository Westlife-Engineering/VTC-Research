"""Counterfactual gradients for the same four-row direction head, frozen T1, K16 Wide AB."""
from hashlib import sha256

import torch

import engine as e
import matrix as m

FIELDS={'loc':{'loc'},'other':{'vis','type'}}
SOURCES=('peak','shuffled')
MODES=('normal','centered','centered_opposite','zero')


def mask(rule,device):
    e.check(tuple(e.SINGLES)==('vis','type','loc') and rule in FIELDS,'invalid question subset')
    return torch.tensor([x in FIELDS[rule] for x in e.SINGLES],device=device,dtype=torch.bool)


def partial_loss(ce, keep):
    """Log the usual objective while removing only the omitted terms from its derivative."""
    e.check(ce.shape==keep.shape==(3,) and keep.dtype==torch.bool and ce.requires_grad,'CE shape or gradient')
    return torch.where(keep,ce,ce.detach()).mean()/8


def training(fits,seed=42):
    lanes=[[m.newfit('t2',seed,16,'wide','AB',tag='grad_'+rule+'_'+source,head='p5',inp=source,
                     fits=fits,cue_supervision=rule) for source in SOURCES] for rule in FIELDS]
    spec=m.training_spec('K16 P5 supervision by question',
           'Do direction-specific benefits require location CE gradients or just the two other questions?',lanes)
    spec['train'].update(loss='mean of 24 CEs per update, stop gradient outside specified fields',
                         gradient_fields={r:sorted(names) for r,names in FIELDS.items()})
    return spec


def inspect(spec,fit,path):
    rule=spec['cue_supervision']
    active=mask(rule,'cpu')
    wanted=dict(rule=rule,fields=list(e.SINGLES),gradient_mask=active.tolist(),question_weight=1/24)
    e.check(fit['cue_supervision']==wanted and spec['type']=='t2' and spec['mode']=='wide'
            and spec['which']=='AB' and spec['k']==16 and spec['head']=='p5'
            and spec['input_mode'] in SOURCES,'gradient policy drift')
    reads=list(e.lines(path/'inputs.jsonl'))
    grads=torch.tensor([z['ce_gradient'] for z in reads],dtype=torch.float32)
    e.check(grads.shape==(768,3) and torch.equal(grads,(active.float()/24).expand_as(grads)),
            'recorded CE gradients differ from the requested question mask')
    scores=sha256()
    for z in reads:
        scores.update(bytes.fromhex(z['router_scores']))
        e.check(z['hint_direction'] in range(4),'direction')
    return dict(**wanted,questions=grads.numel(),active=int(grads.count_nonzero()),
                score_sha=scores.hexdigest(),direction_sha=sha256(bytes(z['hint_direction'] for z in reads)).hexdigest())


def key(rule,source,mode='normal'):
    name='k16.t2_wide_'+('p5' if rule=='all' else 'grad_'+rule)+'_'+source
    return name if mode=='normal' else name+'_'+mode


def evaluate(fits,seed=42):
    output=[]
    for rule in ('all',*FIELDS):
        for source in SOURCES:
            stamp='wide_p5' if rule=='all' else 'grad_'+rule
            tag=f't2-k16-{stamp}_{source}-s{seed}'
            entry=fits[tag]
            e.check(entry['spec'].get('cue_supervision','all')==rule and entry['final']['step']==96 and
                    entry['spec']['input_mode']==source,'wrong supervision endpoint')
            model=m.fitted(fits,tag)
            modes=MODES if rule!='all' else (('centered','centered_opposite','zero') if source=='shuffled' else ())
            for mode in modes:
                cfg=m.arm(16,key(rule,source,mode).split('.')[1],model)
                if mode!='normal':
                    cfg['controls']=dict(output_mode=mode)
                output.append(cfg)
    e.check(len({a['name'] for a in output})==len(output)==19,'deployment inventory')
    return output


def design():
    pairs=[]
    groups={}
    anchor='k16.wide_ab'
    def pair(a,b):
        if (a,b) not in pairs:
            pairs.append((a,b))
    for rule in ('all',*FIELDS):
        for source in SOURCES:
            full,center,opposite,zero=[key(rule,source,r) for r in MODES]
            for arm in (zero,full,center,opposite):
                pair(anchor,arm)
            pair(center,full)
            pair(opposite,center)
        for reading in ('normal','centered'):
            pair(key(rule,'shuffled',reading),key(rule,'peak',reading))
    for left,right in [('other','loc'),('all','loc'),('all','other')]:
        for reading in ('normal','centered'):
            # First change the source, then compare that source effect across supervision.
            quartet=[key(rule,source,reading) for rule in (left,right) for source in ('shuffled','peak')]
            groups[f'k16.grad_{left}_to_{right}_{reading}']=quartet
            for i,j in ((0,1),(2,3),(0,2),(1,3)):
                pair(quartet[i],quartet[j])
    return dict(pairs=pairs,groups=groups,controls=[(anchor,key(rule,source,'zero'))
                for rule in ('all',*FIELDS) for source in SOURCES],coverage=[])
