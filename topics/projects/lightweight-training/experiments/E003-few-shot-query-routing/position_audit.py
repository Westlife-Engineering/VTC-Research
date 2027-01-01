"""Isolate position and numeric effects in a replayed panel of E003 predictions."""
from pathlib import Path
import argparse
import numpy as np
import quality as q
from engine import check, digest, write, SINGLES


def targets(names):
    """Only compare within training path, budget and router."""
    names=set(names)
    for b in sorted(names):
        budget,variant=b.split('.',1)
        suffix=variant.removeprefix('t2_')
        if variant.startswith('t3_'):
            _,m,head=variant.split('_',2)
            if m not in ('wide','r2') or head=='p0':
                continue
            a=budget+'.t3_'+m+'_p0'
            frozen=False
        elif variant.startswith(('p1_', 'r2_p1_', 't2_')):
            a=budget+('.r2_ab' if suffix.startswith('r2_') else '.wide_ab')
            frozen=True
        else:
            continue
        if a in names:
            yield a,b,frozen


def sensitivity(left,right):
    check(list(left)==list(right) and left,'missing or reordered questions')
    stable=('group_id','view_id','field','target','prompt_sha256','support_view_ids',
            'option_order','option_token_ids','spans','length')
    gaps=[]
    fields=[]
    diffs=[]
    for question,l in left.items():
        r=right[question]
        check(all(l[k]==r[k] for k in stable),'unmatched prompt')
        delta=max(abs(x-y) for x,y in zip(l['logits'],r['logits'],strict=True))
        diffs.append(delta)
        if l['first_id']!=r['first_id']:
            best,runner=sorted(l['logits'],reverse=True)[:2]
            gaps.append(best-runner)
            fields.append(l['field'])
    return dict(questions=len(left),first_changes=len(gaps),
                **{'changed_'+f:fields.count(f) for f in SINGLES},
                changed_gap_le_0125=sum(x<=.125 for x in gaps),
                largest_changed_gap=max(gaps,default=None),max_candidate_change=max(diffs),
                same_logits_candidates=diffs.count(0),
                same_input=sum(v['input_sha256']==right[i]['input_sha256'] for i,v in left.items()),
                same_position_digest=sum(v['positions']==right[i]['positions'] for i,v in left.items()))


def offsets(items):
    if 'offsets' not in items[0]:
        return dict.fromkeys(('row_shift','column_shift','abs_mean','abs_max','within_image_rms'))
    x=np.asarray([r['offsets'] for r in items])
    check(x.ndim==3 and x.shape[-1]==2 and np.isfinite(x).all() and np.max(np.abs(x))<=2,'bad offsets')
    return dict(row_shift=x[:,:,0].mean(),column_shift=x[:,:,1].mean(),abs_mean=np.abs(x).mean(),
                abs_max=np.abs(x).max(),within_image_rms=np.sqrt(np.mean((x-x.mean(axis=1,keepdims=True))**2)))


def audit(panel,a,b,frozen):
    la,lb=panel.layout[a],panel.layout[b]
    check(list(la)==list(lb) and la,'workpieces')
    stability=q.stability(panel,a,b)
    check(stability['idx_changes']==stability['raw_changes']==0,'changed visual evidence')
    for g,r in la.items():
        check(all(r[k]==lb[g][k] for k in ('score_sha','a_sha256','router_support_ids','llm_support_ids')),
              'different supports or scores')
    diff=sensitivity(panel.pred[a],panel.pred[b])
    spec=panel.specs[b]
    head=spec['model'].get('head')
    zero=spec.get('controls',{}).get('output_mode')=='zero'
    n=diff['questions']
    if frozen:
        check(stability['adapted_changes']==0,'T1 adapter changed')
        if head not in ('p2','p3','p5') or zero:
            check(diff['same_input']==n,'changes to content in an equivalent or rotary intervention')
    if head in ('p2','p3','p5'):
        check(diff['same_position_digest']==n,'feature head changed rotary positions')
    if zero:
        check((frozen or head=='p5') and all(t['adapted']==t['final'] for t in lb.values()),
              'zero output changed the adapter features')
    if zero and frozen:
        check(diff['same_logits_candidates']==n and diff['first_changes']==0 and
              stability['logits_sha256_changes']==0,'zero-output replay failed')
    layouts=list(lb.values())
    norms=[r['hint_rel'] for r in layouts if r.get('hint_rel') is not None]
    return dict(base=a,other=b,frozen_adapter=int(frozen),objects=len(layouts),**diff,
             full_logit_batch_changes=stability['logits_sha256_changes'],
             adapted_changes=stability['adapted_changes'],written=sum(r['final']!=r['adapted'] for r in layouts),
             mean_norm_ratio=np.mean(norms) if norms else None,**offsets(layouts))


def export(panel,out):
    rows=[audit(panel,*args) for args in targets(panel.pred)]
    check(rows,'no complete controls')
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    q.csv_table(out/'position.csv',rows)
    write(out/'receipt.json',dict(split=panel.split,seed=panel.seed,reorder=panel.reorder,batch=panel.batch,
          sources=panel.sources,analysis={p.name:digest(p) for p in map(Path,(__file__,q.__file__))},
          outputs={'position.csv':digest(out/'position.csv')}))
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('attempts',nargs='+',type=Path)
    args=p.parse_args()
    rows=export(q.collect(args.attempts),args.out)
    print(len(rows),'contrasts')
