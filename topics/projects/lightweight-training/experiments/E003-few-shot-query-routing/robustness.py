"""Compare complete, non-independent views of the same panel without pooling repetitions."""
from collections import Counter
import numpy as np

from engine import check, SINGLES
import formal_stats as fs
from lt.score import interval


def _mask(row, other, count):
    return not {r[1] for r in row['refs'][:count]}.intersection(r[1] for r in other['refs'][:count])


def _outcomes(panel, name, threshold):
    rows=panel.rows
    states=np.array([r['visibility'] for r in rows])
    ids=np.array([r['group_id'] for r in rows])
    return fs._observations(rows,panel.pred[name],panel.specs[name]['k'],states=='normal',ids,threshold)[0]


def _difference(x, products, draws):
    if not len(x):
        return dict(n=0,net=0,mean=None,ci95=interval(None))
    res=fs._resampled_delta(x,products,draws)
    return dict(n=len(x),net=int(x.sum()),mean=float(x.mean()),
                ci95=interval(res))


def repeat(left, right, pairs, *, by='support', draws=2000):
    """Paired within-condition gains and difference-in-differences, split by actual support overlap."""
    check(by in ('support','options','batch') and left.split==right.split, 'repeat scope')
    conditions=dict(support=left.seed!=right.seed, options=left.reorder!=right.reorder, batch=left.batch!=right.batch)
    check(conditions[by] and sum(conditions.values())==1, 'expected exactly one condition change')
    common=sorted(set(left.specs)&set(right.specs))
    check(common and all(left.specs[n]==right.specs[n] for n in common), 'changed arm')
    for a,b in zip(left.rows,right.rows,strict=True):
        check(all(a[k]==b[k] for k in ('view_id','group_id','category','camera','visibility')), 'repeated ID')
        if by!='support':
            check(a['refs']==b['refs'], 'unexpected support change')
        for f in SINGLES:
            u,v=a['questions'][f],b['questions'][f]
            check(u['question_id']==v['question_id'] and u['semantic_answer']==v['semantic_answer'] and
                  (u==v if by!='options' else u['answer']!=v['answer']), 'truth or permutation')
    states=np.array([r['visibility'] for r in left.rows])
    products=np.array([r['category'] for r in left.rows])
    scopes={'all':np.ones(len(states),dtype=bool)}
    if by=='support':
        for size in (1,2,4):
            scopes[f'disjoint_{size}']=np.array([_mask(a,b,size) for a,b in zip(left.rows,right.rows,strict=True)])
    cuts=[panel.result(draws=0)['thresholds'] for panel in (left,right)]
    outcomes=[{name:_outcomes(panel,name,cut[name]) for name in common}
              for panel,cut in zip((left,right),cuts,strict=True)]
    arms={}
    for name in common:
        equal=Counter()
        layout_change=0
        for a,b in zip(left.rows,right.rows,strict=True):
            x,y=left.layout[name][a['group_id']],right.layout[name][b['group_id']]
            if by!='support':
                check(all(x[key]==y[key] for key in ('idx','raw','adapted','final','grid_coords')),
                      'unexpected layout change')
            layout_change+=int(x['idx']!=y['idx'])
            for f in SINGLES:
                q=a['questions'][f]['question_id']
                x,y=left.pred[name][q],right.pred[name][q]
                if by=='batch':
                    check(all(x[t]==y[t] for t in ('length','positions','spans','prompt_sha256','option_token_ids')),
                          'different prompt or position for batch comparison')
                    # Earliest T0/T4 files retained the embedding digest for vis only.
                    hashes=[p.get('input_sha256',v.layout[name][a['group_id']].get('input_sha256') if f=='vis' else None)
                            for p,v in ((x,left),(y,right))]
                    if f=='vis' or None not in hashes:
                        check(hashes[0] and hashes[0]==hashes[1],'different packed input for batch comparison')
                    equal[f+'_packed_verified']+=int(None not in hashes)
                    equal[f+'_same_logits']+=int(x['logits']==y['logits'])
                u=a['questions'][f]['option_ids'].get(x['pred'])
                v=b['questions'][f]['option_ids'].get(y['pred'])
                equal[f+'_semantic']+=int(u is not None and u==v)
                equal[f+'_token']+=int(x['first_id']==y['first_id'])
        arms[name]=dict(n=len(states),changed_selection=layout_change,consistent=dict(equal))
    transitions=[]
    for base,other in pairs:
        check(base!=other and base in common and other in common,'repeat comparison')
        values={}
        for key in ('visible_joint','visible_recall','visible_type','visible_loc',
                'visible_type_without_none','visible_loc_without_none','normal_fpr','invisible_fpr',
                'threshold_visible_recall','threshold_normal_fpr','threshold_invisible_fpr'):
            m=states==fs._METRICS[key]
            before,after=[p[other].metrics[key].astype(int)-p[base].metrics[key].astype(int) for p in outcomes]
            values[key]={}
            for label,subset in scopes.items():
                use=m&subset
                x,y=before[use],after[use]
                values[key][label]=dict(original=_difference(x,products[use],draws),
                    repeat=_difference(y,products[use],draws),interaction=_difference(y-x,products[use],draws),
                    gained_both=int(((x==1)&(y==1)).sum()),lost_both=int(((x==-1)&(y==-1)).sum()))
        transitions.append(dict(base=base,other=other,metrics=values))
    return dict(split=left.split,by=by,n=len(states),seed=42,draws=draws,
                scopes={label:dict(n=int(mask.sum()),strata=dict(Counter(states[mask]))) for label,mask in scopes.items()},
                sources=[left.sources,right.sources],arms=arms,pairs=transitions)


def paired_seeds(delta,products,draws):
    """Keep one observation per product member. Never resample training seeds as members."""
    check(delta.shape==(3,len(products)) and np.isin(delta,(-1,0,1)).all(),'three aligned contrasts')
    increases=(delta>0).sum(0)
    decreases=(delta<0).sum(0)
    ci=interval(fs._resampled_delta(delta.mean(0),products,draws))
    result=dict(n=len(products),increase_all=int((increases==3).sum()),decrease_all=int((decreases==3).sum()),
                increase_ge2=int((increases>=2).sum()),decrease_ge2=int((decreases>=2).sum()),
                reversed_sign=int(((increases>0)&(decreases>0)).sum()),
                mean_delta=float(delta.mean()),mean_lo=ci['lo'],mean_hi=ci['hi'])
    for seed,x in enumerate(delta,42):
        ci=interval(fs._resampled_delta(x,products,draws))
        result.update({f'increase_{seed}':int((x>0).sum()),f'decrease_{seed}':int((x<0).sum()),
                       f'lo_{seed}':ci['lo'],f'hi_{seed}':ci['hi']})
    return result


def seeds(panels, pairs, *, draws=2000):
    """Summarize per-initialization effects on exactly one set of workpieces."""
    check(len(panels)==3,'three seeds')
    common=sorted(set.intersection(*(set(p.specs) for p in panels)))
    check(common and all((p.split,p.seed,p.reorder,p.batch)==(panels[0].split,panels[0].seed,panels[0].reorder,panels[0].batch)
                         and p.rows==panels[0].rows for p in panels),'changed panel')
    for name in sorted(common):
        check([p.specs[name]['model']['seed'] for p in panels]==[42,43,44], 'initializations')
        # Only the answering model is reinitialized. The exact mask head is held fixed.
        specs=[{k:v for k,v in p.specs[name].items() if k!='model'} for p in panels]
        controls=[]
        for p in panels:
            model=p.specs[name]['model']
            extra={k:v for k,v in model.items() if k not in ('weights','seed','details')}
            if 'adapter_from' in model:
                # Compare training roles and initialization. Only per-seed parameter identities may change.
                from transfer_cue import endpoint
                donor,_=endpoint(model['weights'])
                recipient,_=endpoint(model['adapter_from'])
                stage=model['recipient']
                kind,mode=stage.split('_')
                check(donor['seed']==recipient['seed']==model['seed'] and
                      (donor['type'],donor['mode'],donor['head'],donor['input_mode'])==('t2','wide','p5','peak')
                      and recipient['type']==kind and recipient['mode']==mode and not recipient.get('head')
                      and (kind!='t3' or donor['parent_sha256']==recipient['parent_sha256']),
                      'unmatched transferred direction endpoints')
                extra.pop('composite')
                extra['adapter_from']=(stage,model['adapter_from']['step'])
            if 'details' in model:
                details=model['details']
                check(details['seed']==model['seed'] and set(details)=={'weights','seed'}
                      and details['weights']['step']==96 and model['weights']['step']==384,
                      'unmatched two-endpoint deployment')
                extra['details']=True
            controls.append(extra)
        check(specs[0]==specs[1]==specs[2] and controls[0]==controls[1]==controls[2], 'method drift')
        for group,base in panels[0].layout[name].items():
            for p in panels[1:]:
                check(all(base[t]==p.layout[name][group][t] for t in (
                      'idx','raw','score_sha','router_support_ids','llm_support_ids','a_sha256')),
                      'seed changed routing or evidence')
    reports=[p.result(draws=0) for p in panels]
    states=np.array([r['visibility'] for r in panels[0].rows])
    products=np.array([r['category'] for r in panels[0].rows])
    obs=[{n:_outcomes(p,n,r['thresholds'][n]) for n in common}
         for p,r in zip(panels,reports,strict=True)]
    results={}
    overlap=[]
    for a,b in pairs:
        check(a in common and b in common and a!=b,'unmatched seed contrast')
        result={}
        for key in fs._METRICS:
            vals=np.array([[r['arms'][n]['overall'][key]['numerator'] for r in reports] for n in (a,b)])
            series={}
            for label,x in (('base',vals[0]),('other',vals[1]),('difference',vals[1]-vals[0])):
                series[label]=dict(counts=x.tolist(),mean=float(x.mean()),range=[int(x.min()),int(x.max())])
            result[key]=series
            if key in ('visible_joint','normal_fpr','invisible_fpr','visible_recall','visible_type','visible_loc'):
                use=states==fs._METRICS[key]
                delta=np.array([(items[b].metrics[key].astype(int)-items[a].metrics[key].astype(int))[use]
                                for items in obs])
                check(np.array_equal(delta.sum(1),vals[1]-vals[0]),'paired seed count drift')
                overlap.append(dict(base=a,other=b,metric=key,**paired_seeds(delta,products[use],draws)))
        results[a+' -> '+b]=result
    return dict(split=panels[0].split,training_seeds=[42,43,44],n=len(panels[0].rows),
                sources=[p.sources for p in panels],pairs=results,overlap=overlap,draws=draws,seed=42)
