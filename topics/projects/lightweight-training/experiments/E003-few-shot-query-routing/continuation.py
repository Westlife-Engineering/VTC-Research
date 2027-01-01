"""Controls for repeated exposure and transfer of a continued adapter between layouts."""
import matrix as m
from engine import check


def matched_training(fits,seed):
    full=m.newfit('t3',seed,256,'full','',tag='full',fits=fits)
    single=[m.newfit('t3',seed,k,'wide','A',tag='single',fits=fits) for k in m.BUDGETS]
    return m.training_spec('Matched continuation on Full or single-support Wide',
        'Do the effects of 96 additional steps persist when the training layout is held dense or uses just A?',
        [[full],single])


def evaluate(fits,seed,*,include_single=True):
    name=lambda k,tag:f't3-k{k}-{tag}-s{seed}'
    def new(k,tag,model,mode='wide',which='AB'):
        return m.arm(k,'ct_'+tag,m.fitted(fits,model),mode,which)
    f=name(256,'full')
    result=[new(256,'full',f,'full','')]
    for k in m.BUDGETS:
        result += [new(k,'full_'+mode+'_'+w.lower(),f,mode,w)
                   for mode,w in (('wide','A'),('wide','AB'),('r2','AB'))]
        if include_single:
            result.extend(new(k,'single_'+w.lower(),name(k,'single'),'wide',w) for w in ('A','AB'))
            result.append(new(k,'wide_on_a',name(k,'wide_p0'),'wide','A'))
        for mode,other in (('wide','r2'),('r2','wide')):
            result.append(new(k,mode+'_on_'+other,name(k,mode+'_p0'),other))
            source,=[v for v in m.BUDGETS if v!=k]
            result.append(new(k,mode+'_from_'+str(source),name(source,mode+'_p0'),mode))
    check(len({a['name'] for a in result})==len(result),'duplicate continuation')
    return result


def specialists(fits,seed=42,*,controls=(('wide','AB'),('r2','AB'))):
    lanes=[]
    for k in m.BUDGETS:
        jobs=[]
        for mode,w in controls:
            base=fits[f't4-k{k}-{mode}_{w.lower()}-s{seed}']
            check(base['spec']['type']=='t4' and base['final']['step']==384,'wrong specialist')
            jobs.append(m.newfit('t4c',seed,k,mode,w,parent=base['path'],parent_sha256=base['final']['sha256']))
        lanes.append(jobs)
    spec=m.training_spec('Specialist repeated prefix',
        'With identical 480-step exposure and optimizer restart, what is the effect of using compressed rather than dense inputs in the first 384 steps?',lanes)
    spec['train']['trainable']='T4c uses its matching fixed T4 specialist. Update m512 only.'
    return spec


def cross_budget(specs):
    """Complete both routing directions at the opposite deployment length, without retraining."""
    result=[]
    for k in m.BUDGETS:
        other=16 if k==64 else 64
        for src,dst in (('wide','r2'),('r2','wide')):
            a=specs[f'k{k}.ct_{src}_from_{other}']
            base=specs[f'k{other}.t3_{src}_p0']
            check((a['mode'],a['which'],a['k'])==(src,'AB',k) and a['model']==base['model']
                  and a.get('position','p0')==base.get('position','p0')=='p0'
                  and not a.get('controls') and not a['model'].get('head'),'transfer weight or position')
            result.append(dict(a,mode=dst,name=a['name']+'_on_'+dst))
    return result


def second_only_training(fits,seed):
    """Train on the same 768 rows with only B used in retrieval. A remains in the LM input."""
    run=m.newfit('t3',seed,16,'wide','B',tag='second',fits=fits)
    return m.training_spec('Only B in the Wide K16 continuation search',
        'Does B alone explain the difference between training with AB and training with A?',[[run]])


def second_only_arms(fits,seed):
    name=f't3-k16-second-s{seed}'
    fit=fits[name]['spec']
    if any(fit.get(k)!=v for k,v in dict(seed=seed,k=16,mode='wide',which='B',
                                          position='p0',type='t3').items()) or fit.get('head'):
        raise ValueError('not B-only Wide continuation')
    return [m.arm(16,'ct_b_on_'+w.lower(),m.fitted(fits,name),'wide',w) for w in ('A','AB')]
