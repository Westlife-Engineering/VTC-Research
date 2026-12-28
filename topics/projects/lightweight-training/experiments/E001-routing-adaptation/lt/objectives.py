"""Train-only supervision for the separation of alarms, concrete choices and binding."""
from __future__ import annotations

from hashlib import sha256
import math
from statistics import median

import torch
from torch.nn import functional as F

NONE = 'no-visible-defect'
SINGLES = ['vis', 'type', 'loc']
ATTR = ('type', 'loc')
FACTORS = ('conditional', 'winner', 'agreement')
EXTRA = ('repeat_type', 'repeat_loc', 'binding')
TRANSFER = ('vis_teacher','attr_teacher','directed','direct_truth')


def shifted(q):
    """Rotate the menu by one, leave the question and the true meaning unchanged."""
    letters = list(q['letters'])
    stem, *options, end = q['prompt'].splitlines()
    assert options == [f"{l}. {q['options'][l]}" for l in letters]
    assert len(options) >= 2
    other = letters[1:] + letters[:1]
    r = dict(q)
    for key in ('options', 'option_ids'):
        r[key] = {l:q[key][k] for l,k in zip(letters,other,strict=True)}
    r['target'] = (q['target']-1) % len(letters)
    r['answer'] = letters[r['target']]
    assert r['option_ids'][r['answer']] == r['semantic_answer']
    r['prompt'] = '\n'.join([stem, *[f"{l}. {r['options'][l]}" for l in letters], end])
    r['question_id'] = sha256((q['question_id']+'/rotate-one/'+r['prompt']).encode()).hexdigest()
    return r


def _items(q):
    ids = [q['option_ids'][l] for l in q['letters']]
    assert len(ids) == len(set(ids)) and ids[q['target']] == q['semantic_answer']
    return ids


def decompose(x, q):
    """The exact Bernoulli/conditional partition and two contrasts against the null option."""
    ids = _items(q)
    assert x.ndim == 1 and x.numel()==len(ids) and NONE in ids
    target, null = q['target'], ids.index(NONE)
    non_null = torch.cat((x[:null],x[null+1:]))
    best = non_null.amax()
    strongest = best - x[null]
    gate = non_null.logsumexp(0) - x[null]
    if target != null:
        cond = -non_null.log_softmax(0)[target-int(target>null)]
        bern = F.softplus(-gate)
        margin = F.softplus(x[null]-x[target])
    else:
        cond = None
        bern = F.softplus(gate)
        margin = F.softplus(strongest)
    return bern, cond, strongest, margin


def js_bernoulli(contrasts):
    """Generalized Jensen-Shannon divergence. All three distributions receive gradients."""
    v = torch.stack(contrasts)
    logp = torch.stack([F.logsigmoid(-v),F.logsigmoid(v)],dim=1)
    log_mixture = logp.logsumexp(0) - math.log(len(v))
    return (logp.exp() * (logp-log_mixture)).sum(1).mean()


def factors(candidates, questions):
    """Return per-object losses. Conditional supervision exists only for visible objects."""
    assert set(candidates)==set(questions)==set(SINGLES)
    vis = _items(questions['vis'])
    assert set(vis)=={'Yes','No'} and candidates['vis'].shape==(2,)
    positive = questions['vis']['semantic_answer']=='Yes'
    contrasts = [candidates['vis'][vis.index('Yes')]-candidates['vis'][vis.index('No')]]
    conditional, winner = [], []
    for key in ATTR:
        _, cond, strongest, margin = decompose(candidates[key],questions[key])
        assert positive == (cond is not None), 'inconsistent single-field labels'
        if positive:
            conditional.append(cond)
        winner.append(margin)
        contrasts.append(strongest)
    return dict(conditional=torch.stack(conditional).mean() if positive else None,
                winner=torch.stack(winner).mean(), agreement=js_bernoulli(contrasts))


def transfer(candidates,questions):
    """Detached soft targets. Forward prediction never receives any extra field."""
    ids=_items(questions['vis'])
    assert set(ids)=={'Yes','No'}
    v=candidates['vis'][ids.index('Yes')]-candidates['vis'][ids.index('No')]
    positive=questions['vis']['semantic_answer']=='Yes'
    a=[]
    for f in ATTR:
        assert (questions[f]['semantic_answer']!=NONE)==positive
        a.append(decompose(candidates[f],questions[f])[2])
    a=torch.stack(a)

    def kl(target,student):
        target=target.detach()
        # KL of two Bernoullis, parametrized by log-odds.
        return target.sigmoid()*(target-student)+F.softplus(student)-F.softplus(target)

    from_vis=kl(v,a).mean()
    from_attr=kl(a,v).mean()
    return dict(vis_teacher=from_vis,attr_teacher=from_attr,
                directed=from_vis if positive else from_attr,
                direct_truth=F.softplus(-a).mean() if positive else F.softplus(v))


def factor_set(names):
    return TRANSFER if names[0] in TRANSFER else FACTORS


def terms(c):
    active = tuple(c['auxiliary'])
    assert active and len(set(active))==len(active)
    assert set(active) <= set(FACTORS) or (len(active)==1 and active[0] in EXTRA+TRANSFER)
    assert c['fields']==SINGLES and c['action']=='train'
    return active


def supplement(qs, name):
    if name=='binding':
        return qs['binding']
    assert name in ('repeat_type','repeat_loc')
    return shifted(qs[name.removeprefix('repeat_')])


def batch_counts(rows, batch, names):
    n=len(batch)
    visible=0
    for b in batch:
        row=rows[b['i']]
        assert row['role']=='train' and row['support_role']=='train'
        assert row['visibility'] in ('normal','invisible','visible')
        assert (row['questions']['vis']['semantic_answer']=='Yes') == (row['visibility']=='visible')
        visible+=int(row['visibility']=='visible')
    return {name:visible if name=='conditional' else n for name in names}


def extra_loss(host, model, slots, q):
    packed = host.pack(slots, q, model)
    choices=host.logits([packed])[0,packed[2]]
    assert choices.shape==(len(_items(q)),)
    return -choices.log_softmax(0)[q['target']], dict(question_id=q['question_id'], length=len(packed[0]),
               prompt_sha256=sha256(q['prompt'].encode()).hexdigest(), order=_items(q), target=q['target'])


def objective(host, model, slots, row, c, examples, logits, ce, denom, weights):
    assert len(examples)==3
    task = ce.mean()
    active = terms(c)
    audit={}
    if active[0] in EXTRA:
        name=active[0]
        extra, audit['extra']=extra_loss(host,model,slots,supplement(row['questions'],name))
        aux = {name:extra}
    else:
        xs={k:x[p[2]] for k,x,(p,q) in zip(SINGLES,logits,examples,strict=True)}
        build=transfer if active[0] in TRANSFER else factors
        aux=build(xs,{k:row['questions'][k] for k in SINGLES})
    assert set(weights)==set(denom)==set(active)
    parts = {}
    loss = task
    for name in active:
        value=aux[name]
        if value is None:
            assert name=='conditional'
            parts[name] = None
            continue
        assert denom[name]>0
        loss=loss+weights[name]*(c['objects_per_step']/denom[name])*value
        parts[name] = float(value.detach())
    audit['auxiliary']=parts
    audit['objective']=float(loss.detach())
    return loss,audit


def factors_probe(host, model, rows, order, c):
    """Same three full, unmodified initial batches for all branches. No optimizer step here."""
    from .learn import inputs
    from .worker import task_ce
    n=c['objects_per_step']
    batches=c.get('probe_steps',3)
    names=list(factor_set(terms(c)))
    assert 0<batches<=len(order)//n
    logs=[]
    w=model.up.weight
    for b in range(batches):
        batch=order[b*n:(b+1)*n]
        counts=batch_counts(rows,batch,names)
        sums={k:torch.zeros_like(w) for k in ['task',*names]}
        for item in batch:
            row=rows[item['i']]
            routes=host.images(row,c['slots'],must_hit=c.get('require_cache',True))
            slots=inputs(routes,item['route'],item['k'],c)
            qs={k:row['questions'][k] for k in SINGLES}
            ex=[(host.pack(slots,q,model),q) for q in qs.values()]
            logits=host.logits([p for p,q in ex])
            task=task_ce(logits,ex).mean()
            scores={k:x[p[2]] for k,x,(p,q) in zip(SINGLES,logits,ex,strict=True)}
            vals=(transfer if names[0] in TRANSFER else factors)(scores,qs)
            values=[('task',task/n)]+[(k,vals[k]/counts[k]) for k in names if vals[k] is not None]
            for j,(name,value) in enumerate(values):
                sums[name].add_(torch.autograd.grad(value,w,retain_graph=j+1<len(values))[0])
            del slots,ex,logits,task,vals,scores,values,value
        assert all(p.grad is None for p in model.parameters())
        norms={k:float(v.norm()) for k,v in sums.items()}
        assert all(math.isfinite(v) for v in norms.values())
        cosines={k:float(F.cosine_similarity(sums['task'].flatten(),sums[k].flatten(),dim=0))
                 for k in names if norms[k] and norms['task']}
        logs.append(dict(batch=b,counts=counts,norms=norms,cosines=cosines))
    return logs


def scales(history,beta,names=FACTORS):
    assert math.isfinite(beta) and beta>0
    g={k:median([r['norms'][k] for r in history if r['norms'][k]>0]) for k in ['task',*names]}
    assert all(math.isfinite(v) and v>0 for v in g.values())
    # The four directional teachers are mutually exclusive, never added together.
    divisor=1 if tuple(names)==TRANSFER else len(names)
    weights={k:min(1.,beta*g['task']/(divisor*(g[k]+1e-8))) for k in names}
    return dict(grad_medians=g,beta=beta,all_weights=weights)


def prepare_objective(host, model, rows, order, c, out, exposure):
    """Bind the objective and exposure to the saved state, including the gradient scale receipt."""
    from .worker import put,note
    from .learn import model_hash
    from .locks import digest
    names=terms(c)
    assert len(order)%c['objects_per_step']==0
    initial=model_hash(model)
    if names[0] in EXTRA:
        # All answers have equal weight with respect to each single question, including the extra one.
        weights={names[0]:1./3.}
        receipt=dict(fixed='equal to one single-field task question')
    else:
        history=factors_probe(host,model,rows,order,c)
        receipt=scales(history,c.get('beta',0.3),factor_set(names))
        receipt['probe']=history
        weights={k:receipt['all_weights'][k] for k in names}
    assert model_hash(model)==initial
    params=('seed','arch','feature','control','init_sha256','manifests','fields','lr','taps','side','slots',
            'k','budgets','routes','ref_k','objects_per_step','model_revision','epochs','deterministic')
    rec=dict(protocol={k:c.get(k) for k in params},exposure=exposure,initial=initial,
             code=digest(__file__),active=list(names),weights=weights,**receipt)
    put(out,'objective.json',rec)
    note(auxiliary=list(names),weights=weights,initial=initial,probe_batches=len(receipt.get('probe',[])))
    return weights,digest(out/'objective.json')
