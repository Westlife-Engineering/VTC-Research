"""Paired visibility supervision. Each model request contains only one inspection view."""
from collections import Counter
import gzip
from hashlib import sha256
import math
from statistics import median
import time

import torch
from torch.nn import functional as F

from .data_audit import validate_pairs
from .data_build import key, require
from .data_controls import control
from .score_io import validate_question

SIDES = ('left', 'right')
ACTIVE = {'task': (), 'change': ('change',), 'stable': ('stable',),
          'both': ('change', 'stable'), 'permuted': ('change',)}


def grouped_pairs(rows):
    """Keep the locked order, reject cross-role, split bundles and invalid supervision."""
    require(rows and len(rows) % 8 == 0, 'expected complete eight-object bundles')
    role = rows[0]['left']['role']
    require(role in ('train', 'design'), 'invalid paired role')
    by_group = {r['group_id']: r for r in rows}
    require(len(by_group) == len(rows), 'repeated query group')
    validate_pairs(rows)
    for start in range(0, len(rows), 8):
        require(len({r['bundle_id'] for r in rows[start:start+8]}) == 1, 'split bundle')
    ids, banks = set(), {}
    for item in rows:
        require(item['field'] == 'vis', 'only visibility pairs are licensed by these labels')
        for side in SIDES:
            r = item[side]
            q = r['questions']['vis']
            validate_question(r, 'vis', q)
            require(r['group_id'] == r['object_id'] == item['group_id'] and r['role'] == role,
                    'object or role mismatch')
            require(r['view_id'] not in ids and q['question_id'] == key('v1', r['view_id'], 'vis'),
                    'duplicate or misidentified view')
            ids.add(r['view_id'])
            require(r['support_role'] == ('train' if role == 'train' else 'bank')
                    and set(by_group).isdisjoint(r['support_group_ids']), 'support leakage')
            refs = tuple(r['support_view_ids'])
            cell = (r['category'], r['camera'])
            require(len(set(refs)) == 2 and banks.setdefault(cell, refs) == refs, 'support drift')
            require((r['mask_pixels'] > 0) == (r['visibility'] == 'visible'), 'visibility drift')
            if r['visibility'] == 'invisible':
                require(r['positive_sibling'] and r['mask_sha256'] is None, 'unverified invisible view')
    return rows


def flat_views(rows, reverse=False):
    """Flatten after slicing by object, e.g. for host.prepare or learn.evaluate."""
    views = [pair[side] for pair in rows for side in SIDES]
    if reverse:
        require(all(v['role'] == 'design' for v in views), 'reversal for validation only')
        return [control(v, 'pair_dev_rev') for v in views]
    return views


def _semantic(logits, q):
    order = [q['option_ids'][letter] for letter in q['letters']]
    require(logits.shape == (2,) and sorted(order) == ['No', 'Yes'], 'expected binary option logits')
    return logits[[order.index('Yes'), order.index('No')]].float()


def pair_losses(left, right, a, b, gamma=1., balance='natural'):
    """Task mean for this object plus one applicable auxiliary term. Both sides stay live."""
    x, y = _semantic(a, left['questions']['vis']), _semantic(b, right['questions']['vis'])
    state = left['visibility'], right['visibility']
    targets = [int(v != 'visible') for v in state]
    logp = torch.stack([x, y]).log_softmax(-1)
    if balance == 'natural':
        ce = -(logp[0, targets[0]] + logp[1, targets[1]]) * 0.5
    else:
        # Every complete 8-piece bundle is 4 visible, 4 invisible and 8 normal views.
        # Exact mean weight 1 in both arms. Do not renormalize within an object.
        require(balance in ('binary','panel'), 'unknown view balance')
        coeff = dict(visible=2., invisible=2./3., normal=2./3.) if balance=='binary' else dict(
            visible=2.,invisible=1.,normal=0.5)
        ce = -0.5 * (coeff[state[0]]*logp[0,targets[0]] + coeff[state[1]]*logp[1,targets[1]])
    if set(state) == {'visible', 'invisible'}:
        first, second = (x, y) if state[0] == 'visible' else (y, x)
        diff = (first[0] - first[1]) - (second[0] - second[1])
        return ce, 'change', F.relu(gamma - diff)
    require(state == ('normal', 'normal') and left['object_id'] == right['object_id'],
            'Stable applies only to verified normal views of the same object')
    logmean = torch.logaddexp(logp[0], logp[1]) - math.log(2)
    return ce, 'stable', 0.5 * (logp.exp() * (logp - logmean)).sum()


def _examples(batch, mode):
    groups = {pair['group_id']: pair for pair in batch}
    for pair in batch:
        other = pair
        if mode == 'permuted' and pair['relation'] == 'change':
            other = groups[pair['permuted_group_id']]
        yield pair['left'], other['right']


def _weights(c, step, total):
    mode = c['pair_mode']
    schedule = c.get('pair_schedule', 'fixed')
    require(schedule in ('fixed', 'linear'), 'unknown pair schedule')
    scale = 1. if schedule == 'fixed' or total == 1 else 2. * step / (total - 1)
    weights = dict(change=0., stable=0.)
    for name in ACTIVE[mode]:
        w = c['pair_weights'][name]
        require(math.isfinite(w) and 0 < w <= 1, 'invalid or missing probe weight')
        weights[name] = scale * w
    return weights


def _probe_stats(gradients):
    norms = {k: float(g.norm()) for k, g in gradients.items()}
    require(all(math.isfinite(g) for g in norms.values()), 'nonfinite probe gradient')
    cosines = {}
    for name in ('change', 'stable'):
        if norms['task'] and norms[name]:
            x, y = gradients['task'].flatten(), gradients[name].flatten()
            cosines[name] = float(F.cosine_similarity(x, y, dim=0))
        else:
            cosines[name] = None
    return dict(norms=norms, task_cosine=cosines)


def _scales(history, terms, beta):
    require(terms and len(set(terms)) == len(terms) and set(terms) <= {'change', 'stable'},
            'invalid probe term list')
    require(math.isfinite(beta) and beta > 0, 'invalid probe budget')
    weights, counts, medians = {}, {}, {}
    for name in ['task', *terms]:
        valid = [r['norms'][name] for r in history if r['norms'][name] > 0]
        counts[name] = len(valid)
        medians[name] = median(valid) if valid else None
    for name in terms:
        if medians[name] and medians['task']:
            weights[name] = min(1., beta * medians['task'] / (len(terms) * (medians[name] + 1e-8)))
    return dict(pair_weights=weights, probe_valid=counts, probe_medians=medians,
                probe_terms=terms, beta=beta, probe_batches=len(history))


def _update(host, model, batch, c, step, weights, audit):
    from .learn import inputs, slot_info
    from .worker import dump
    counts = Counter(p['relation'] for p in batch)
    counts['task'] = len(batch)
    if c.get('balance','natural') != 'natural':
        n=len(batch)
        states=Counter(v[s]['visibility'] for v in batch for s in SIDES)
        require(states==Counter(visible=n//2,invisible=n//2,normal=n),'unbalanced view bundle')
    totals = Counter()
    probe = c['pair_mode'] == 'probe'
    if probe:
        grads = {k: torch.zeros_like(model.up.weight) for k in ('task', 'change', 'stable')}
    for left, right in _examples(batch, c['pair_mode']):
        scores = []
        for side, view in zip(SIDES, (left, right), strict=True):
            routes = host.images(view, c['slots'], must_hit=c.get('require_cache', True))
            slots = inputs(routes, c['routes'][0], c['k'], c)
            q = view['questions']['vis']
            packed = host.pack(slots, q, model)
            option = host.logits([packed])[0, packed[2]]
            scores.append(option)
            dump(audit, dict(step=step, source_group=left['group_id'], side=side,
                             group_id=view['group_id'], view_id=view['view_id'], qid=q['question_id'],
                             supports=[view['support_view_ids'][j] for j in c['slots']],
                             length=len(packed[0]), slots=slot_info(slots),
                             order=list(q['option_ids'].values()), logits=option.detach().tolist()))
            del packed, option, routes, slots
        ce, kind, aux = pair_losses(left, right, *scores, gamma=c.get('gamma', 1.), balance=c.get('balance','natural'))
        ce = ce / counts['task']
        aux = aux / counts[kind]
        if probe:
            grads['task'].add_(torch.autograd.grad(ce, model.up.weight, retain_graph=True)[0])
            grads[kind].add_(torch.autograd.grad(aux, model.up.weight)[0])
        else:
            (ce + weights[kind] * aux).backward()
        totals['task'] += float(ce.detach())
        totals[kind] += float(aux.detach())
        del scores, ce, aux
    stats = dict(ce=totals['task'], change=totals['change'], stable=totals['stable'],
                 effective=dict(counts), weights=weights)
    if probe:
        stats.update(_probe_stats(grads))
    return stats


def train_pairs(host, rows, c, out, start):
    """One complete camera-balanced block per update by default, one forward per view."""
    from .learn import frozen_init, model_hash, save
    from .locks import digest
    from .worker import dump, note, optimizer, put, restore

    rows = grouped_pairs(rows)
    update = _update
    terms = ['change', 'stable']
    if 'pair_fields' in c:
        from . import pair_objectives
        rows = pair_objectives.prepare(rows, c)
        update, terms = pair_objectives.update, ['change']
    else:
        require(c['action'] == 'train' and c['fields'] == ['vis'] and rows[0]['left']['role'] == 'train',
                'paired training requires train-only visibility records')
    require(len(c['routes']) == 1 and not c.get('budgets') and c.get('stride', 1) == 1,
            'one fixed route, fixed budget, contiguous complete bundles')
    mode = c['pair_mode']
    probe = mode == 'probe'
    require(probe or mode in ACTIVE, 'unknown pair mode')
    require(math.isfinite(c.get('gamma', 1.)) and c.get('gamma', 1.) > 0, 'invalid margin')
    n = c['objects_per_step']
    require(n > 0 and n % 8 == 0 and len(rows) % n == 0, 'incomplete optimizer batch')
    epochs = c.get('epochs', 1)
    batches = len(rows) // n
    total = 0 if probe else batches * epochs
    target = c.get('probe_steps', 3) if probe else total
    require(0 < target and (not probe or target <= batches), 'invalid step count')
    model = frozen_init(c, host).train()
    opt, sched = optimizer(model, c['lr'])
    initial = model_hash(model)
    versions = [p._version for p in host.model.parameters()]
    order = [dict(group_id=r['group_id'], right_control=r['permuted_group_id'],
                  views=[r[side]['view_id'] for side in SIDES]) for r in rows]
    # Keep the exposure hash comparable between ablations, and bind optimizer state to its objective.
    put(out, 'exposure.json', order)
    params = ('arch', 'feature', 'control', 'init_sha256', 'seed', 'side', 'taps', 'slots',
              'ref_k', 'k', 'fields', 'routes', 'lr', 'math_lm', 'objects_per_step', 'epochs',
              'manifests', 'model_revision', 'pair_mode', 'pair_weights', 'pair_schedule',
              'gamma', 'probe_steps', 'probe_terms', 'beta', 'balance')
    stream = {k: c.get(k) for k in params}
    stream.update(exposure=digest(out/'exposure.json'), kernel=digest(__file__))
    if 'pair_fields' in c:
        stream.update(pair_objectives.stream_info(rows, c))
    put(out, 'stream.json', stream)
    sid = digest(out/'stream.json')
    first = 0
    if c.get('resume'):
        require(not probe and digest(c['resume']) == c['resume_sha256'], 'invalid resume file')
        state = torch.load(c['resume'], map_location='cpu', weights_only=False)
        require(state['stream'] == sid and 0 < state['step'] < total, 'resume objective or order drift')
        restore(state, model, opt, sched)
        first = state['step']
        del state
    else:
        save(out, model, opt, sched, 0, sid)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    note(pair_mode=mode, trainable=trainable, stream=sid, initial=initial,
         initial_step=first, total_steps=total, batches=target)
    history = []
    step = first
    begin = time.monotonic()
    with (out/'updates.jsonl').open('x') as log, gzip.open(out/'inputs.jsonl.gz', 'xt', compresslevel=1) as audit:
        for t in range(first, target):
            off = (t % batches) * n
            opt.zero_grad(set_to_none=True)
            weights = {} if probe else _weights(c, t, total)
            stats = update(host, model, rows[off:off+n], c, t, weights, audit)
            require(all(p.grad is None for p in host.model.parameters()), 'unexpected host gradient')
            if not probe:
                grad = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True))
                up = float(model.up.weight.grad.norm())
                require(grad > 0 and up > 0, 'zero gradient')
                stats.update(grad=grad, up=up, down=float(model.down.weight.grad.norm()),
                             lr=opt.param_groups[0]['lr'])
                opt.step()
                sched.step()
                step += 1
            stats.update(batch=t, step=step, elapsed=time.monotonic() - start)
            dump(log, stats)
            log.flush()
            history.append(stats)
            if probe or t == first or step % 4 == 0:
                note(**stats)
            if not probe and (step in c.get('save_steps', [total//2]) or
                              step % c.get('checkpoint_interval', 96) == 0):
                save(out, model, opt, sched, step, sid)
            if time.monotonic() - start >= c['soft_limit']:
                break
    extra = {}
    if probe:
        require(model_hash(model) == initial and all(p.grad is None for p in model.parameters()),
                'probe cannot change parameters')
        extra = _scales(history, c.get('probe_terms', terms), c.get('beta', 0.3))
    else:
        save(out, model, opt, sched, step, sid)
    require(versions == [p._version for p in host.model.parameters()], 'mutated frozen host')
    require(all(torch.isfinite(p).all() for p in model.parameters()), 'nonfinite model')
    return dict(complete=(first + len(history) == target), step=step, initial_step=first, total_steps=total,
                pair_mode=mode, trainable=trainable, arch=model.name, model_hash=model_hash(model),
                stream=sid, exposure=stream['exposure'], optimizer_s=time.monotonic()-begin,
                training_routes={c['routes'][0]: 2 * n * len(history)},
                mean_ce=sum(v['ce'] for v in history)/len(history), teacher_calls=0, **extra)


def pair_metrics(rows, predictions, reverse_predictions=None):
    """One eval arm keyed by question ID. No development-derived thresholding or fitting."""
    rows = grouped_pairs(rows)
    require(rows[0]['left']['role'] == 'design', 'pair metrics require development only')
    arms = set()
    orders = []
    for reverse, preds in enumerate((predictions, reverse_predictions)):
        if preds is None:
            require(reverse == 1, 'missing original predictions')
            break
        views = flat_views(rows, reverse=bool(reverse))
        require(set(preds) == {v['questions']['vis']['question_id'] for v in views},
                'unexpected validation coverage')
        scored = []
        for view in views:
            q = view['questions']['vis']
            qid = q['question_id']
            pred = preds[qid]
            support = pred['support_view_ids']
            require(1 <= len(support) <= 2 and support == view['support_view_ids'][:len(support)]
                    and pred['question_id'] == qid and pred['field'] == 'vis'
                    and pred['view_id'] == view['view_id'] and pred['group_id'] == view['group_id']
                    and pred['prompt_sha256'] == sha256(q['prompt'].encode()).hexdigest()
                    and pred['target'] == q['target'], 'prediction or support mismatch')
            arms.add((pred['adapter'], pred['route'], len(support)))
            require(len(pred['logits']) == 2 and all(math.isfinite(i) for i in pred['logits']),
                    'invalid option logits')
            best = q['letters'][max(range(2), key=pred['logits'].__getitem__)]
            scored.append({k: q['option_ids'].get(ans, 'invalid')
                           for k, ans in [('first', pred['pred']), ('constrained', best)]})
        orders.append(scored)
    require(len(arms) == 1, 'mixed arms')
    adapter, route, shot = arms.pop()
    output = dict(adapter=adapter, route=route, shot=shot, orders=len(orders), groups=len(rows))
    for mode in ('first', 'constrained'):
        counts = Counter()
        for i, pair in enumerate(rows):
            correct = []
            for side, index in zip(SIDES, (2*i, 2*i+1), strict=True):
                view = pair[side]
                state = view['visibility']
                truth = 'Yes' if state == 'visible' else 'No'
                answers = [order[index][mode] for order in orders]
                correct.append(all(a == truth for a in answers))
                counts['invalid'] += answers.count('invalid')
                counts['views'] += 1
                counts['requests'] += len(answers)
                counts['different_answer'] += int(len(set(answers)) > 1)
                categories = [state]
                if state == 'visible' and view['mask_pixels'] * 400 < 1024**2:
                    categories.append('tiny')
                for category in categories:
                    counts[category + '_n'] += len(answers)
                    counts[category + '_yes'] += answers.count('Yes')
                    counts[category + '_invalid'] += answers.count('invalid')
            prefix = pair['relation']
            counts[prefix + '_groups'] += 1
            counts[prefix + '_all_correct'] += int(all(correct))
        metrics = dict(counts)
        for state in ('visible', 'tiny', 'normal', 'invisible'):
            suffix = 'recall' if state in ('visible', 'tiny') else 'fpr'
            n = counts[state + '_n']
            metrics[state + '_' + suffix] = counts[state + '_yes'] / n if n else None
        for relation in ('change', 'stable'):
            metrics[relation + '_success'] = counts[relation + '_all_correct'] / counts[relation + '_groups']
        output[mode] = metrics
    return output
