"""Audit matched E003 dev1 B3 quality, B1/B4 replay, timing, and routing evidence."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from math import isclose, isfinite
import os
from pathlib import Path
from uuid import uuid4

from timing_results import digest, distribution, read, require


SINGLES = ('vis', 'type', 'loc')
FIELDS = (*SINGLES, 'binding')
DEV = ('dev1.jsonl', 'dev1-main.jsonl', 'dev1-router.jsonl')
FOUR_DEV = ('dev1.jsonl','dev1-seed42-main.jsonl','dev1-seed42-router.jsonl','dev1-seed42-4shot-router.jsonl')
BUDGETS = (16, 64)
HOST_FIELDS = ('qwen', 'torch', 'cuda', 'bf16', 'attention', 'side', 'taps')


def records(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as source:
        for line in source:
            yield json.loads(line)


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def hash_value(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def indexed(rows, key, label):
    result = {}
    for row in rows:
        idx = key(row)
        require(idx not in result, f'duplicate {label}: {idx}')
        result[idx] = row
    return result


def workers(attempt, module):
    config = read(attempt/'config.json')
    require(read(attempt/'dispatch.json')['passed'], f'unaccepted attempt: {attempt}')
    accepted = []
    for worker in sorted(attempt.glob('worker-*')):
        resolved = read(worker/'resolved.json')
        job = resolved['job']
        if job['module'] != module:
            continue
        receipt = read(worker/'dispatch.json')
        require(receipt['accepted'] and receipt['rc'] == 0 and not (worker/'error.json').exists() and
                resolved['parent_config'] == digest(attempt/'config.json'), f'unaccepted worker or config drift: {worker}')
        require(job in config['spec']['jobs'], f'resolved job absent from attempt: {worker}')
        host = read(worker/'host.json')
        done = read(worker/'done.json')
        require(resolved['uuid'] == host['device']['uuid'] == done['device_end']['uuid'], 'worker hardware drift')
        protocol = {k:host[k] for k in HOST_FIELDS}
        require(protocol['bf16'] is True and protocol['attention'] == 'SDPA' and protocol['side'] == 448 and
                protocol['taps'] == [16], f'unsupported host protocol: {worker}')
        accepted.append(dict(path=worker, job=job, config=config, done=done, host=protocol))
    require(accepted, f'no {module} worker: {attempt}')
    return accepted


def same_protocol(base, other):
    a, b = base['config'], other['config']
    require(base['host'] == other['host'] and all(a[k] == b[k] for k in ('e001','model','data','model_lock')),
            f'host, parent source, data or model drift: {other["path"]}')


def locked_manifests(worker, directory, names):
    pinned = worker['config']['manifests']
    for name in names:
        require(name in pinned and pinned[name] == digest(directory/name), f'manifest drift or missing lock: {name}')


def timing_files(job):
    warmup=('train64.jsonl','train64-main.jsonl','train64-router.jsonl')
    if any('D' in a['which'] for a in job['arms']):
        return FOUR_DEV+warmup+('train64-4shot-warmup.jsonl',)
    return DEV+warmup


def dev_panel(directory, four=False):
    base, main, router = [indexed(records(directory/name),lambda r:r['group_id'],name) for name in DEV]
    require(base.keys() == main.keys() == router.keys() and len(main) == 192, 'dev1 group denominator')
    if four:
        require(all(digest(directory/a) == digest(directory/b) for a,b in zip(DEV,FOUR_DEV)),
                'seed-42 four-support base manifest drift')
    extra = indexed(records(directory/FOUR_DEV[-1]),lambda r:r['group_id'],FOUR_DEV[-1]) if four else {}
    require(not four or extra.keys() == main.keys(), 'four-support denominator')
    result = {}
    for gid, sample in main.items():
        link = router[gid]
        expanded = extra.get(gid,link)
        fixed = ('view_id','image','image_sha256','camera','category','visibility','questions')
        require(all(sample[k] == base[gid][k] for k in fixed) and sample['role'] == base[gid]['role'] == 'design',
                f'dev1 source drift: {gid}')
        require(link['seed'] == expanded['seed'] == 42 and sample['view_id'] == link['view_id'] == expanded['view_id'] and
                sample['support_view_ids'] == link['llm_support_ids'] == expanded['llm_support_ids'] ==
                link['router_support_ids'][:1] == expanded['router_support_ids'][:1] and
                base[gid]['support_view_ids'] == link['router_support_ids'] == expanded['router_support_ids'][:2] and
                sample['support_sha256s'] == link['router_support_sha256s'][:1] and
                base[gid]['support_sha256s'] == link['router_support_sha256s'] == expanded['router_support_sha256s'][:2] and
                len(expanded['router_support_ids']) == (4 if four else 2) == len(set(expanded['router_support_ids'])),
                f'dev1 support drift: {gid}')
        result[gid] = dict(sample, router_ids=expanded['router_support_ids'])
    require(Counter(r['visibility'] for r in result.values()) == {'visible':96,'normal':48,'invisible':48} and
            len({r['view_id'] for r in result.values()}) == len(result) and
            len({r['questions'][f]['question_id'] for r in result.values() for f in FIELDS}) == len(result)*len(FIELDS),
            'dev1 strata or unique identities')
    return result


def check_ready(worker, module):
    job = worker['job']
    require(job['split'] == 'dev1' and job.get('support_seed',42) == 42 and not job.get('reorder',False),
            f'{module} must use unchanged dev1 prompts and seed-42 supports: {worker["path"]}')


def arm_identity(arm):
    return (arm['name'], arm['k'], arm.get('mode','wide'), arm.get('which','AB'), arm.get('position','p0'),
            arm.get('weight',.25), arm.get('controls',{}), arm['model'], arm.get('router_head'))


def resolved_arms(worker):
    specs = indexed(worker['job']['arms'],lambda a:a['name'],'arm configuration')
    runtime = indexed(read(worker['path']/'arms.json'),lambda a:a['name'],'runtime arm')
    require(specs.keys() == runtime.keys() and specs, 'runtime arm roster')
    for name, arm in specs.items():
        declared = arm_identity(arm)
        effective = arm_identity(runtime[name])
        checkpoint = arm['model'].get('weights')
        model_hash = checkpoint['weights'] if checkpoint else hashlib.sha256(b'').hexdigest()
        if 'adapter_from' in arm['model']:
            model_hash = arm['model']['composite']
        router_hash = arm.get('router_head',{}).get('weights')
        detail_hash = arm['model'].get('details',{}).get('weights',{}).get('weights')
        require(runtime[name].get('detail_weights') == detail_hash,f'detail checkpoint drift: {name}')
        require(bool(arm['model'].get('native')) == (checkpoint is None) and
                declared[:-2] == effective[:-2] and runtime[name]['model'] == model_hash and
                runtime[name]['head'] == arm['model'].get('head') and runtime[name]['route_head'] == router_hash,
                f'loaded arm settings or weight digest drift: {name}')
    return specs, runtime


def grid(idx, k):
    require(len(idx) == k and idx == sorted(set(idx)) and all(type(i) is int and 0 <= i < 256 for i in idx),
            'raster selection drift')


def spans_16_k(spans, k, length):
    require(len(spans) == 2, 'wrong number of visual slots')
    (a,b),(c,d) = spans
    require(0 < a < b <= c < d < length and (b-a,d-c) == (16,k), 'visual slot span or length drift')


def validate_decision(first, logits, option_count, tokens=None):
    require(type(first) is int and first >= 0 and len(logits) == option_count >= 2 and all(isfinite(x) for x in logits),
            'invalid greedy decision or candidate logits')
    if tokens is not None and first in tokens:
        require(logits[tokens.index(first)] == max(logits), 'greedy first ID fails candidate maximum')


def check_prompt(row, sample, q, field):
    options = [q['option_ids'][c] for c in q['letters']]
    require((row['group_id'],row['view_id'],row['question_id'],row['field']) ==
            (sample['group_id'],sample['view_id'],q['question_id'],field) and
            row['target'] == q['target'] and row['option_order'] == options and row['prompt_sha256'] == sha(q['prompt']),
            f'question or options drift: {q["question_id"]}')
    tokens = row['option_token_ids']
    require(len(tokens) == len(options) == len(set(tokens)) and all(type(t) is int and t >= 0 for t in tokens),
            f'option token IDs invalid: {q["question_id"]}')
    validate_decision(row['first_id'],row['logits'],len(tokens),tokens)
    require((row['first_id'] in tokens) == (row['pred'] in q['letters']), f'first ID/letter validity drift: {q["question_id"]}')
    if row['pred'] in q['letters']:
        require(row['first_id'] == tokens[q['letters'].index(row['pred'])], f'decoded first choice drift: {q["question_id"]}')
    if 'answer' in row:
        require(row['answer'] == q['option_ids'].get(row['pred']), f'decoded semantic answer drift: {q["question_id"]}')


def load_quality(worker, panel):
    check_ready(worker,'quality')
    path, job, done = worker['path'], worker['job'], worker['done']
    require(job['action'] == 'evaluate' and 'B3' in job['decoder'] and 'vis/type/loc' in job['decoder'],
            f'quality batch contract: {path}')
    specs, runtime = resolved_arms(worker)
    layouts = indexed(records(path/'layouts.jsonl.gz'),lambda r:(r['arm'],r['group_id']),'quality layout')
    decisions = indexed(records(path/'pred.jsonl'),lambda r:(r['route'],r['group_id'],r['field']),'quality decision')
    expected = len(specs)*len(panel)
    require(len(layouts) == done['layouts'] == expected and len(decisions) == done['questions'] == expected*3 and
            done['n_arms'] == len(specs), f'quality denominator: {path}')
    result = {}
    for name, arm in specs.items():
        selected = {}
        k = arm['k']
        for gid, row in panel.items():
            layout = layouts[name,gid]
            ids = [row['router_ids'][ord(c)-65] for c in arm.get('which','AB')]
            require(layout['view_id'] == row['view_id'] and layout['router_support_ids'] == ids and
                    layout['llm_support_ids'] == row['support_view_ids'] and
                    layout['shot'] == len(set(ids + row['support_view_ids'])), f'quality support mismatch: {name}/{gid}')
            grid(layout['idx'], k)
            require(len(layout['grid_coords']) == 3 and all(len(axis) == k for axis in layout['grid_coords']) and
                    all(hash_value(layout[h]) for h in ('raw','adapted','final','a_sha256','input_sha256','logits_sha256')),
                    f'quality layout/tensor receipt: {name}/{gid}')
            pred = {}
            for field in SINGLES:
                decision = decisions[name,gid,field]
                check_prompt(decision,row,row['questions'][field],field)
                spans_16_k(decision['spans'],k,decision['length'])
                require(decision['layout_id'] == layout['layout_id'] and decision['kq'] == k and decision['kr'] == [16] and
                        decision['support_view_ids'] == layout['llm_support_ids'] and decision['generated'] == 1 and
                        decision['kextra'] == 0 and hash_value(decision['positions']), f'quality slot drift: {name}/{gid}/{field}')
                if 'input_sha256' in decision:
                    require(hash_value(decision['input_sha256']) and (field != 'vis' or
                            decision['input_sha256'] == layout['input_sha256']), f'quality packed input: {name}/{gid}/{field}')
                pred[field] = decision
            selected[gid] = dict(layout=layout, decisions=pred)
        result[name] = dict(path=path, spec=arm, runtime=runtime[name], rows=selected)
    return result


def input_hash(decision, layout):
    return decision.get('input_sha256', layout['input_sha256'] if decision['field'] == 'vis' else None)


def margins(values, target):
    ordered = sorted(values,reverse=True)
    return ordered[0]-ordered[1], values[target]-max(v for i,v in enumerate(values) if i != target)


def check_replay_values(block, q, tokens):
    values = block['logits']
    validate_decision(block['first'],values,len(q['letters']),tokens)
    require((block['margin'],block['target_margin']) == margins(values,q['target']),
            f'replay margin drift: {q["question_id"]}')


class Comparisons:
    def __init__(self):
        self.groups = defaultdict(list)
        self.details = []
        self.same_batch_mismatches = 0

    def add(self, comparison, arm, sample, field, reference, observed, tokens, *, hashed, vocab_delta=None,
            scope=None, exact=False):
        q = sample['questions'][field]
        key = (comparison, scope, arm, field)
        before, after = reference['logits'], observed['logits']
        rebased, checked = reference['first'], observed['first']
        delta = max(abs(a-b) for a,b in zip(after,before,strict=True))
        before_margin = margins(before,q['target'])
        after_margin = margins(after,q['target'])
        flip = rebased != checked
        target = tokens[q['target']]
        wrong_reference, wrong_observed = rebased != target, checked != target
        mismatched = exact and (flip or delta != 0.)
        self.same_batch_mismatches += int(mismatched)
        row = dict(first_flip=flip, candidate_max_abs=delta, vocab_max_abs=vocab_delta, packed_hash_verified=hashed,
                   top_gap_delta=after_margin[0]-before_margin[0], target_margin_delta=after_margin[1]-before_margin[1],
                   regained=wrong_reference and not wrong_observed, lost=wrong_observed and not wrong_reference,
                   wrong_reference=wrong_reference, wrong_observed=wrong_observed,
                   invalid_reference=rebased not in tokens, invalid_observed=checked not in tokens)
        self.groups[key].append(row)
        if flip or mismatched or wrong_reference or wrong_observed:
            self.details.append(dict(comparison=comparison, scope=scope, arm=arm, field=field, group_id=sample['group_id'],
                question_id=q['question_id'], visibility=sample['visibility'], target=q['target'], option_token_ids=tokens,
                reference=reference, observed=observed, same_batch_mismatch=mismatched, **row))

    def compact(self):
        result = []
        for key, rows in self.groups.items():
            comparison, scope, arm, field = key
            verdict = dict(comparison=comparison,scope=scope,arm=arm,field=field,n=len(rows))
            for attr in ('first_flip','packed_hash_verified','regained','lost','wrong_reference','wrong_observed',
                         'invalid_reference','invalid_observed'):
                verdict[attr] = sum(r[attr] for r in rows)
            for attr in ('candidate_max_abs','vocab_max_abs','top_gap_delta','target_margin_delta'):
                values = [r[attr] for r in rows if r[attr] is not None]
                if values:
                    verdict[attr] = dict(**distribution(values),max_abs=max(abs(v) for v in values))
            result.append(verdict)
        return result


def result_token(row):
    return dict(first=row['first_id'],logits=row['logits'])


def audit_replay(worker, panel, quality, checks):
    check_ready(worker,'replay')
    job, done, path = worker['job'], worker['done'], worker['path']
    specs = indexed(job['arms'],lambda a:a['name'],'replay arm')
    require(job['action'] == 'replay' and [a['k'] for a in specs.values()] == list(BUDGETS), 'replay arm budgets')
    checkpoint = None
    for name, arm in specs.items():
        cfg = arm_identity(arm)
        require(cfg[2:7] == ('wide','A','p0',.25,{}) and arm['model'].get('head') is None and
                name in quality and cfg == arm_identity(quality[name]['spec']), f'bridge arm mismatch: {name}')
        record = arm['model']['weights']
        require(checkpoint is None or record == checkpoint, 'replay arms use different training checkpoints')
        checkpoint = record
    checkpoint_path = Path(checkpoint['path'])
    fit = read(checkpoint_path.parent/'fit.json')
    require(checkpoint['step'] == fit['steps'] == 384 and checkpoint == fit['checkpoints'][-1] and
            checkpoint['sha256'] == digest(checkpoint_path) and done['weights'] == fit['adapter_out'] and
            done['historical_match'] == (done['weights'] == done['historical_hash']), 'replay loaded Adapter drift')
    replay = indexed(records(path/'bridge.jsonl.gz'),lambda r:(r['arm'],r['group_id'],r['field']),'replay request')
    require(len(replay) == len(panel)*len(specs)*len(FIELDS), 'replay request count')
    counts = Counter(maps=len(panel)*4)
    for name, arm in specs.items():
        for gid, sample in panel.items():
            matched = quality[name]['rows'][gid]
            layout = matched['layout']
            for field in FIELDS:
                context = f'{name}/{gid}/{field}'
                row = replay[name,gid,field]
                q = sample['questions'][field]
                require(row['qid'] == q['question_id'] and row['raw'] == layout['raw'] and row['idx'] == layout['idx'] and
                        hash_value(row['input_sha']) and hash_value(row['pos_sha']) and row['length'] > arm['k']+16,
                        f'replay selected slot/input drift: {context}')
                tokens = None
                if field != 'binding':
                    declared = matched['decisions'][field]
                    tokens = declared['option_token_ids']
                    expected = input_hash(declared,layout)
                    require(row['pos_sha'] == declared['positions'] and row['length'] == declared['length'] and
                            (expected is None or row['input_sha'] == expected), f'replay packed input drift: {context}')
                expected_blocks = {'b4'} if field == 'binding' else {'b1','b3','b4'}
                require({label for label in ('b1','b3','b4') if label in row} == expected_blocks, f'wrong batch fields: {context}')
                for label in ('b4','b3','b1'):
                    if label not in row:
                        continue
                    block = row[label]
                    check_replay_values(block,q,tokens)
                    counts[label] += 1
                    if label != 'b4':
                        delta = block['max_vocab_delta']
                        largest = max(abs(a-b) for a,b in zip(block['logits'],row['b4']['logits'],strict=True))
                        require(isfinite(delta) and delta >= 0 and
                                (delta >= largest or isclose(delta,largest,rel_tol=1e-6,abs_tol=1e-7)),
                                f'full-vocabulary delta drift: {context}/{label}')
                        counts[label+'_flips'] += (block['first'] != row['b4']['first'])
                if field != 'binding':
                    checks.add('replay B3 − quality B3',name,sample,field,result_token(declared),row['b3'],tokens,
                               hashed=expected is not None,exact=True)
                    checks.add('replay B4 − replay B3',name,sample,field,row['b3'],row['b4'],tokens,
                               hashed=True,vocab_delta=row['b3']['max_vocab_delta'])
                    checks.add('replay B1 − replay B3',name,sample,field,row['b3'],row['b1'],tokens,hashed=True)
                    checks.add('replay B1 − replay B4',name,sample,field,row['b4'],row['b1'],tokens,
                               hashed=True,vocab_delta=row['b1']['max_vocab_delta'])
    require(dict(counts) == done['counts'], 'replay decision/map counts drift')
    return replay, dict(counts=dict(counts), adapter_sha256=done['weights'], checkpoint_sha256=checkpoint['sha256'],
                        matched_historical_checkpoint=done['historical_match'],
                        binding_b4_only=len(panel)*len(specs))


def audit_timing(worker, panel, quality, replay, checks):
    from timing_results import read_worker

    job, path = worker['job'], worker['path']
    require(job.get('split','dev1') == 'dev1' and job.get('support_seed',42) == 42 and not job.get('reorder',False) and
            job['batch'] == 1 and job['panel'] == len(panel), f'timing B1 contract: {path}')
    timing = read_worker(path,worker['config'])
    specs, runtime = resolved_arms(worker)
    count = hashed = 0
    for round_id, by_arm in enumerate(timing['rounds']):
        scope = f'{timing["label"]}/round-{round_id}'
        for name, partition in by_arm.items():
            require(name in quality and arm_identity(specs[name]) == arm_identity(quality[name]['spec']) and
                    runtime[name] == quality[name]['runtime'], f'timing arm has no identical B3 quality arm: {name}')
            for current in partition.values():
                gid, field = current['group_id'], current['field']
                sample = panel[gid]
                q = sample['questions'][field]
                check_prompt(current,sample,q,field)
                reference = quality[name]['rows'][gid]
                decision, layout = reference['decisions'][field], reference['layout']
                identity = ('length','positions','option_token_ids','target','kq','kr','generated')
                require(all(current[k] == decision[k] for k in identity) and current['visibility'] == sample['visibility'] and
                        all(current[k] == layout[k] for k in ('idx','raw','a_sha256','router_support_ids','llm_support_ids')),
                        f'timing slot or decision identity drift: {name}/{gid}/{field}')
                expected = input_hash(decision,layout)
                bridge = replay.get((name,gid,field))
                if bridge is not None:
                    require((expected is None or expected == bridge['input_sha']) and current['x'] == bridge['input_sha'],
                            f'timing/replay packed input drift: {name}/{gid}/{field}')
                    expected = bridge['input_sha']
                require(expected is None or expected == current['x'], f'timing/quality packed input drift: {name}/{gid}/{field}')
                checks.add('timing B1 − quality B3',name,sample,field,result_token(decision),result_token(current),
                           decision['option_token_ids'],hashed=expected is not None,scope=scope)
                count += 1
                hashed += int(expected is not None)
    return dict(path=str(path), policy=timing['policy'], instrumented=timing['measured'], decisions=count,
                packed_hash_verified=hashed, evidence=timing['hashes'])


def on_boundary(i):
    return i//16 in (0,15) or i%16 in (0,15)


def bounded(value, lower, upper, label):
    require(isfinite(value) and lower-1e-6 <= value <= upper+1e-6, f'diagnostic out of range: {label}')


def check_neighbors(worker, panel, quality):
    path = worker['path']/'neighbors.jsonl.gz'
    if not path.exists():
        return None
    records_by_group = indexed(records(path),lambda row:row['group_id'],'routing diagnostics')
    require(records_by_group.keys() == panel.keys(), 'routing diagnostics group denominator')
    head = worker['job']['r3']
    require(head['mode'] == 'r2' and digest(Path(head['path'])) == head['sha256'], 'diagnostic R3 checkpoint drift')
    modes = dict(wide='wide',r2='r2',r3_r2='r3',r2_mean='equal')
    compatible = defaultdict(list)
    for name, entry in quality.items():
        cfg = arm_identity(entry['spec'])
        k, mode, which, weight = cfg[1],cfg[2],cfg[3],cfg[5]
        if k in BUDGETS and which == 'AB' and mode in modes and weight == .25:
            require(mode != 'r3_r2' or (cfg[-1] == head and entry['runtime']['route_head'] == head['weights']),
                    f'R3 diagnostic/quality weights mismatch: {name}')
            compatible[k,modes[mode]].append((name,entry))
    query = Counter()
    values = Counter()
    by_budget = {k:Counter() for k in BUDGETS}
    matched = Counter()
    digest_match = Counter()
    for gid, row in records_by_group.items():
        sample = panel[gid]
        refs = sample['router_ids'][:2]
        require(row['view_id'] == sample['view_id'] and row['router_support_ids'] == refs and
                all(hash_value(row[h]) for h in ('wide','r2','r3')), f'diagnostic source drift: {gid}')
        cells = 256
        opportunities = len(refs)*cells*4
        require(row['opportunities'] == opportunities and 0 <= row['nearest_changes'] <= opportunities and
                0 <= row['r2_best_ref_switch'] <= cells and row['empty_pairs'] == [4]*len(refs),
                f'diagnostic nearest/corner denominators: {gid}')
        require(set(row['budgets']) == set(map(str,BUDGETS)), 'diagnostic budgets')
        query.update(nearest_changed=row['nearest_changes'],nearest_opportunities=opportunities,
                     best_ref_switched=row['r2_best_ref_switch'], best_ref_opportunities=cells,
                     empty_pairs=sum(row['empty_pairs']), raster_pair_opportunities=len(refs)*cells*cells)
        for name, upper in [('center_wide',2),('center_rel',2),('relation',2),('r3_mean_abs_weight_change',.5),
                            ('r3_max_abs_weight_change',.5),('r3_mean_score_change',2.5)]:
            bounded(row[name],0,upper,name)
            values[name] += row[name]
        require(row['r3_max_abs_weight_change'] >= row['r3_mean_abs_weight_change']-1e-6, 'R3 weight range drift')
        for k in BUDGETS:
            budget = row['budgets'][str(k)]
            indices = budget['idx']
            require(set(indices) == {'wide','r2','r3','equal'}, 'diagnostic methods')
            for method, idx in indices.items():
                grid(idx,k)
                for name, entry in compatible[k,method]:
                    layout = entry['rows'][gid]['layout']
                    require(layout['router_support_ids'] == refs and layout['idx'] == idx,
                            f'diagnostic/quality selected raster indices differ: {name}/{gid}')
                    matched[name] += 1
                    if method in row:
                        require(layout['score_sha'] == row[method], f'diagnostic/quality score digest differs: {name}/{gid}')
                        digest_match[name] += 1
            inter = len(set(indices['wide']) & set(indices['r2']))
            exchanged = len(set(indices['r3'])-set(indices['equal']))
            wide_border = sum(map(on_boundary,indices['wide']))
            r2_border = sum(map(on_boundary,indices['r2']))
            require((budget['intersection'],budget['wide_boundary'],budget['r2_boundary'],budget['r3_vs_equal_exchanged']) ==
                    (inter,wide_border,r2_border,exchanged) and isclose(budget['jaccard'],inter/(2*k-inter),abs_tol=1e-7),
                    f'diagnostic overlap or boundary recount: {gid}/{k}')
            bounded(budget['first_nearest_change'],0,1,'selected nearest change')
            bounded(budget['r2_larger_center'],0,2,'selected R2 center delta')
            bounded(budget['r2_relation'],0,2,'selected R2 relation')
            selected_opportunities = len(refs)*k*4
            selected_changed = round(budget['first_nearest_change']*selected_opportunities)
            require(isclose(budget['first_nearest_change'],selected_changed/selected_opportunities,abs_tol=1e-7) and
                    selected_changed <= row['nearest_changes'], f'diagnostic selected-neighbor denominator: {gid}/{k}')
            by_budget[k].update(intersection=inter,jaccard=budget['jaccard'],wide_boundary=wide_border,r2_boundary=r2_border,
                                r3_vs_equal_exchanged=exchanged,selected_nearest_changed=selected_changed,
                                selected_nearest_opportunities=selected_opportunities, selected_slots_per_method=k,
                                r2_center_increase=budget['r2_larger_center'],r2_relation=budget['r2_relation'])
    n = len(records_by_group)
    for v in by_budget.values():
        for metric in ('jaccard','r2_center_increase','r2_relation'):
            v['mean_'+metric] = v.pop(metric)/n
    return dict(path=str(path), sha256=digest(path), objects=n, r3_weights=head['weights'], all_grid=dict(query),
                means={k:v/n for k,v in values.items()}, top_k=by_budget,
                quality_matches={name:dict(selected_rasters=count,score_digests=digest_match[name])
                                 for name,count in sorted(matched.items())},
                score_digest_available=['wide','r2','r3'], metadata_only_when_no_matching_quality=True,
                scope=dict(nearest='reference × query cell × query subpatch',
                           best_ref='query cell', empty_pairs='reference × query cell × reference cell',
                           center_and_relation='mean over reference × query cell × query subpatch',
                           selected_center_and_relation='mean at R2-selected query cells over references and subpatches'))


def summarize(replay_attempt, quality_attempts, timing_attempts, manifest_dir):
    bridge = workers(replay_attempt,'extensions')
    require(len(bridge) == 1, 'expected one replay worker')
    reference = bridge[0]
    locked_manifests(reference,manifest_dir,DEV)
    quality_workers = [w for attempt in quality_attempts for w in workers(attempt,'study')]
    timing_workers = [w for attempt in timing_attempts for w in workers(attempt,'timing')]
    four = any('D' in arm.get('which','AB') for w in quality_workers for arm in w['job']['arms'])
    panel = dev_panel(manifest_dir,four)
    quality = {}
    for worker in quality_workers:
        same_protocol(reference,worker)
        needs_four = any('D' in a.get('which','AB') for a in worker['job']['arms'])
        locked_manifests(worker,manifest_dir,FOUR_DEV if needs_four else DEV)
        loaded = load_quality(worker,panel)
        require(not quality.keys() & loaded.keys(), f'duplicate quality arm names in supplied attempts: {worker["path"]}')
        quality.update(loaded)
    checks = Comparisons()
    replay, bridge_counts = audit_replay(reference,panel,quality,checks)
    timings = []
    for worker in timing_workers:
        same_protocol(reference,worker)
        locked_manifests(worker,manifest_dir,timing_files(worker['job']))
        timings.append(audit_timing(worker,panel,quality,replay,checks))
    neighbors = check_neighbors(reference,panel,quality)
    sources = {str(w['path']):{name:digest(w['path']/name) for name in ('pred.jsonl','layouts.jsonl.gz','arms.json')}
               for w in quality_workers}
    report = dict(replay=dict(path=str(reference['path']), sha256=digest(reference['path']/'bridge.jsonl.gz'),**bridge_counts),
                  quality_sources=sources,timing=timings,routing=neighbors, comparisons=checks.compact(),
                  manifest_sha256={name:digest(manifest_dir/name) for name in (sorted(set(DEV+FOUR_DEV)) if four else DEV)},
                  exact_b3_match=checks.same_batch_mismatches == 0,same_batch_mismatches=checks.same_batch_mismatches,
                  discrepancy_rows=sum(r['first_flip'] or r['same_batch_mismatch'] for r in checks.details),
                  raw_rows=len(checks.details),
                  scope=dict(delta='observed minus reference', decision='full-vocabulary greedy first token ID',
                             margins='best two candidates and target vs best alternate candidate',
                             vocab_delta='available for comparisons with replay B4'))
    return report, checks.details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', required=True, type=Path, help='accepted replay attempt directory')
    parser.add_argument('--quality', required=True, type=Path, nargs='+', help='accepted dev1 quality attempt directories')
    parser.add_argument('--timing', type=Path, nargs='+', default=[], help='accepted timing attempt directories')
    args = parser.parse_args()
    root = Path(os.environ['LT_ROOT'])
    try:
        report, details = summarize(args.replay,args.quality,args.timing,root/'manifests')
        detail_path = root/'scores'/f'bridge-{uuid4().hex}.jsonl'
        with detail_path.open('x',encoding='utf-8') as target:
            for row in details:
                print(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=target)
        report['discrepancies'] = dict(path=str(detail_path),sha256=digest(detail_path))
        print(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.exit(1,f'Bridge evidence rejected: {exc}\n')
    return 0 if report['exact_b3_match'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
