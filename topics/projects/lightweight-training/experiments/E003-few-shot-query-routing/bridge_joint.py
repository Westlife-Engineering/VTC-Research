"""Recount E003 replay decisions and paired workpiece outcomes from accepted evidence."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from math import isclose, isfinite
import json
import os
from pathlib import Path
from uuid import uuid4

import bridge_results as b
from timing_results import distribution


BATCHES = ('b1','b3','b4')
PAIRS = (('b4','b1'),('b4','b3'),('b3','b1'))
GAPS = (.0625,.125,.25,.5,1.)


def tokenizer(worker, root):
    from transformers import AutoProcessor
    from lt.host import template
    from lt.locks import MODEL, REVISION

    path = root/'provenance/model.json'
    receipt = b.read(path)
    cfg = worker['config']
    b.require(cfg['model'] == receipt['revision'] == REVISION and
              cfg['model_lock'] == worker['host']['qwen'] == b.digest(path), 'tokenizer model receipt drift')
    files = {}
    for name, (expected, size, _) in receipt['files'].items():
        f = Path(name)
        if f.suffix != '.safetensors':
            b.require(f.parent == MODEL and f.stat().st_size == size and b.digest(f) == expected,
                      f'local tokenizer file changed: {f}')
            files[f.name] = expected
    b.require(all(name in files for name in ('tokenizer.json','tokenizer_config.json','config.json','preprocessor_config.json')),
              'tokenizer receipt incomplete')
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, use_fast=False)
    encode = processor.tokenizer.encode
    decode = lru_cache(maxsize=None)(lambda token:processor.tokenizer.decode([token]))

    def candidates(question):
        text = template(processor,question['prompt'],1)
        base = encode(text,add_special_tokens=False)
        letters = question['letters']
        options = [question['option_ids'][c] for c in letters]
        b.require(0 <= question['target'] < len(options) == len(set(options)) and
                  options[question['target']] == question['semantic_answer'], f'option semantics: {question["question_id"]}')
        placeholders = [i for i,t in enumerate(base) if t == 151655]
        b.require(len(placeholders) == 2 and all(base[i-1:i+2] == [151652,151655,151653] for i in placeholders),
                  f'packed text placeholders: {question["question_id"]}')
        tokens = []
        for option in letters:
            seq = encode(text+option,add_special_tokens=False)
            b.require(seq[:-1] == base and decode(seq[-1]) == option, f'option token alignment: {question["question_id"]}')
            tokens.append(seq[-1])
        b.require(len(set(tokens)) == len(tokens), 'duplicate option tokens')
        a, q = placeholders
        return tokens, len(base)-2, a, q+15

    return candidates, decode, dict(revision=REVISION, receipt_sha256=cfg['model_lock'], files=files)


def decisions(worker, panel, candidates, decode):
    b.check_ready(worker,'replay')
    job, path = worker['job'], worker['path']
    arms = b.indexed(job['arms'],lambda a:a['name'],'replay arm')
    b.require(job['action'] == 'replay' and [a['k'] for a in arms.values()] == list(b.BUDGETS) and
              all(b.arm_identity(a)[2:7] == ('wide','A','p0',.25,{}) and a['model'].get('head') is None and
                  a['model'] == next(iter(arms.values()))['model'] for a in arms.values()), 'replay arm or adapter drift')
    record = next(iter(arms.values()))['model']['weights']
    checkpoint = Path(record['path'])
    fit = b.read(checkpoint.parent/'fit.json')
    b.require(record == fit['checkpoints'][-1] and record['step'] == fit['steps'] == 384 and
              record['sha256'] == b.digest(checkpoint) and fit['adapter_out'] == worker['done']['weights'], 'replay adapter receipt')
    rows = b.indexed(b.records(path/'bridge.jsonl.gz'),lambda r:(r['arm'],r['group_id'],r['field']),'replay row')
    b.require(len(rows) == len(panel)*len(arms)*len(b.FIELDS), 'replay row count')
    questions = {gid:{f:candidates(s['questions'][f]) for f in b.FIELDS} for gid,s in panel.items()}
    result = defaultdict(dict)
    counts = Counter(maps=len(panel)*4)
    for name, arm in arms.items():
        k = arm['k']
        for gid, sample in panel.items():
            anchor = rows[name,gid,'vis']
            b.grid(anchor['idx'],k)
            b.require(b.hash_value(anchor['raw']), f'selected content digest: {name}/{gid}')
            for field in b.FIELDS:
                q = sample['questions'][field]
                tokens, text_len, a, query = questions[gid][field]
                row = rows[name,gid,field]
                where = f'{name}/{gid}/{field}'
                b.require(row['qid'] == q['question_id'] and row['length'] == text_len+16+k and
                          row['idx'] == anchor['idx'] and row['raw'] == anchor['raw'] and
                          b.hash_value(row['input_sha']) and b.hash_value(row['pos_sha']), f'replay same-request identity: {where}')
                b.spans_16_k([[a,a+16],[query,query+k]],k,row['length'])
                compact = dict(row, option_token_ids=tokens, spans=[[a,a+16],[query,query+k]])
                for kind in BATCHES:
                    expected = kind == 'b4' or field != 'binding'
                    b.require((kind in row) == expected, f'replay batch shape: {where}/{kind}')
                    if not expected:
                        continue
                    value = row[kind]
                    b.check_replay_values(value,q,tokens)
                    token = value['first']
                    choice = decode(token)
                    b.require((token in tokens) == (choice in q['letters']) and
                              (token not in tokens or token == tokens[q['letters'].index(choice)]), f'decoded choice: {where}/{kind}')
                    if kind != 'b4':
                        delta = value['max_vocab_delta']
                        candidate = max(abs(x-y) for x,y in zip(value['logits'],row['b4']['logits'],strict=True))
                        b.require(isfinite(delta) and delta >= 0 and (delta >= candidate or isclose(delta,candidate,abs_tol=1e-7)),
                                  f'replay vocabulary delta: {where}/{kind}')
                        counts[kind+'_flips'] += int(token != row['b4']['first'])
                    counts[kind] += 1
                    compact[kind] = dict(value, choice=choice, semantic=q['option_ids'].get(choice))
                result[name][gid,field] = compact
    b.require(dict(counts) == worker['done']['counts'], 'recounted replay decision totals differ from receipt')
    return result, arms, dict(counts=dict(counts),adapter_sha256=worker['done']['weights'],checkpoint_sha256=record['sha256'])


def metrics(panel, rows, variant):
    outcomes = {name:{} for name in ('visible_joint','visible_alarm','visible_type','visible_loc',
                                     'normal_false_alarm','invisible_false_alarm')}
    for gid, sample in panel.items():
        answer = {f:rows[gid,f][variant]['semantic'] for f in b.SINGLES}
        correct = {f:answer[f] == sample['questions'][f]['semantic_answer'] for f in b.SINGLES}
        if sample['visibility'] == 'visible':
            outcomes['visible_joint'][gid] = all(correct.values())
            for label, field in [('visible_alarm','vis'),('visible_type','type'),('visible_loc','loc')]:
                outcomes[label][gid] = correct[field]
        else:
            outcomes[sample['visibility']+'_false_alarm'][gid] = answer['vis'] == 'Yes'
    return outcomes


def transitions(reference, observed):
    b.require(reference.keys() == observed.keys(), 'paired object denominator mismatch')
    return dict(n=len(reference), both_true=sum(reference[k] and observed[k] for k in reference),
                both_false=sum(not reference[k] and not observed[k] for k in reference),
                false_to_true=sum(not reference[k] and observed[k] for k in reference),
                true_to_false=sum(reference[k] and not observed[k] for k in reference),
                net=sum(observed.values())-sum(reference.values()))


def question_pair(ref, other, row, sample, labels):
    field = row['field']
    q = sample['questions'][field]
    options = row['option_token_ids']
    candidate_delta = max(abs(x-y) for x,y in zip(ref['logits'],other['logits'],strict=True))
    candidate_swap = None
    flip = ref['first'] != other['first']
    if flip and ref['first'] in options and other['first'] in options:
        one, two = options.index(ref['first']), options.index(other['first'])
        candidate_swap = dict(reference=ref['logits'][one]-ref['logits'][two],observed=other['logits'][one]-other['logits'][two])
        b.require(candidate_swap['reference'] >= 0 >= candidate_swap['observed'] and
                  candidate_swap['reference']-candidate_swap['observed'] <= 2*candidate_delta+1e-7,
                  f'candidate order cannot account for first-ID flip: {row["qid"]}')
    top_ref, target_ref = b.margins(ref['logits'],q['target'])
    top_other, target_other = b.margins(other['logits'],q['target'])
    full_max = (other if labels[0] == 'b4' else ref).get('max_vocab_delta') if 'b4' in labels else None
    return dict(group_id=row['group_id'],question_id=row['qid'],field=field,visibility=sample['visibility'],
                flip=flip, reference_first=ref['first'], observed_first=other['first'],
                reference_answer=ref['semantic'], observed_answer=other['semantic'],
                reference_correct=ref['semantic']==q['semantic_answer'],observed_correct=other['semantic']==q['semantic_answer'],
                candidate_swap=candidate_swap, candidate_max_abs_delta=candidate_delta, vocab_max_abs_delta=full_max,
                reference_top_gap=top_ref, observed_top_gap=top_other,
                reference_target_margin=target_ref, observed_target_margin=target_other)


def gap_stats(records):
    def dist(values):
        return dict(**distribution(values),max_abs=max(abs(v) for v in values)) if values else None

    flips = [r for r in records if r['flip']]
    near = []
    for threshold in GAPS:
        group = [r for r in records if r['reference_top_gap'] <= threshold]
        nflip = sum(r['flip'] for r in group)
        near.append(dict(max_candidate_gap=threshold,near_questions=len(group),near_flips=nflip,
                         far_questions=len(records)-len(group),far_flips=len(flips)-nflip))
    return dict(n=len(records),first_flips=len(flips),candidate_to_candidate=sum(r['candidate_swap'] is not None for r in flips),
                invalid_in_either=sum(r['reference_answer'] is None or r['observed_answer'] is None for r in flips),
                false_to_true=sum(not r['reference_correct'] and r['observed_correct'] for r in flips),
                true_to_false=sum(r['reference_correct'] and not r['observed_correct'] for r in flips),
                field_flips=dict(Counter(r['field'] for r in flips)),
                flip_reference_top_gap=dist([r['reference_top_gap'] for r in flips]),
                flip_observed_top_gap=dist([r['observed_top_gap'] for r in flips]),
                flip_candidate_delta=dist([r['candidate_max_abs_delta'] for r in flips]),
                flip_vocab_delta=dist([r['vocab_max_abs_delta'] for r in flips if r['vocab_max_abs_delta'] is not None]),
                flip_target_margin_change=dist([r['observed_target_margin']-r['reference_target_margin'] for r in flips]),
                candidate_gap_bands=near)


def aggregate(panel, decisions_by_arm, arms):
    entries, details = [], []
    for name, rows in decisions_by_arm.items():
        by_kind = {batch:metrics(panel,rows,batch) for batch in BATCHES}
        scores = {batch:{name:dict(count=sum(out.values()),n=len(out)) for name,out in m.items()}
                  for batch,m in by_kind.items()}
        pairs = []
        k = arms[name]['k']
        for ref, observed in PAIRS:
            part = [question_pair(row[ref],row[observed],row,panel[gid],(ref,observed))
                    for (gid,field), row in rows.items() if field in b.SINGLES]
            for r in part:
                if r['flip']:
                    details.append(dict(kind='first_flip',arm=name,k=k,reference=ref,observed=observed,**r))
            pair_metrics = {}
            for metric, before in by_kind[ref].items():
                after = by_kind[observed][metric]
                pair_metrics[metric] = transitions(before,after)
                if metric not in ('visible_joint','normal_false_alarm','invisible_false_alarm'):
                    continue
                for gid in before:
                    if before[gid] != after[gid]:
                        details.append(dict(kind='workpiece_transition',arm=name,k=k,reference=ref,observed=observed,
                            group_id=gid, metric=metric, before=before[gid], after=after[gid],
                            question_ids=[rows[gid,f]['qid'] for f in (b.SINGLES if metric == 'visible_joint' else ('vis',))]))
            pairs.append(dict(reference=ref,observed=observed,workpieces=pair_metrics,questions=gap_stats(part)))
        entries.append(dict(arm=name,k=k,scores=scores,pairs=pairs))
    return sorted(entries,key=lambda row:row['k']), details


class TimingPairs(b.Comparisons):
    def __init__(self, decode):
        super().__init__()
        self.decode = decode
        self.pairs = defaultdict(list)

    def add(self, comparison, arm, sample, field, reference, observed, tokens, **kwargs):
        q = sample['questions'][field]
        query = dict(qid=q['question_id'],group_id=sample['group_id'],field=field,option_token_ids=tokens)
        first, second = (dict(row,semantic=q['option_ids'].get(self.decode(row['first']))) for row in (reference,observed))
        pair = question_pair(first,second,query,sample,('b3','b1'))
        self.pairs[kwargs['scope'],arm].append(pair)
        if pair['flip']:
            self.details.append(dict(kind='timing_first_flip',arm=arm,scope=kwargs['scope'],**pair))


def quality_alignment(reference, quality_attempts, timing_attempts, panel, joint, root, decode):
    quality, sources = {}, {}
    for attempt in quality_attempts:
        for worker in b.workers(attempt,'study'):
            b.same_protocol(reference,worker)
            four = any('D' in a.get('which','AB') for a in worker['job']['arms'])
            b.locked_manifests(worker,root/'manifests',b.FOUR_DEV if four else b.DEV)
            arms = b.load_quality(worker,panel)
            b.require(not arms.keys() & quality.keys(), 'ambiguous quality arm names')
            quality.update(arms)
            sources[str(worker['path'])] = {name:b.digest(worker['path']/name)
                                            for name in ('pred.jsonl','layouts.jsonl.gz','arms.json','scores.json')}
    checks = b.Comparisons()
    replay = {(name,gid,field):row for name,rows in joint.items() for (gid,field),row in rows.items()}
    replay_arms = {a['name']:a for a in reference['job']['arms']}
    matches, hashes, scorer_counts = Counter(), Counter(), {}
    for name in sorted(replay_arms.keys() & quality.keys()):
        b.require(b.arm_identity(replay_arms[name]) == b.arm_identity(quality[name]['spec']),
                  f'quality checkpoint or effective configuration drift: {name}')
        mismatches_before = checks.same_batch_mismatches
        for (gid,field), curr in joint[name].items():
            if field == 'binding':
                continue
            matched = quality[name]['rows'][gid]
            raw, layout = matched['decisions'][field], matched['layout']
            expected = b.input_hash(raw,layout)
            b.require(raw['question_id'] == curr['qid'] and raw['option_token_ids'] == curr['option_token_ids'] and
                      raw['spans'] == curr['spans'] and raw['positions'] == curr['pos_sha'] and raw['length'] == curr['length'] and
                      curr['raw'] == layout['raw'] and curr['idx'] == layout['idx'] and
                      (expected is None or expected == curr['input_sha']), f'quality/replay packed identity: {name}/{gid}/{field}')
            checks.add('replay B3 − quality B3',name,panel[gid],field,b.result_token(raw),curr['b3'],
                       raw['option_token_ids'],hashed=expected is not None,exact=True)
            matches[name] += 1
            hashes[name] += int(expected is not None)
        if checks.same_batch_mismatches == mismatches_before:
            quality_score = b.read(quality[name]['path']/'scores.json')[name]
            mappings = dict(visible_joint='joint',visible_alarm='visible_vis_Yes',visible_type='type',visible_loc='loc',
                            normal_false_alarm='normal_vis_Yes',invisible_false_alarm='invisible_vis_Yes')
            b3_counts = {metric:sum(rows.values()) for metric,rows in metrics(panel,joint[name],'b3').items()}
            b.require(all(count == quality_score.get(mappings[metric],0) for metric,count in b3_counts.items()),
                      f'independent B3 object outcomes disagree with accepted quality scorer: {name}')
            scorer_counts[name] = b3_counts
    b.require(matches, 'supplied B3 quality attempts share no replay arms')
    quality_details = [dict(kind='quality_b3_mismatch',**r) for r in checks.details if r['same_batch_mismatch']]
    runner = TimingPairs(decode)
    timing = []
    for attempt in timing_attempts:
        for worker in b.workers(attempt,'timing'):
            b.same_protocol(reference,worker)
            b.locked_manifests(worker,root/'manifests',b.DEV)
            timing.append(b.audit_timing(worker,panel,quality,replay,runner))
    return dict(quality_sources=sources, option_and_slot_matches=dict(matches), packed_hash_matches=dict(hashes),
                scorer_count_matches=scorer_counts,
                replay_arms_without_quality=sorted(replay_arms.keys()-quality.keys()), b3_mismatches=checks.same_batch_mismatches,
                timing=timing,timing_near_gap=[dict(scope=scope,arm=arm,**gap_stats(values))
                                             for (scope,arm),values in runner.pairs.items()]), quality_details+runner.details


def gate():
    if not os.environ.get('E003_OPS'):
        return
    ops = Path(os.environ['E003_OPS'])
    b.require(not (ops/'LOW').exists(), 'execution monitor indicates LOW')
    latest = ops/'latest.json'
    if latest.exists():
        remaining = b.read(latest).get('remaining')
        b.require(remaining is None or remaining > 1, 'execution monitor has 1% or less remaining')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True)
    parser.add_argument('--quality', type=Path, nargs='+', default=[])
    parser.add_argument('--timing', type=Path, nargs='+', default=[])
    args = parser.parse_args()
    root = Path(os.environ['LT_ROOT'])
    try:
        gate()
        b.require(not args.timing or args.quality, 'timing alignment needs its accepted dev1 B3 quality sources')
        workers = b.workers(args.replay,'extensions')
        b.require(len(workers) == 1, 'expected one replay worker')
        worker = workers[0]
        b.locked_manifests(worker,root/'manifests',b.DEV)
        panel = b.dev_panel(root/'manifests',four=bool(args.quality))
        candidates, decode, token_info = tokenizer(worker,root)
        joint, arms, counts = decisions(worker,panel,candidates,decode)
        report_rows, details = aggregate(panel,joint,arms)
        report = dict(replay_attempt=str(args.replay),replay_raw_sha256=b.digest(worker['path']/'bridge.jsonl.gz'),
                      replay=counts, manifest_sha256={name:b.digest(root/'manifests'/name) for name in b.DEV},
                      tokenizer=token_info, comparisons=report_rows, quality_alignment=None,
                      definitions=dict(joint='visible workpieces with all three greedy semantic answers correct',
                          false_alarm='greedy Yes on a visibility question for a normal or invisible workpiece',
                          near_tie='reference candidate top-two logit gap at or below the stated BF16-logit threshold',
                          binding='B4-only question verified for identity, excluded from matched outcome counts'))
        if args.quality:
            alignment, differences = quality_alignment(worker,args.quality,args.timing,panel,joint,root,decode)
            report['quality_alignment'] = alignment
            details.extend(differences)
        gate()
        evidence = root/'scores'/f'bridge-joint-{uuid4().hex}.jsonl'
        evidence.parent.mkdir(parents=True,exist_ok=True)
        with evidence.open('x',encoding='utf-8') as target:
            for row in details:
                print(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=target)
        report['details'] = dict(path=str(evidence),attempted_rows=len(details),sha256=b.digest(evidence))
        print(json.dumps(report,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    except (OSError, KeyError, ValueError,TypeError) as err:
        parser.exit(1,f'Bridge joint evidence rejected: {err}\n')
    return int(bool(report['quality_alignment'] and report['quality_alignment']['b3_mismatches']))


if __name__ == '__main__':
    raise SystemExit(main())
