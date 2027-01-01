"""CPU-only readback. Check the decision-bearing tensors, IDs and the timing denominators."""
from collections import Counter, defaultdict
from pathlib import Path
import gzip
import json
import sys
import numpy as np
import torch
from tokenizers import Tokenizer

import engine as e
from engine import check, read, lines
from lt.locks import MODEL
from lt.learn import stream
from lt.data import load_rows
import inference


def distribution(values):
    values = np.array(values)
    check(len(values)>0 and np.isfinite(values).all(),'empty/nonfinite timings')
    return dict(n=len(values), mean=float(values.mean()),p50=float(np.median(values)),
                p95=float(np.percentile(values,95)),total=float(values.sum()))


def parent_stream():
    rows = e.panel(e.TRAIN)
    original = stream(rows,dict(slots=[0],routes=['full'],k=256,fields=list(e.SINGLES)))
    stream_sha = e.sha(json.dumps(original,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    check(stream_sha=='9addce1fef2ecdf27f403f636fc3c9588e25a48b9f47fb8183c3a25cfcd5a5db','parent stream')
    check(e.panel('train64')==rows[:64],'prefix')
    return stream_sha


def pilot(path):
    result = read(path/'done.json')
    check(result['layouts']==912 and result['questions']==2736 and result['zero_checks']==288, 'pilot count')
    tok = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    vocab = np.memmap(path/'vocab.bf16',dtype='<u2',mode='r')
    seen,counts = set(),Counter()
    ids = {}
    with gzip.open(path/'layouts.jsonl.gz','rt') as f:
        for raw in f:
            item = json.loads(raw)
            key = item['layout_id']
            check(key not in ids and len(item['llm_support_ids'])==1, 'layout ID')
            ids[key] = item
    check(len(ids)==912,'layout count')
    rows = e.panel('pilot48')
    by_g = {r['group_id']:r for r in rows}
    for p in lines(path/'pred.jsonl'):
        idx,size = p['vocab_offset']//2, p['vocab_size']
        check(idx not in seen and idx%size == 0, 'duplicate vocabulary')
        seen.add(idx)
        vec = (vocab[idx:idx+size].astype(np.uint32)<<16).view(np.float32)
        first = int(np.argmax(vec))
        check(np.isfinite(vec).all() and first==p['first_id'] and
              tok.decode([first],skip_special_tokens=False)==p['pred'], 'first token')
        check(vec[p['option_token_ids']].tolist()==p['logits'],'candidate logits')
        item = ids[p['layout_id']]
        r = by_g[p['group_id']]
        expected = [] if p['route']=='full' else [ref[1] for ref in r['refs'][:1 if p['route'].endswith('.A') else 2]]
        check(item['group_id']==r['group_id'] and item['llm_support_ids']==r['support_view_ids'] and
              item['router_support_ids']==expected and len(item['idx'])==p['kq'] and
              len(item['positions'][p['field']][0])==p['length'], 'layout association')
        counts[p['layout_id']] += 1
    check(set(counts)==set(ids) and set(counts.values())=={3} and
          len(seen)==2736 and len(seen)*size==len(vocab), 'all vocabulary rows')
    for i in range(48):
        for k in (16,64):
            baseline = ids[f'{i}-{k}.AB']
            for suffix in ('shift','scale','zero','p2','cont'):
                other = ids[f'{i}-{k}.{suffix}']
                check(all(other[f]==baseline[f] for f in ('idx','raw','h16','z')),'selection inconsistency')
            check(ids[f'{i}-{k}.zero']['final']==baseline['final'],'zero input')
    training = {}
    for directory in sorted(path.glob('smoke-*')):
        summary = read(directory/'fit.json')
        steps = list(lines(directory/'steps.jsonl'))
        check([x['step'] for x in steps]==list(range(1,9)) and all(x['grad']>0 for x in steps),'optimizer')
        check(len(list(lines(directory/'inputs.jsonl')))==64 and summary['initial']!=summary['checkpoints'][-1]['weights'],'fit')
        training[directory.name] = dict(steps=distribution([s['seconds'] for s in steps]),mem=summary['mem'],
            wall_s=summary['wall_s'],components_s={k:sum(s['components'][k] for s in steps) for k in steps[0]['components']})
    check(len(training)==5,'training controls')
    timing = defaultdict(list)
    for r in lines(path/'pilot-timing.jsonl'):
        timing[r['arm']].append(r)
    check(len(timing)==19 and all(len(t)==48 and len({x['i'] for x in t})==48 for t in timing.values()), 'timing sample')
    check(read(path/'scores.json')==inference.validate_scores(path/'pred.jsonl','pilot48',timing),'scorer replay')
    return dict(questions=len(seen), vocab_size=size, parent_stream=parent_stream(), training=training,
                timing={a:dict(online_ms=distribution([x['online_ms'] for x in rows]),
                               three_ms=distribution([x['three_ms'] for x in rows]),
                               peak=max(x['mem']['peak'] for x in rows)) for a,rows in timing.items()},
                zero_max=max(x['max_diff'] for x in read(path/'zero-check.json')),
                zero_flips=sum(int(x['flip']) for x in read(path/'zero-check.json')))


def verify_cache(path):
    from full import inventory
    jobs = read(path/'config.json')['spec']['jobs']
    targets = inventory(jobs[0]['splits'])
    counts = Counter()
    for i,job in enumerate(jobs):
        shard = path/f'worker-{i}'
        records = list(lines(shard/'cache.jsonl'))
        check(len(records)==read(shard/'done.json')['count'], 'cache count')
        check([r['view_id'] for r in records]==read(shard/'ids.json'),'ids')
        for (_,vid,sha),row in zip(targets[i::len(jobs)],records,strict=True):
            check(vid==row['view_id'] and sha==row['sha256'] and len(row['h16'])==len(row['z'])==64,'cache entry')
            counts[vid]+=1
    check(len(counts)==len(targets) and set(counts.values())=={1},'cache coverage')
    return dict(views=len(counts),shards=len(jobs),splits=jobs[0]['splits'])


if __name__=='__main__':
    name = sys.argv[1]
    if name=='stream':
        print(parent_stream())
    else:
        path=Path(sys.argv[2])
        result={'pilot':pilot,'cache':verify_cache}[name](path)
        e.write(path/'cpu-verified.json',result)
        print(name,'verified',path)
