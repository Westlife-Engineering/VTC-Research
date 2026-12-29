"""Offline completion check for E002's frozen pilot, plus timing from actual dispatch logs."""
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math

from .cohort import Sample
from .config import load_pilot
from .features import ALL_ARMS
from .questions import reordered
from .records import Store
from .runlog import write_json
from .summarize import write_csv


def dispatch_timing(run):
    """Include Python startup and failed launches. Exclude recovered placeholders."""
    times, intervals, windows = [], defaultdict(list), []
    for file in sorted((run/'logs').glob('pilot67-*/control.log')):
        active = {}
        for line in file.read_text().splitlines():
            cols = line.split()
            if len(cols) < 5 or cols[1] not in ('start', 'end') or cols[2] not in ('gpu=6', 'gpu=7'):
                continue
            value, gpu, label = cols[0], cols[2][-1], cols[3]
            t = datetime.fromisoformat(value.replace('Z','+00:00')).timestamp()
            if cols[1] == 'start':
                active[gpu] = (t, label, value)
                continue
            start, original, utc = active.pop(gpu)
            assert label == original
            intervals[gpu].append((start,t))
            windows += [(start,1),(t,-1)]
            times.append(dict(attempt=file.parent.name, gpu=gpu, task=label, start=utc, end=value,
                              seconds=int(t-start), code=int(cols[4].split('=')[1])))
        assert not active
    if not times:
        return {}
    write_csv(run/'summary'/'dispatch.csv',times)
    windows.sort()
    elapsed, busy, prev = Counter(), 0, windows[0][0]
    for t, change in windows:
        elapsed[busy]+=t-prev
        prev, busy=t,busy+change
        assert 0 <= busy <= 2
    assert busy==0
    mib=Counter()
    samples=run/'logs'/'gpu-samples.jsonl'
    if samples.exists():
        for line in samples.open():
            sample=json.loads(line)
            for gpu, stats in sample['gpus'].items():
                if any(lo<=sample['t']<hi for lo,hi in intervals.get(gpu,())):
                    mib[gpu]=max(mib[gpu],sum(c['mib'] for c in stats['mine']))
    return dict(first=min(r['start'] for r in times), last=max(r['end'] for r in times),
                span_s=int(sum(elapsed.values())), active_s=int(elapsed[1]+elapsed[2]),
                overlap_s=int(elapsed[2]), gap_s=int(elapsed[0]), sampled_peak_mib=mib,
                total_gpu_s=sum(r['seconds'] for r in times),
                retry_gpu_s=sum(r['seconds'] for r in times if r['code']),
                passed_gpu_s=sum(r['seconds'] for r in times if not r['code']))


def check(s):
    run = s.run
    nested = load_pilot()['nested']
    goal = {(a,'base',q) for q in s.by_question for a in ALL_ARMS}
    for q, item in s.by_question.items():
        if item['small_batch']:
            binary = item['kind']=='binary'
            for a in nested['alternate_support_binary' if binary else 'reorder_choice']:
                goal.add((a,'r2' if binary else 'shift',q))
    db=Store(run/'answers'/'main.jsonl')
    assert db.keys==goal, (len(goal-db.keys),len(db.keys-goal))
    widths={'qwen':(576,576),'full-576':(16,576),'ad-self':(676,676),'ad-paired':(676,676)}
    counts, official, controls, ties, cached = Counter(),Counter(),Counter(),Counter(),Counter()
    for r in db.all():
        assert r['status']=='passed'
        a,v,q=r['key']
        assert (r['arm'],r['variant'],r['question_id'])==(a,v,q)
        item=s.by_question[q]
        asked=reordered(item) if v=='shift' else item
        assert r['asked_id']==asked['question_id'] and r['truth_letter']==asked['truth_letter'], r['key']
        assert all(r[k]==item[k] for k in ('view_id','product','kind','role','pair_id','truth_semantic','small_batch'))
        assert r['body_sha256']==hashlib.sha256(asked['body'].encode()).hexdigest()
        assert r['support']==('R2' if v=='r2' else 'R1')
        assert r['answer']['decode_ok'] and r['answer']['ids'][0]==r['answer']['first_token']
        assert all(math.isfinite(x) for x in r['scores'].values())
        assert set(r['scores'])==({'Yes','No'} if item['kind']=='binary' else set(asked['options']))
        inp=r['input']
        assert (inp['rows_ref'],inp['rows_query'])==widths.get(a,(16,72))
        if a not in widths:
            cells=r['selection']['query_cells']
            assert len(set(cells))==len(cells)==72 and cells==sorted(cells) and 0<=cells[0]<=cells[-1]<576
            assert len(set(i-j for i,j in zip(inp['query_index'],cells)))==1 and len(inp['query_index'])==72
        if a in ('qwen','ad-paired'):
            official[a] += 1
            controls[a] += r['checks']['stock_bitwise']
        if a=='ad-self':
            assert r['checks']['changed_rows_are_compare'] and r['checks']['changed_query_rows']==100
        if r.get('reused_from'):
            cached[v]+=1
        ties[v]+=int(r['answer']['bf16_tie'])
        counts[v]+=1
    assert official==controls, (official,controls)
    assert counts=={'base':3834,'r2':40,'shift':64}
    nested_results={}
    for model in ('qwen','ad'):
        tests=Store(run/'answers'/f'nested-{model}.jsonl')
        expect={'d2-swap':8,'d6-block':136,'d7-gradxact':8}
        expect.update({'d7-swap':48} if model=='qwen' else {'d4-replace':160})
        assert tests.counts==expect, tests.counts
        tested=defaultdict(set)
        for r in tests.all():
            a,setting,key=r['key']
            tested[a,setting].add(key)
            if a=='d2-swap':
                assert r['identity_exact']
            elif a=='d4-replace':
                assert r['checks']['decomposition_exact'] and r['checks']['reaggregation_exact']
                if not r['n_cells']:
                    assert not r['rows']['changed'] and r['delta']==0
                if r['n_cells']==576:
                    assert r['endpoint']['rows_exact']
            elif a=='d6-block' and setting=='pred:none:L15-21':
                assert r['delta']==0
            elif a=='d7-gradxact':
                assert len(r['gradxact'])==576 and all(math.isfinite(x) for x in r['gradxact'])
        for (a,setting),keys in tested.items():
            intended=({p["pair_id"] for p in s.small_pairs()} if a=="d2-swap" else
                      {q["question_id"] for q in s.questions if q["small_batch"] and q["kind"]=="binary"})
            assert keys==intended, (a,setting,keys^intended)
        nested_results[model]=tests.counts
        acc=json.loads((run/'acceptance'/f'{model}.json').read_text())
        assert acc['passed'] and acc['answers']['generate_identical']==acc['answers']['generate_compared']==24
        assert model!='qwen' or acc['pooled']['passed']
    return dict(passed=True,manifest=s.manifest_sha256,questions=len(s.by_question),arms=len(ALL_ARMS),
                records=counts,stock_bitwise=controls,stock_total=official,bf16_ties=ties,reused=cached,
                nested=nested_results,dispatch=dispatch_timing(run))


if __name__=='__main__':
    assert __debug__, 'validation requires assertions'
    s=Sample()
    (s.run/'summary').mkdir(exist_ok=True)
    report=check(s)
    write_json(s.run/'summary'/'completeness.json',report)
    print(json.dumps(report))

