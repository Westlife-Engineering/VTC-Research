"""Reconcile per-block predictions against original IDs before releasing ordered files."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time
from data import parse
from run import CFG, CHUNK, GROUPS, dump, lines, lock, sha


def ordered(expected, actual):
    if expected != actual or len(set(actual)) != len(actual):
        raise ValueError('question order/uniqueness')


def check(q, row, results, cfg, smoke):
    assert set(results) == set(cfg['visual_rows'])
    for arm, r in results.items():
        assert (r['arm'],r['id'],r['image_id'],r['run_id']) == (arm,q['id'],row['id'],cfg['run_id'])
        assert r['status']=='ok' and r['rows']==cfg['visual_rows'][arm]
        assert r['length']==sum(r['rows'])+r['text_n']
        assert [b-a for a,b in r['spans']]==r['rows']
        assert r['cache_end']==r['length']+len(r['generated_ids'])-1
        assert len(r['generated_ids']) in range(1,9)
        eos = {151643,151645}
        assert not eos.intersection(r['generated_ids'][:-1])
        assert ((r['generated_ids'][-1] in eos and r['stop']=='eos')
                or (len(r['generated_ids'])==8 and r['stop']=='limit' and r['generated_ids'][-1] not in eos))
        assert r['parsed']==parse(r['raw_response'],q['options'])
        ref = results['Z-V' if arm.startswith('Z') else 'O-V']
        for field in ('pixels','prompt_hash','text_n'):
            assert r[field]==ref[field],(arm,field,q['id'])
        z=results['Z-'+arm[-1]]
        for field in ('pixels','visual_hashes','selected'):
            assert r[field][-1]==z[field][-1]
        if arm.startswith('O') and arm!='O-F':
            assert r['visual_hashes'][0]==ref['visual_hashes'][0]
        for i,(m,count) in enumerate(zip(r['selected'],r['rows'],strict=True)):
            if arm[-1] in 'DS' and count==256:
                assert len(m)==256 and m==sorted(set(m)) and 0<=m[0]<=m[-1]<576
            else:
                assert m is None
        if smoke:
            if q==row['questions'][0]:
                assert r['direct_exact']
            assert len(r['inputs']) == len(r['positions'][0]) == r['length']
            a,b=r['spans'][-1]
            c,d=z['spans'][-1]
            for vec,vec_z in zip(r['positions'],z['positions']):
                assert [j-vec[a] for j in vec[a:b]] == [j-vec_z[c] for j in vec_z[c:d]]
    assert results['O-V']['pixels'][-1]==results['Z-V']['pixels'][0]


def reconcile(cfg, folders, smoke):
    root=Path(cfg['root'])
    rows=lines(root/('smoke.jsonl' if smoke else 'manifest.jsonl'))
    arms=cfg['visual_rows']
    qids=[q['id'] for row in rows for q in row['questions']]
    ordered(qids,qids)
    assert len(qids)==(cfg.get('smoke_questions',16) if smoke else sum(cfg['counts'].values()))
    partial=root/('predictions.inprogress-'+str(time.time_ns()))
    counters=Counter()
    timings={g:0. for g in GROUPS}
    with ExitStack() as stack:
        if not smoke:
            assert json.loads((root/'validated.json').read_bytes())['locks']==lock(cfg)
            partial.mkdir()
            outputs={a:stack.enter_context((partial/(a+'.jsonl')).open('x')) for a in arms}
        for i in range(0,len(rows),CHUNK):
            block=rows[i:i+CHUNK]
            expected=[q['id'] for row in block for q in row['questions']]
            streams={}
            for g,folder in zip(GROUPS,folders,strict=True):
                raw=lines(folder/f'{g}-{i:05}.jsonl')
                names=[a for a in arms if (a.endswith('F')==(g=='fourier'))]
                assert len(raw)==len(expected)*len(names)
                timings[g]+=sum(r['seconds'] for r in raw)
                timings[g]+=sum({r['image_id']:r['visual_seconds_shared'] for r in raw}.values())
                for name in names:
                    records=[r for r in raw if r['arm']==name]
                    ordered(expected,[r['id'] for r in records])
                    streams[name]=iter(records)
            for row in block:
                identity=None
                for q in row['questions']:
                    answers={a:next(streams[a]) for a in arms}
                    check(q,row,answers,cfg,smoke)
                    current=[(a,v['pixels'],v['visual_hashes'],v['selected']) for a,v in answers.items()]
                    assert identity is None or identity==current
                    identity=current
                    for a,v in answers.items():
                        counters[a]+=1
                        if not smoke:
                            outputs[a].write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n')
    assert set(counters.values())=={len(qids)}
    report=dict(images=len(rows),requests=dict(counters),total=sum(counters.values()),
                group_seconds=timings,locks=lock(cfg),finished=time.time())
    if smoke:
        report.update(folders=[str(f) for f in folders],direct_prefill_exact=8*11)
        dump(root/'validated.json',report)
    else:
        partial.rename(root/'predictions')
        report.update(sha256={p.name:sha(p) for p in (root/'predictions').glob('*.jsonl')})
        dump(root/'accepted.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--smoke',nargs=2)
    args=p.parse_args()
    cfg=json.loads(CFG.read_bytes())
    reconcile(cfg,[Path(cfg['root'])/d for d in (args.smoke or ['blocks','blocks'])],bool(args.smoke))
