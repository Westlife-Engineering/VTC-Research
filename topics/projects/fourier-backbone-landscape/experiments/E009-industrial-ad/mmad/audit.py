"""Independently decode the raw token records and audit source denominators against E001."""
import csv
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer
import data
from run import CFG, lines, sha, dump


def inspect(cfg, root, csvdir, *, tasks=data.TASKS, average='MMAD three-task mean',
            expected=(196493, 640, 440)):
    data._protocol(data.E001_REPO)
    scorer=sys.modules['_e009_verified_e001_mmad.score']
    originals = {im['id']: im for im in lines(data.E001_RUN/'manifest.jsonl')}
    rows=lines(root/'manifest.jsonl')
    requests=[(im,q) for im in rows for q in im['questions']]
    for im,q in requests:
        full = originals[im['id']]
        assert full['questions'][int(q['id'].split('#q')[-1])-1]==q
        assert full['reference']==im['reference'] and full['sha256']==im['sha256']
    tokens={k:AutoTokenizer.from_pretrained(cfg[k],local_files_only=True) for k in ('vanilla','fourier')}
    @lru_cache(None)
    def decode(key, ids):
        return tokens[key].decode(list(ids),skip_special_tokens=True)
    task_table=list(csv.DictReader((csvdir/'task_results.csv').open()))
    changes=list(csv.DictReader((csvdir/'paired_comparison.csv').open()))
    score={}
    hits={}
    lengths=Counter()
    max_err=0.
    extra=0
    for arm in cfg['visual_rows']:
        sums=defaultdict(Counter)
        key='fourier' if arm.endswith('F') else 'vanilla'
        filename=root/'predictions'/(arm+'.jsonl')
        assert sha(filename)==json.loads((root/'accepted.json').read_bytes())['sha256'][filename.name]
        for (im,q),rec in zip(requests,scorer.jsonl(filename),strict=True):
            text=decode(key,tuple(rec['generated_ids']))
            assert text==rec['raw_response'] and rec['image_id']==im['id'] and q['id']==rec['id']
            lengths[len(rec['generated_ids'])]+=1
            extra+=int(q['task']==tasks[0] and len(q['options'])>2)
            for method,fn in [('fixed',scorer.parse_fixed),('strict_letter',scorer.parse_strict)]:
                answer=fn(text,q['options'])
                if method=='fixed':
                    assert rec['parsed']==answer
                good=answer==q['answer']
                for src in [im['source'],'ALL']:
                    for t in [q['task'],average]:
                        g=(method,src,t)
                        sums[g].update(n=1,correct=good,invalid=answer is None)
                        if good:
                            hits.setdefault((arm,*g),set()).add(q['id'])
                slot='normal' if 'good' in im['id'] else 'abnormal'
                sums[(method,im['source'],slot,q['task'])].update(n=1,correct=good)
        for method in ['fixed','strict_letter']:
            for src in data.SOURCES:
                parts=[]
                for s in ['normal','abnormal']:
                    c=sums[method,src,s,tasks[0]]
                    parts.append(c['correct']/c['n'])
                score[arm,method,src,tasks[0]]=50*sum(parts)
                for t in tasks[1:]:
                    c=sums[method,src,t]
                    score[arm,method,src,t]=100*c['correct']/c['n']
                score[arm,method,src,average]=sum(score[arm,method,src,t] for t in tasks)/len(tasks)
            for t in (*tasks,average):
                score[arm,method,'ALL',t]=sum(score[arm,method,src,t] for src in data.SOURCES)/4
        for r in task_table:
            if r['arm']!=arm:
                continue
            g=(r['parser'],r['source'],r['task'])
            assert all(int(r[k])==sums[g][k] for k in ('n','correct','invalid'))
            max_err=max(max_err,abs(float(r['estimate'])-score[(arm,*g)]))
    for r in changes:
        g=(r['parser'],r['source'],r['task'])
        a,b=r['candidate'],r['reference']
        new=hits.get((a,*g),set())
        old=hits.get((b,*g),set())
        assert len(new-old)==int(r['wrong_to_right']) and len(old-new)==int(r['right_to_wrong'])
        max_err=max(max_err,abs(float(r['estimate'])-(score[(a,*g)]-score[(b,*g)])))
    assert max_err < 1e-10 and extra==27*11 and sum(lengths.values())==expected[0]
    assert len(changes)==expected[1] and len(task_table)==expected[2]
    return dict(task_rows=len(task_table),paired_rows=len(changes),max_abs_error_pp=max_err,
                regenerated_responses=sum(lengths.values()),extra_option_detections=extra,
                generated_length_histogram=dict(lengths))


if __name__=='__main__':
    cfg=json.loads(CFG.read_bytes())
    root=Path(cfg['root'])
    audit=inspect(cfg,root,Path('../results/mmad'))
    dump(root/'independent-audit.json',audit)
    print(audit)
