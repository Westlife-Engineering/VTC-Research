"""Reconcile blind and observed tickets, verify order controls, and save paired counts."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import runpy
from common import save, parent_file, read_jsonl, sha
from locofields.freeze import dump
from scorecard import parents, read, table
from juicerule.review import panel
from juicerule.design import ARMS, CASES, CAP, WORDS, questions
from juicerule.measure import change, evaluate, extract, flags, score

def validate(read_id,review_id):
    meta=read(read_id)
    assert meta['inputs'][0]==review_id and meta['n']==18 and meta['calls']==(3*18+10)*5
    assert meta['prompts']==questions() and meta['words']==WORDS and meta['cap']==CAP
    assert len(meta['checks'])==9
    photos=parent_file(read_id,'read.jsonl')
    assert sha(photos.read_bytes())==meta['photos']
    rows=read_jsonl(photos)
    source=panel(review_id,'bottles')
    target={r['ticket']:r['liquid']+r['icon'] for r in panel(review_id,'review')}
    assert len(rows)==len(source)==18 and Counter(target[r['ticket']] for r in source)=={s:2 for s in CASES}
    for r,s in zip(rows,source):
        assert all(r[k]==v for k,v in s.items())
        assert set(r['arms'])==set(ARMS)
        expected=dict(full=list(range(196)),mean=[i for i in range(196) if i%2==0 and i//14%2==0],
                      center=[i for i in range(196) if 4<=i//14<11 and 3<=i%14<10])
        for a,x in r['arms'].items():
            assert x['ix']==expected[a] and x['templates']==rows[0]['arms']['full']['templates']
            assert len(set(x['templates']))==26 and len(x['answers'])==26
    assert sha(parent_file(read_id,'records.json').read_bytes())==meta['records']
    text={k:extract(v) for k,v in read(read_id,'records.json').items()}
    assert set(text)==set(CASES)|{'blind'}
    return rows,target,text,meta['checks']

def main():
    ids=parents()
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_juicerule.py'))
    passed=[]
    for k,v in tests.items():
        if k.startswith('test_'):
            v()
            passed.append(k)
    rows,truth,text,checks=validate(ids[1],ids[0])
    data={arm:[] for arm in (*ARMS,'blind','given')}
    for row in rows:
        t=row['ticket']
        s=truth[t]
        for arm in data:
            z=extract(row['arms'][arm]) if arm in ARMS else text[s if arm=='given' else arm]
            data[arm].append(dict(ticket=t,arm=arm,**evaluate(z,s,text)))
    counts=[]; pairs=[]; fields=[]; by_case=[]; shifts=[]; cross=[]
    for arm,sub in data.items():
        for method in ('direct','target','lookup','compare','transcript','correct_color','correct_icon'):
            if arm in ('blind','given') and method not in ('direct','target'):
                continue
            total,p=score(sub,arm,method)
            counts.append(total)
            pairs.extend(p)
        for s in ('all',*CASES):
            g=[r for r in sub if s=='all' or r['case']==s]
            fields.append(dict(arm=arm,case=s,n=len(g),invalid=sum('?' in r['observed'] for r in g),
                **{k:sum(flags(g,k,'photo')) for k in ('liquid','icon','both')},
                **{k:sum(flags(g,k,'order')) for k in ('direct','target','lookup') if arm in ARMS or k!='lookup'}))
            if arm in ARMS and s!='all':
                by_case.append(dict(arm=arm,case=s,**dict(Counter(r['observed'] for r in g))))
        if arm in ARMS:
            for fields_right in (False,True):
                for target_right in (False,True):
                    part=[d for r in sub if (r['case']==r['observed'])==fields_right
                          for d in r['orders'].values() if (d['target']==d['desired'])==target_right]
                    cross.append(dict(arm=arm,both_fields=int(fields_right),target_right=int(target_right),
                          n=len(part),direct=sum(d['direct']==d['gold'] for d in part),
                          keep=sum(d['gold']=='K' for d in part),
                          keep_right=sum(d['direct']==d['gold']=='K' for d in part),
                          replace_right=sum(d['direct']==d['gold']!='K' for d in part)))
            for unit in ('photo','order'):
                for x,y in [('direct','lookup'),('direct','compare'),('direct','transcript'),('compare','lookup'),
                            ('lookup','correct_color'),('lookup','correct_icon')]:
                    shifts.append(change(data,arm,arm,x,y,unit))
                shifts.append(change(data,arm,'given','direct','direct',unit))
    for a,b in combinations(ARMS,2):
        for unit in ('photo','order'):
            for k in ('direct','target','lookup','compare','transcript')+(('liquid','icon','both') if unit=='photo' else ()):
                shifts.append(change(data,a,b,k,k,unit))
    for name,values in [('decisions',counts),('pairs',pairs),('fields',fields),('shifts',shifts),('joint',cross),('confusion',by_case)]:
        table(name+'.csv',values)
    save('summary.json',dict(inputs=ids,tests=passed,checked=len(checks),native=sum(x['native'] for x in checks),
          top=sum(x['top_match'] for x in checks),max_diff=max(x['diff'] for x in checks),
          repairs=sum(bool(r['repair']) for r in rows),digest=dump('scored',sum(data.values(),[]))))
if __name__=='__main__':
    main()
