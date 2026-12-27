"""RJ02. Audit re-used images against RJ01. Do not give binary decisions credit for fruit identity."""
from itertools import groupby
from pathlib import Path
import runpy
from common import parent_file, read_jsonl, sha, save
from scorecard import parents, read, table
from locofields.freeze import dump
from juicerule.design import CASES, RULES, CAP
from juicerule.codes import ARMS, WORDS, prompts, interpret
from juicerule.measure import lookup

def binary(x):
    return 'X' if x in ('B','C','O') else x

def validate(ids):
    review,old,scored,run=ids
    meta=read(run)
    assert meta['inputs'][0]==review and meta['inputs'][2:]==[old,scored]
    assert read(scored)['inputs'][:2]==[review,old]
    assert meta['cap']==CAP and meta['words']==WORDS and meta['prompts']==prompts()
    assert len(meta['checks'])==6 and meta['calls']==(18*2+10)*4
    path=parent_file(run,'read.jsonl')
    assert sha(path.read_bytes())==meta['photos']
    rows=read_jsonl(path)
    ref=read_jsonl(parent_file(old,'read.jsonl'))
    assert len(rows)==len(ref)==18 and len({r['ticket'] for r in rows})==18
    for r,s in zip(rows,ref):
        assert all(r[k]==s[k] for k in ['ticket','pixels','sha256']) and set(r['arms'])==set(ARMS)
        for a,z in r['arms'].items():
            assert set(z['answers'])==set(prompts())
            assert all(z[k]==s['arms'][a][k] for k in ('ix','content'))
    assert sha(parent_file(run,'records.json').read_bytes())==meta['records']
    text=read(run,'records.json')
    assert set(text)=={'blind',*CASES} and all(set(z['answers'])==set(prompts()) for z in text.values())
    base=read_jsonl(parent_file(scored,'scored.jsonl'))
    return rows,text,base,meta['checks']

def count(items,arm,key,task):
    tests=key.split('+')
    judge=binary if task=='binary' else lambda x:x
    def right(r):
        return all(judge(r[k])==judge(r['gold']) for k in tests)
    return dict(arm=arm,task=task,method=key,n=len(items),
        right=sum(right(r) for r in items),all6=sum(all(right(r) for r in group) for _,group in groupby(items,lambda x:x['ticket'])),
        keep=sum(r['gold']=='K' and right(r) for r in items),
        replace=sum(r['gold']!='K' and right(r) for r in items),
        said_keep=sum(all(r[k]=='K' for k in tests) for r in items),
        invalid=sum(any(r[k]=='?' for k in tests) for r in items),
        changed=sum(len({judge(r[k]) for k in tests})>1 for r in items),
        gained=sum(right(r) and judge(r['original'])!=judge(r['gold']) for r in items),
        lost=sum(not right(r) and judge(r['original'])==judge(r['gold']) for r in items))

def main():
    ids=parents()
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_juicerule_codes.py'))
    passed=[]
    for k,v in suite.items():
        if k.startswith('test_'):
            v()
            passed.append(k)
    rows,text,base,checks=validate(ids)
    details=[];totals=[]
    for arm in (*ARMS,'blind','given'):
        old=[r for r in base if r['arm']==arm]
        assert [r['ticket'] for r in old]==[r['ticket'] for r in rows]
        items=[]
        for r,source in zip(rows,old):
            s=source['case']
            z=(r['arms'][arm] if arm in ARMS else text[s if arm=='given' else arm])['answers']
            for rule in RULES:
                ref=source['orders'][rule+'0']
                assert ref['gold']==lookup(s,rule)
                items.append(dict(arm=arm,ticket=r['ticket'],rule=rule,gold=ref['gold'],original=ref['direct'],
                                  **{k:interpret(k,z[k+rule]) for k in ('first','last','keep','replace')}))
        assert len(items)==108 and sum(r['gold']=='K' for r in items)==36
        for task in ('action','binary'):
            keys=['original','first','last','first+last']
            if task=='binary':
                keys+=['keep','replace','keep+replace']
            for key in keys:
                totals.append(count(items,arm,key,task))
        details.extend(items)
    shifts=[]
    left=[d for d in details if d['arm']=='full']
    right=[d for d in details if d['arm']=='mean']
    assert all((x['ticket'],x['rule'],x['gold'])==(y['ticket'],y['rule'],y['gold'])
               for x,y in zip(left,right,strict=True))
    for key in ('original','first','last','first+last','keep','replace','keep+replace'):
        fn=binary if key.startswith(('keep','replace')) else lambda x:x
        def ok(row):
            return all(row[k]==fn(row['gold']) for k in key.split('+'))
        z=[(ok(x),ok(y)) for x,y in zip(left,right)]
        shifts.append(dict(method=key,n=len(z),full=sum(a for a,b in z),mean=sum(b for a,b in z),
                           gained=z.count((False,True)),lost=z.count((True,False))))
    table('code_shifts.csv',shifts)
    table('codes.csv',totals)
    save('summary.json',dict(inputs=ids,tests=passed,checked=len(checks),native=sum(x['native'] for x in checks),
          top=sum(x['top_match'] for x in checks),max_diff=max(x['diff'] for x in checks),
          repairs=sum(bool(r['repair']) for r in rows),digest=dump('codes',details)))
if __name__=='__main__':
    main()
