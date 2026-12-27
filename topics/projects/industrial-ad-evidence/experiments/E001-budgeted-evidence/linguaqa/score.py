"""NS01. Exact NO01/02 regression before any reported contrast."""
from pathlib import Path
import runpy
import numpy as np
from common import save,read_jsonl,parent_file,sha
from fruitqa.design import images,targets,WORDS
from linguaqa.design import ARMS,SOURCES,KEYS,prompts
from linguaqa.measure import parse_rows,edges,moves,counts,agreement,matched
from locofields.freeze import dump
from scorecard import parents,read,table

def gather(design,rid,raw,mass):
    z=read(rid)
    assert z['inputs'][:3]==[design,raw,mass] and z['questions']==prompts()
    hdr=read(design)
    panel=hdr['panel']
    assert z['panel']==panel and z['arms']==list(ARMS) and z['calls']==192 and z['n']==19
    assert z['tokens']==read(raw)['tokens']==read(mass)['tokens']
    assert len(z['checks'])==12 and z['cap']==10 and z['words']==list(WORDS)
    path=parent_file(panel,'targets.jsonl')
    assert sha(path.read_bytes())==read(panel)['targets']
    targets_list=read_jsonl(path)
    rows=images(panel)
    old=read_jsonl(parent_file(raw,'read.jsonl'))
    restored=read_jsonl(parent_file(mass,'mass.jsonl'))
    cur=read_jsonl(parent_file(rid,'read.jsonl'))
    blind={x:read(rid,'blind'+x+'.json') for x in 'AB'}
    assert blind['A']['answers'][:5]==read(raw,'blind.json')['answers'][:5]
    got=[]
    for q,g,x,r,d in zip(rows,targets_list,old,restored,cur,strict=True):
        assert q['ticket']==g['ticket']==x['ticket']==r['ticket']==d['ticket']
        assert q['sha256']==x['sha256'] and x['meta']['392']==d['meta'] and d['same']==25
        out={};first={}
        for k in ARMS:
            a=d['arms']['A'][k]
            prior=(x if k=='full' else r)['arms'][k]
            assert a['templates'][:5]==prior['templates'][:5] and a['answers'][:5]==prior['answers'][:5]
            for v in 'AB':
                rec=d['arms'][v][k]
                assert rec['answers'][-1]==prior['answers'][8]
                assert rec['selected']==prior['selected'] and rec['content']==prior['content']
                assert rec['templates']==cur[0]['arms'][v]['full']['templates']
        for s in SOURCES:
            i=0 if s[0]=='E' else 5
            bins=dict(d['arms'][s[1]],blind=blind[s[1]])
            out[s]={};first[s]={}
            for k,pack in bins.items():
                assert len(pack['answers'])==11 and len(set(pack['templates']))==11
                a=pack['answers'][i:i+5]
                assert all(len(b['scores'])==len(WORDS) and np.isfinite(b['scores']).all()
                        and 0<len(b['tokens'])<=10 for b in a)
                out[s][k]=parse_rows(a)
                first[s][k]=dict(zip(KEYS,a,strict=True))
        got.append(dict(ticket=q['ticket'],qty=g['qty'],truth=targets(*g['qty']),out=out,raw=first))
    return got,dict(n=len(got),model=z['model'],prior=sum(d['same'] for d in cur),repairs=sum(bool(d['meta']['repair']) for d in cur),
            top=sum(c['top_match'] for c in z['checks']),word_delta=max(c['pair'] for c in z['checks']))

def main():
    ids=parents()
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_linguaqa.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    data,check=gather(*ids[:4])
    for f in (counts,matched,agreement,moves,edges):
        lines=list(f(data))
        table(f.__name__+'.csv',lines)
    summary=dump('answers',[{k:v for k,v in r.items() if k!='raw'} for r in data])
    save('summary.json',dict(inputs=ids,checks=check,tests=tests,answers=summary))
if __name__=='__main__':main()
