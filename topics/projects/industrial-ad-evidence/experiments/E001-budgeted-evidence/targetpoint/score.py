"""NV01. Fixed-grid location, ordered assignment, target exchange and wrong-image controls."""
from pathlib import Path
import re,runpy
from collections import Counter
from common import parent_file,read_jsonl,sha,save
from locofields.freeze import dump
from targetpoint.ask import CAP,questions,METHODS
from targetpoint.cells import load_panel,cell
from pointqa.boxrules import parse_box,center,area
from scorecard import parents,read,table

def rc(k):
    assert 1<=k<=15
    return 1+(k-1)//5,1+(k-1)%5

def decode(question,answer):
    text=answer['raw']
    if question.startswith('box_'):
        kind,b=parse_box(text,answer['stop'])
        return dict(state=kind,value=cell(*center(b)) if b else None,area=area(b),box=b)
    m=re.fullmatch(r'([1-3])\s+([1-5])',text.strip())
    if m and answer['stop']=='eos':
        v,w=map(int,m.groups())
        return dict(state='ok',value=5*(v-1)+w)
    return dict(state='format' if answer['stop']=='eos' else 'cap',value=None)

def rates(truth,pred):
    n=len(truth)
    assert n==len(pred) and n>1 and all(a!=b for a,b in truth)
    ord_hits=sum(a==b for a,b in zip(truth,pred))
    swap=sum(a==b[::-1] for a,b in zip(truth,pred))
    repeated=sum(x==y and x is not None for x,y in pred)
    invalid=sum(not all(r) for r in pred)
    wrong=sum(x==y for i,x in enumerate(pred) for j,y in enumerate(truth) if i!=j)/(n-1)
    return dict(n=n,joint=ord_hits,exchanged=swap,equal=repeated,invalid_pair=invalid,
        distinct_wrong=n-ord_hits-swap-repeated-invalid,mismatch_expectation=wrong,
        double=sum(x[0]==y[0] for x,y in zip(pred,truth)),empty=sum(x[1]==y[1] for x,y in zip(pred,truth)))

def summarize(rows):
    joint=[];separate=[];align=[]
    truth=[tuple(r['goal']) for r in rows]
    for m in (*METHODS,'blind','rgb'):
        versions=('color',) if m=='rgb' else ('box','cell')
        pred={}
        for v in versions:
            pred[v]=[tuple(t['value'] for t in r['out'][m][v]) for r in rows]
            joint.append(dict(method=m,question=v,**rates(truth,pred[v])))
            for k,target in enumerate(('double','empty')):
                data=[r['out'][m][v][k] for r in rows]
                ans=[r['value'] for r in data]
                valid=[(r,g[k]) for r,g in zip(ans,truth) if r]
                other=sum(a==g[k] for i,a in enumerate(ans) for j,g in enumerate(truth) if i!=j)/(len(rows)-1)
                separate.append(dict(method=m,question=v,target=target,n=len(rows),valid=len(valid),
                          hits=sum(a==b for a,b in valid),wrong_target=sum(a==b[1-k] for a,b in zip(ans,truth)),
                          modes=len(set(a for a,b in valid)),row=sum(rc(a)[0]==rc(b)[0] for a,b in valid),
                          col=sum(rc(a)[1]==rc(b)[1] for a,b in valid),wrong_image_expected=other,
                          area_mean=sum(r['area'] for r in data if r['value'])/len(valid)
                              if v=='box' and valid else ''))
        if m!='rgb':
            for k,goal in enumerate(('double','empty')):
                x,y=pred['box'],pred['cell']
                common=sum(bool(a[k] and a[k]==b[k]) for a,b in zip(x,y))
                correct=sum(a[k]==b[k]==g[k] for a,b,g in zip(x,y,truth))
                align.append(dict(method=m,target=goal,n=len(rows),same_cell=common,both_correct=correct))
    table('joint.csv',joint);table('target.csv',separate);table('agreement.csv',align)

def main():
    ids=parents()
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_targetpoint.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    panel,run=ids[:2]
    hdr=read(run)
    assert hdr['inputs'][0]==panel and hdr['n']==11 and hdr['calls']==34 and hdr['keys']==list(questions())
    assert hdr['prompts']==questions() and hdr['methods']==list(METHODS) and hdr['cap']==CAP
    assert len(hdr['checks'])==8
    path=parent_file(panel,'targets.jsonl')
    assert sha(path.read_bytes())==read(panel)['targets']
    g=read_jsonl(path)
    raw=read_jsonl(parent_file(run,'read.jsonl'))
    blind=read(run,'blind.json')
    items=[]
    for r,x,t in zip(load_panel(panel),raw,g,strict=True):
        assert r['ticket']==x['ticket']==t['ticket'] and x['sha256']==r['sha256']
        assert x['templates']==raw[0]['templates'] and len(set(x['templates']))==4
        o=dict(rgb=dict(color=[dict(value=i,state='ok') for i in t['rgb']]))
        for m,z in {**x['arms'],'blind':blind}.items():
            if m!='blind':
                assert z['selected']==(list(range(196)) if m=='full' else [i for i in range(196) if i%2==0 and i//14%2==0])
            a=[decode(k,q) for k,q in zip(questions(),z['answers'],strict=True)]
            o[m]=dict(box=a[:2],cell=a[2:])
        items.append(dict(ticket=x['ticket'],goal=[t['double'],t['empty']],out=o))
    summarize(items)
    save('summary.json',dict(inputs=ids,tests=tests,items=dump('decoded',items),
         repaired=sum(bool(x['repair']) for x in raw),max_logit=max(x['diff'] for x in hdr['checks']),
         top=sum(x['top_match'] for x in hdr['checks']),native=sum(x['native'] for x in hdr['checks'])))
if __name__=='__main__':main()
