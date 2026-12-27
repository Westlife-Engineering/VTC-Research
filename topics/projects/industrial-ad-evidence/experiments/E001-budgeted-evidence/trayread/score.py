"""NY01. Paired scoring. Missing counts never get reconstructed or imputed."""
from pathlib import Path
from collections import defaultdict,Counter
import runpy
from common import parent_file,read_jsonl,sha,save
from locofields.freeze import dump
from scorecard import table,read,parents
from targetpoint.cells import load_panel
from targetpoint.local_measure import parse as parse_single
from trayread.design import TOWERS,MODES,SIZES,PROMPT
from trayread.measure import parse,stats,compare

def decode(a,reverse=False):
    v=parse(a)
    w=parse(a,True)
    if v is not None:assert w==v
    if reverse:
        v=v[::-1] if v else None
        w=w[::-1] if w else None
    return v or [-1]*15,w or [-1]*15

def main():
    ids=parents()
    pn,rid,board,local=ids[:4]
    tests=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_trayread.py'))
    names=[k for k in tests if k.startswith('test_')]
    for k in names:tests[k]()
    h=read(rid)
    assert h['inputs'][0]==pn and h['inputs'][2]==board and read(board)['inputs'][2]==local
    assert h['n']==11 and h['calls']==25 and h['prompt']==PROMPT and len(h['checks'])==24
    panel=load_panel(pn)
    tickets=[r['ticket'] for r in panel]
    p=parent_file(pn,'targets.jsonl')
    assert sha(p.read_bytes())==read(pn)['targets']
    goals={t['ticket']:[t['double'],t['empty']] for t in read_jsonl(p)}
    assert list(goals)==tickets
    rows=read_jsonl(parent_file(rid,'joint.jsonl'))
    data={(r['ticket'],r['tower'],r['mode'],r['size']):r for r in rows}
    assert len(data)==len(rows)==11*24
    prior=read_jsonl(parent_file(board,'board.jsonl'))
    crop=read_jsonl(parent_file(local,'local.jsonl'))
    blind=read(rid,'blind.json')
    items=[]
    def add(t,tower,mode,size,v,w,text,answers):
        assert len(v)==len(w)==15
        items.append(dict(ticket=t,tower=tower,mode=mode,size=size,values=v,loose=w,
                 text=text,queries=len(answers),cost=sum(len(a['tokens']) for a in answers),
                 steps=max([len(a['tokens'])-1 for a in answers],default=0),
                 cap=int(any(a['stop']=='cap' for a in answers)),stats=stats(v,goals[t])))
    for t,b,c in zip(tickets,prior,crop,strict=True):
        assert b['ticket']==t==c['ticket']
        for size in SIZES:
            for tower in TOWERS:
                rec={m:data[t,tower,m,size]['record'] for m in MODES}
                assert len({rec[m]['content'] for m in ('grouped','gaps','spaces','marked')})==1
                assert len({rec[m]['ids'] for m in ('raster','grouped','gaps')})==1
                assert len({rec[m]['pos'] for m in ('spaces','marked','reverse')})==1
                assert rec['marked']['text']==rec['spaces']['text']==rec['raster']['text']+28
                if size==240:assert rec['grouped']['content']==b['arms'][tower]['content']
                for m in MODES:
                    z=data[t,tower,m,size]
                    assert rec[m]['visual']==size
                    assert rec[m]['pos']==data[t,'board',m,size]['record']['pos']
                    v,w=decode(z['answer'],m=='reverse')
                    add(t,tower,m,size,v,w,rec[m]['text'],[z['answer']])
        for tower,x,size in [('board',b['arms']['board'],240),('isolated',b['arms']['isolated'],240),
                            ('tile',c['arms']['tile16to4'],60)]:
            v=[parse_single(a) for a in x['answers']]
            add(t,tower,'independent',size,v,v,15*x['text'],x['answers'])
        v,w=decode(blind['answer'])
        add(t,'none','blind',0,v,w,blind['record']['text'],[blind['answer']])
        add(t,'none','ones',0,[1]*15,[1]*15,0,[])
    by=defaultdict(list)
    for x in items:by[(x['tower'],x['mode'],x['size'])].append(x)
    counts=[];costs=[]
    for (tower,m,size),g in by.items():
        assert [x['ticket'] for x in g]==tickets
        agg=sum((Counter(x['stats']) for x in g),Counter())
        loose=[stats(x['loose'],goals[x['ticket']]) for x in g]
        mis=[stats(x['values'],goals[u]) for x in g for u in tickets if x['ticket']!=u]
        assert len(mis)==110
        key=dict(tower=tower,mode=m,visual=size)
        counts.append(dict(**key,complete=sum(-1 not in x['values'] for x in g),
            different_lists=len({tuple(x['values']) for x in g if -1 not in x['values']}),
            **{k:agg[k] for k in g[0]['stats']},
            loose_complete=sum(-1 not in x['loose'] for x in g),
            loose_correct=sum(z['correct'] for z in loose),loose_both=sum(z['both'] for z in loose),
            mis_h0=sum(z['h0'] for z in mis)/10,mis_h2=sum(z['h2'] for z in mis)/10,
            mis_both=sum(z['both'] for z in mis)/10))
        text,={z['text'] for z in g}
        n,={z['queries'] for z in g}
        costs.append(dict(**key,text=text,prefill=text+size,questions=n,avg_tokens=sum(x['cost'] for x in g)/11,
            avg_steps=sum(x['steps'] for x in g)/11,max_steps=max(x['steps'] for x in g),cap=sum(x['cap'] for x in g)))
    order=[]
    fields=tuple(compare([1]*15,[1]*15))
    for tower in TOWERS:
        for size in SIZES:
            rows=[]
            for t in tickets:
                u=parse(data[t,tower,'marked',size]['answer'])
                v=parse(data[t,tower,'reverse',size]['answer'])
                if u and v:rows.append(compare(u,v))
            order.append(dict(tower=tower,visual=size,n=len(rows),**{k:sum(x[k] for x in rows) for k in fields}))
    table('records.csv',counts)
    table('cost.csv',costs)
    table('order.csv',order)
    save('summary.json',dict(inputs=ids,tests=names,records=dump('decisions',items),
          checks=len(h['checks']),top=sum(x['top'] for x in h['checks']),native=sum(x.get('native',False) for x in h['checks']),
          max_diff=max(x['diff'] for x in h['checks']),blind=blind['check']))
if __name__=='__main__':main()
