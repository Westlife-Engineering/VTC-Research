"""NV03. Joined slot and tray audits, no image-dependent slot selection."""
from pathlib import Path
import runpy
import numpy as np
from common import read_jsonl,parent_file,save,sha
from scorecard import parents,read,table
from locofields.freeze import dump
from targetpoint.cells import load_panel
from targetpoint.board import ARMS
from targetpoint.layout import PROMPT
from targetpoint.local_score import summarize
from targetpoint.local_measure import parse,target,score,choose

def changes(a,b,rows):
    ans=[]
    for j in (0,1,2):
        px=[(x,y) for by,g in rows for x,y,t in zip(by[a],by[b],g,strict=True) if t==j]
        ans.append(dict(before=a,after=b,true=j,n=len(px),changed=sum(x!=y for x,y in px),
                   recovered=sum(x!=j and y==j for x,y in px),lost=sum(x==j and y!=j for x,y in px),
                   both_right=sum(x==j and y==j for x,y in px),both_wrong=sum(x!=j and y!=j for x,y in px)))
    return ans

def main():
    ids=parents()
    pn,rid,prev,raw=ids[:4]
    suite=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_targetpoint_board.py'))
    tests=[k for k in suite if k.startswith('test_')]
    for k in tests:suite[k]()
    h=read(rid)
    assert h['inputs'][0]==pn and h['inputs'][2]==raw and read(prev)['inputs']==[pn,raw]
    assert h['methods']==list(ARMS) and h['n']==11 and h['calls']==55 and h['prompt']==PROMPT
    assert len(h['checks'])==len(ARMS)
    p=parent_file(prev,'decisions.jsonl')
    assert sha(p.read_bytes())==read(prev)['records']
    old={(a['ticket'],a['arm']):a for a in read_jsonl(p)}
    path=parent_file(pn,'targets.jsonl')
    assert sha(path.read_bytes())==read(pn)['targets']
    rows=read_jsonl(parent_file(rid,'board.jsonl'))
    items=[];cases=[];pairs=[]
    for i,(a,b,r) in enumerate(zip(load_panel(pn),read_jsonl(path),rows,strict=True),1):
        assert a['ticket']==b['ticket']==r['ticket'] and a['sha256']==r['sha256']
        assert r['checks']['multigrid']['equal'] and list(r['arms'])==list(ARMS)
        goals=[b['double'],b['empty']]
        by={}
        gold=target(*goals)
        for k,v in r['arms'].items():
            answers=v['answers']
            assert len(answers)==15 and v['template']==r['arms']['tile16']['template']
            by[k]=[parse(ans) for ans in answers]
            x=dict(ticket=a['ticket'],arm=k,values=by[k],goals=goals,stats=score(answers,goals))
            if k=='tile16':assert x==old[(a['ticket'],k)]
            items.append(x)
            z=np.asarray([ans['scores'] for ans in answers])
            cases.append(dict(index=i,ticket=a['ticket'],arm=k,chosen=choose(z),goals=goals,
                 wrong=[(j+1,u,t) for j,(u,t) in enumerate(zip(by[k],gold)) if u!=t],
                 true_empty_d01=float(z[goals[1]-1,0]-z[goals[1]-1,1]),
                 true_double_d21=float(z[goals[0]-1,2]-z[goals[0]-1,1])))
        pairs.append((by,gold))
        for k in ('always1','yellow_prior'):
            x=old[(a['ticket'],k)]
            assert x['goals']==goals
            items.append(x)
    methods=(*ARMS,'always1','yellow_prior')
    table('board_counts.csv',[summarize(k,[a for a in items if a['arm']==k]) for k in methods])
    table('board_changes.csv',[row for a,b in [('board','isolated'),('board','reset_full'),('reset_full','reset_isolated'),
              ('isolated','reset_isolated'),('isolated','tile16'),('reset_isolated','tile16')] for row in changes(a,b,pairs)])
    table('board_delta.csv',[dict(method=k,exact=sum(r['arms'][k]['delta']['equal'] for r in rows),
            max_abs=max(r['arms'][k]['delta']['max'] for r in rows),
            avg_relative=sum(r['arms'][k]['delta']['rel'] for r in rows)/len(rows),
            prefill_per_cell=16+rows[0]['arms'][k]['text'],
            tokens=sum(len(a['tokens']) for r in rows for a in r['arms'][k]['answers']))
            for k in ARMS])
    save('summary.json',dict(inputs=ids,records=dump('decisions',items),tests=tests,cases=dump('cases',cases),
          checks=len(h['checks']),top=sum(x['top_match'] for x in h['checks']),native=sum(x['native'] for x in h['checks']),
          max_logit=max(x['diff'] for x in h['checks']),repairs=sum(bool(z) for r in rows for z in r['repairs'])))
if __name__=='__main__':main()
