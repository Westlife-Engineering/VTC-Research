"""OT02. Full ID and replay checks. Keep all no-location cases in board totals."""
from collections import Counter,defaultdict
from pathlib import Path
import runpy
from common import save,read_jsonl,parent_file,sha
from scorecard import parents,read,table
from trayproof.audit import diagnostics,partition,recheck
from trayproof.design import PROMPT,CAP
from trayproof.effects import trace,effects
from trayproof.repair import schedules,updated
from trayproof.score import validate,predict,GROUPS

def validate_edits(panel,rid,old):
    p = parent_file(rid,'edited.jsonl')
    summary = read(rid)
    assert summary['edited']==sha(p.read_bytes()) and summary['cap']==CAP and summary['prompt']==PROMPT
    rows = panel['rows']
    seen,preds = {},{}
    src = iter(read_jsonl(p))
    repeats = 0
    for j in range(0,len(rows),6):
        g = rows[j:j+6]
        for a,edit,i,xs in schedules(g,panel['donor']):
            for r,x in zip(g,xs,strict=True):
                rec = next(src)
                t = r['query']['ticket']
                key = t,a,edit,i
                assert key==(rec['ticket'],rec['arm'],rec['edit'],rec['slot']) and key not in preds
                assert rec['meta']['visual']==0 and rec['meta']['text']==135
                assert 0<len(rec['answer']['tokens'])<=CAP
                digest = rec['meta']['ids']
                assert seen.setdefault(tuple(x),digest)==digest
                if edit=='repeat':
                    repeats+=1
                    assert rec['answer']==old[t,a]['answer'] and rec['meta']==old[t,a]['meta']
                preds[key]=rec
    assert next(src,None) is None and len(preds)==48*78 and repeats==144
    assert len(seen)==len(set(seen.values()))
    return preds,repeats,len(seen)

def main():
    ids = parents()
    pid,rid,score,edited,previous = ids
    assert read(previous)["inputs"]==ids[:-1]
    assert read(score)['inputs']==[pid,rid] and read(edited)['inputs']==read(rid)['inputs']+[rid,score]
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_trayproof_repair.py'))
    suite = [k for k in tests if k.startswith('test_')]
    assert len(suite)==4
    for k in suite:
        tests[k]()
    panel = read(pid,'panel.json')
    rows,d,cuts = panel['rows'],panel['donor'],panel['cuts']
    out,tokens = validate(rid,pid,rows)
    preds,repeats,distinct = validate_edits(panel,edited,out)
    chains,stats,steps,health = [],[],[],[]
    diagnostics(panel)
    for role in GROUPS:
        group = [r for r in rows if r['role']==role]
        values = {}
        for label in ('gold','read','first','gate'):
            for edit in (('normal',) if label in ('gold','gate') else ('normal','ideal')):
                for k in (('',) if label=='gold' else ('16','4')):
                    arm = label+k
                    traces = []
                    totals = defaultdict(Counter)
                    controls = defaultdict(Counter)
                    for r in group:
                        p = predict(r,arm,out,cuts)
                        after = [updated(r,d,arm,edit,i,cuts,preds) for i in range(15)]
                        partition(r,d,arm,edit,after,p,controls)
                        traces.append(trace(r['gold'],p,after))
                        for scope,rec in effects(r['gold'],p,after):
                            totals[scope].update(rec)
                    spec = dict(role=role,arm=arm,edit=edit)
                    counts = {m:sum(t[m] for t in traces) for m in traces[0]}
                    assert counts['pre']==next(z['exact'] for z in read(score)['stats'] if z['role']==role and z['arm']==arm)
                    chains.append(dict(**spec,n=len(group),**counts))
                    values[arm,edit]=traces
                    for name,ct in sorted(controls.items()):
                        health.append(dict(**spec,scope=name,**{u:int(v) for u,v in ct.items()}))
                    for scope,ct in sorted(totals.items()):
                        assert ct['n']==ct['accept']+ct['reject']+ct['bad']
                        stats.append(dict(**spec,scope=scope,**{u:int(v) for u,v in ct.items()}))
                if label=='gold':
                    continue
                for key in ('chain','strict'):
                    pairs = [(x[key],y[key]) for x,y in zip(values[label+'16',edit],values[label+'4',edit])]
                    steps.append(dict(role=role,arm=label,edit=edit,key=key,n=len(pairs),
                        both=pairs.count((True,True)),lost=pairs.count((True,False)),
                        gained=pairs.count((False,True)),neither=pairs.count((False,False))))
    corrected = [recheck(previous,key+'.csv',records) for key,records in [('repair',stats),('chains',chains),('step',steps)]]
    table('health.csv',health)
    table('repair.csv',stats)
    table('chains.csv',chains)
    table('step.csv',steps)
    save('summary.json',dict(inputs=ids,n=len(rows),tests=suite,checked=len(preds),repeats=repeats,
         normalized=corrected,distinct_tables=distinct,chains=chains))

if __name__=='__main__':
    main()
