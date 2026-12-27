"""OT01. Score complete decisions and their first token on every original tray."""
from collections import Counter
from pathlib import Path
import runpy
from common import save, parent_file, read_jsonl, sha
from scorecard import parents, read, table
from trayproof.design import ARMS, CAP, PROMPT, parse, match, fields, gate

METHODS = ARMS+('first16','first4','gate16','gate4')
GROUPS = ('normal','single','pair')

def validate(rid,pid,rows):
    h = read(rid)
    assert h['inputs'][0]==pid and h['prompt']==PROMPT and h['arms']==list(ARMS) and h['cap']==CAP
    p = parent_file(rid,'decisions.jsonl')
    assert sha(p.read_bytes())==h['decisions']
    preds = read_jsonl(p)
    expected = [(r,a) for j in range(0,len(rows),6) for a in ARMS for r in rows[j:j+6]]
    out = {}
    for (r,a),d in zip(expected,preds,strict=True):
        key = (r['query']['ticket'],a)
        assert key==(d['ticket'],d['arm']) and key not in out
        k = a[5:] if a.startswith('image') else None
        assert d['meta']['content']==(r[k]['content'] if k else None)
        assert d['meta']['visual']==(15*int(k) if k else 0)
        assert 0<len(d['answer']['tokens'])<=CAP
        out[key]=d
    assert len(out)==len(rows)*len(ARMS)
    return out,h['tokens']

def predict(row,arm,decisions,cuts):
    if arm in ARMS:
        return parse(decisions[row['query']['ticket'],arm]['answer'])
    if arm.startswith('first'):
        return fields(row[arm[5:]]['counts'])
    k = arm[4:]
    return gate(row[k]['margins'],cuts[k])

def main():
    pid,rid = parents()
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/'tests/test_trayproof.py'))
    suite = [k for k in tests if k.startswith('test_')]
    assert len(suite)==3
    for k in suite:
        tests[k]()
    panel = read(pid,'panel.json')
    rows = panel['rows']
    out,tokens = validate(rid,pid,rows)
    stats,trans,cost = [],[],[]
    for a in ARMS:
        u = [d for (t,k),d in out.items() if k==a]
        cost.append(dict(arm=a,n=len(u),visual=u[0]['meta']['visual'],
            text_min=min(d['meta']['text'] for d in u),text_max=max(d['meta']['text'] for d in u),
            generated=sum(len(d['answer']['tokens']) for d in u)))
    for role in GROUPS:
        group = [r for r in rows if r['role']==role]
        hits = {}
        for a in METHODS:
            v = [predict(r,a,out,panel['cuts']) for r in group]
            hits[a] = [match(r['gold'],p) for r,p in zip(group,v)]
            loc = sum(bool(p) and r['gold'][p[0]]!=1 for r,p in zip(group,v))
            rec = dict(role=role,arm=a,n=len(v),bad=v.count(None),accept=v.count(()),
                reject=sum(bool(p) for p in v),location=loc,exact=sum(hits[a]),
                empty=sum(bool(p) and p[1]==0 and r['gold'][p[0]]==0 for r,p in zip(group,v)),
                extra=sum(bool(p) and p[1]==2 and r['gold'][p[0]]==2 for r,p in zip(group,v)))
            if a in ARMS:
                answers = [out[r['query']['ticket'],a]['answer'] for r in group]
                first = Counter(z['tokens'][0] for z in answers)
                rec.update(first_pass=first[tokens[0]],first_fail=first[tokens[1]],cap=sum(z['stop']=='cap' for z in answers))
                if a.startswith('read') or a=='gold':
                    tables = [r['gold'] if a=='gold' else r[a[4:]]['counts'] for r in group]
                    rec.update(table_exact=sum(match(y,p) for y,p in zip(tables,v)),
                               spurious=sum(bool(p) and not match(y,p) for y,p in zip(tables,v)),
                               missed=sum(p==() and not match(y,p) for y,p in zip(tables,v)))
            stats.append(rec)
        for name in ('read','image','first','gate'):
            b,c = hits[name+'16'],hits[name+'4']
            trans.append(dict(role=role,arm=name,n=len(b),both=sum(x and y for x,y in zip(b,c)),
                lost=sum(x and not y for x,y in zip(b,c)),gained=sum(not x and y for x,y in zip(b,c)),
                neither=sum(not x and not y for x,y in zip(b,c))))
    table('base.csv',stats)
    table('change.csv',trans)
    table('cost.csv',cost)
    save('summary.json',dict(inputs=parents(),tests=suite,n=len(rows),stats=stats))

if __name__=='__main__':
    main()
