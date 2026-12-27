"""OH00. Reconcile visible count and per-mask locations before model reads."""
from collections import Counter
from common import save,sha,read_jsonl,parent_file,expired
from locofields.data import queries,SAFE
from locofields.freeze import dump
from scorecard import parents,read,table

LOCK='099e5363f71fe1b844623b769aacab1e5c673585b883d523c911714e0c9f6211'

def code(r):
    cells=sorted(m['major'] for m in r['masks'])
    if r['kind']=='good':
        assert not cells and not r['name']
        return 'n'
    assert len(cells)==len(set(cells)) and r['kind']=='logical_anomalies'
    sign={'missing_pushpin':'-','1_additional_pushpin':'+'}[r['name']]
    return sign+('all' if len(cells)==15 else ','.join(map(str,cells)))

def load(run,k):
    h=read(run)
    p=parent_file(run,k+'.jsonl')
    assert sha(p.read_bytes())==h[k]
    return read_jsonl(p)

def inputs(run,key):
    rows=load(run,key)
    assert len({r['ticket'] for r in rows})==len(rows) and all(set(r)==set(SAFE) and r['category']=='pushpins' for r in rows)
    return rows

def main():
    ids=parents()
    assert read(ids[1])['inputs'][0]==ids[0]
    audits=load(ids[1],'geometry')
    digest=sha(' '.join(map(code,audits)).encode())
    # Review 1 missed the diagonal pin at slot 9 on the third tray.
    first=list(map(code,audits))
    assert first[2]=='n'
    first[2]='-9'
    assert sha(' '.join(first).encode())==LOCK and digest=='f1a3e1b84a3f02120553ce980372adedc9a2aa94ca3c5f8049b928a8873f3f91'
    q={r['ticket']:r for r in queries(ids[0])}
    fit=[];ev=[];targets=[];tally=[]
    for j,r in enumerate(audits):
        expired()
        assert r['index']==j
        s=code(r)
        cells=sorted(m['major'] for m in r['masks'])
        ok=all(m['major']==m['box']==m['centroid'] for m in r['masks'])
        k=len(cells)
        label={'n':1,'-':0,'+':2}[s[0]]
        role=('fit' if len(fit)<12 else 'normal') if not k else (
            'uncertain' if not ok else 'single' if k==1 else 'all' if k==15 else 'multi')
        item=dict(ticket=r['ticket'],role=role,goal=label,cells=cells,yellow=r['yellow'],
                  share=min([m['share'] for m in r['masks']] or [1.0]))
        tally.append(item)
        if role in ('all','uncertain'):continue
        if role=='fit':
            fit.append(q[r['ticket']])
        else:
            ev.append(q[r['ticket']])
            targets.append(item)
    assert len(fit)==12 and len(audits)==79
    rec=[]
    for role,label in sorted(set((r['role'],r['goal']) for r in tally)):
        g=[r for r in tally if (r['role'],r['goal'])==(role,label)]
        ct=Counter(k for r in g for k in r['cells'])
        rec.append(dict(role=role,count=label,trays=len(g),changed=sum(ct.values()),slots=len(ct),
                        most=max(ct.values(),default=0),min_share=min(r['share'] for r in g) if ct else None))
    table('review.csv',rec)
    save('summary.json',dict(inputs=ids,manual=digest,tally=dump('tally',tally),fit=dump('fit',fit),
        queries=dump('queries',ev),targets=dump('targets',targets),n=len(ev),review=rec))
if __name__=='__main__':main()
