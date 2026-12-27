"""RD01. Rebuild matched groups from OT and check model-side receipt before scoring."""
from collections import defaultdict
from itertools import product
from common import parent_file, read_jsonl, save, sha
from scorecard import parents, read, table
from traybalance.design import ARMS, TASKS, WORDS, queries, select
from traybalance.measure import response, measure, independent, total, change, summarize


def protocol(n):
    for start in range(0,n,6):
        yield from product(ARMS,TASKS,(0,1),range(start,min(start+6,n)),(0,1))


def main():
    from pathlib import Path
    import runpy
    tests = runpy.run_path(str(Path(__file__).resolve().parents[1]/"tests/test_traybalance.py"))
    for key in ("test_group","test_transform","test_scope"):
        tests[key]()
    pred,design,panel = parents()
    rows = read(panel,'panel.json')['rows']
    source = {r['query']['ticket']:r for r in rows}
    labels = select(rows)
    h = read(pred)
    assert h['inputs'][0]==design and read(design)['inputs']==[panel]
    assert h['arms']==list(ARMS) and h['words']==list(WORDS)
    assert labels == read(design,'labels.json')
    q = queries(labels)
    assert q == read(design,'queries.json')
    file = parent_file(pred,'actions.jsonl')
    assert h['actions']==sha(file.read_bytes())
    records = read_jsonl(file)
    ts, pair, values = {}, {}, defaultdict(dict)
    for (arm,t,s,i,b),r in zip(protocol(len(q)),records,strict=True):
        assert (arm,t,s,i,b)==tuple(r[k] for k in ('arm','task','swap','row','reverse'))
        assert r['query']==q[i]
        meta = r['meta']
        assert meta['visual']==(32 if arm=='full' else 16)
        assert ts.setdefault((t,s,meta['visual']),meta)==meta
        assert pair.setdefault((arm,i,b),r['content'])==r['content']
        group = labels[i]
        values[arm,group['group']][group['kind'],t,b,s] = response(r,h['tokens'])
    checks = h['checks']
    assert len(checks)==30
    groups = [labels[i:i+3] for i in range(0,len(labels),3)]
    aggregate, detail, controls, all_rows = [],[],[],{}
    for arm in ARMS:
        outcomes, gaps = zip(*(measure(g,values[arm,i]) for i,g in enumerate(groups)))
        all_rows[arm] = outcomes
        detail.extend(summarize(arm,gaps))
        collisions = sum(pair[arm,i,0]==pair[arm,i,1] for i in range(len(q)))
        assert collisions == (33 if arm in ('cross','shared') else 0)
        # Across distinct pairs, verify there are no further exact collisions.
        assert len({pair[arm,i,b] for i in range(len(q)) for b in [0,1]})==66-collisions
        same = sum(v[k,t,0,s]==v[k,t,1,s] for (a,i),v in values.items() if a==arm
                   for k,t,b,s in v if b==0)
        if collisions:
            assert same==198
        invalid = sum(y is None for (a,i),v in values.items() if a==arm for y,d in v.values())
        aggregate.append(dict(arm=arm,visual=32 if arm=='full' else 16,groups=len(groups),
                              identical_content=collisions,same_read=same,invalid=invalid,**total(outcomes)))
    for w in ('16','4'):
        controls.append(dict(visual=int(w)*2,groups=len(groups),**total([independent(g,source,w) for g in groups])))
    diffs = [row for a,b in [('full',arm) for arm in ARMS[1:]]+[('cross','local'),('cross','blend'),
             ('shared','local'),('shared','cross')] for row in change(a,b,all_rows[a],all_rows[b])]
    for name,data in [('answers',aggregate),('contrasts',detail),('count',controls),('changes',diffs)]:
        table(name+'.csv',data)
    audit = [dict(task=t,swap=s,visual=n,text=tpl['text']) for (t,s,n),tpl in ts.items()]
    save('summary.json',dict(inputs=parents(),answers=aggregate,checks=checks,work=audit,
                             records=len(records),controls=controls,tests=3))


if __name__=='__main__':
    main()
