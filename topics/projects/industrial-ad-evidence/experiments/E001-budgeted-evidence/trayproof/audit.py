"""OT02 score-only addendum. Preserve all counts from the original ledgers."""
import csv
from common import parent_file,save
from scorecard import parents,read,table
from trayproof.design import gate,match
from trayproof.effects import rank_after,compare
from trayproof.repair import tables

def recheck(uid,name,new):
    with parent_file(uid,name).open() as f:
        prior = list(csv.DictReader(f))
    changed = 0
    for row,other in zip(prior,new,strict=True):
        assert row.keys()==other.keys()
        for k,v in row.items():
            if v in ('True','False'):
                changed+=1
                v = str(int(v=='True'))
            assert v==str(other[k])
    return changed

def diagnostics(panel):
    pairs = [r for r in panel['rows'] if r['role']=='pair']
    singles = [r for r in panel['rows'] if r['role']=='single']
    ranks = []
    for k,cut in panel['cuts'].items():
        for typ in (None,0,2):
            def selected(rs):
                for r in rs:
                    if typ is None:
                        p = gate(r[k]['margins'],cut)
                        if not match(r['gold'],p):
                            continue
                        i = p[0]
                    elif typ in r['gold']:
                        i = r['gold'].index(typ)
                    else:
                        continue
                    yield rank_after(r,panel['donor'],k,i,cut)
            ranks.append(dict(width=k,replaced='correct' if typ is None else str(typ),
                              **compare(list(selected(pairs)),list(selected(singles)))))
    table('remaining.csv',ranks)

def partition(r,d,arm,edit,after,p,totals):
    if arm.startswith('gate'):
        return
    before = tables(r,d,arm)
    y = r['gold']
    prior = match(y,p)
    for i,v in enumerate(y):
        if v!=1:
            continue
        q = after[i]
        same = tables(r,d,arm,edit,i)==before
        if same:
            assert q==p
        good = match(y,q)
        rec = dict(n=1,pre=prior,post=good,lost=prior and not good,gained=not prior and good,
                   unchanged=p==q,bad=q is None,accept=q==(),reject=bool(q))
        totals['identical' if same else 'changed'].update(rec)
