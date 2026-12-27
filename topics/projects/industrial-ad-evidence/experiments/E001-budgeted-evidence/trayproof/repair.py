"""OT02. Single-slot substitutions. Edits are exhaustive and label-independent on read tables."""
from trayproof.design import fields, gate, parse
from trayproof.panel import SLOTS

TABLES = ('gold','read16','read4')

def substitute(z,i,x):
    return [*z[:i],x,*z[i+1:]]

def tables(r,d,arm,edit=None,i=None):
    if arm=='gold':
        v = r['gold']
        donor = [1]*len(SLOTS)
    else:
        k = arm[4:] if arm.startswith('read') else arm[5:]
        v = r[k]['counts']
        donor = d[k]['counts']
    if edit is None:
        return v
    assert edit in ('normal','ideal') and 0<=i<15
    return substitute(v,i,1 if edit=='ideal' else donor[i])

def updated(r,d,arm,edit,i,cuts,preds):
    if arm in TABLES:
        return parse(preds[r['query']['ticket'],arm,edit,i]['answer'])
    if arm.startswith('first'):
        return fields(tables(r,d,arm,edit,i))
    k = arm[4:]
    assert edit=='normal'
    return gate(substitute(r[k]['margins'],i,d[k]['margins'][i]),cuts[k])

def schedules(group,d):
    for a in TABLES:
        base = [tables(r,d,a) for r in group]
        yield a,'repeat',None,base
        for edit in (('normal',) if a=='gold' else ('normal','ideal')):
            for i in range(15):
                yield a,edit,i,[tables(r,d,a,edit,i) for r in group]
