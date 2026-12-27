"""OT02. Keep directed, truth-targeted and irrelevant substitutions separate."""
from trayproof.design import match
from trayproof.repair import substitute

def trace(y,p,after):
    assert len(after)==len(y)==15
    exact = match(y,p)
    healthy = [i for i,k in enumerate(y) if k==1]
    chosen = p[0] if p else None
    post = [match(substitute(y,i,1),a) for i,a in enumerate(after)]
    stable = all(post[i] for i in healthy)
    chain = exact and (post[chosen] if chosen is not None else len(healthy)==15)
    return dict(pre=exact,point=bool(p),chain=chain,strict=chain and stable,
        stable=stable,pre_stable=exact and stable,
        same_all=all(p==after[i] for i in healthy),
        chain_empty=chain and bool(p) and p[1]==0,chain_extra=chain and bool(p) and p[1]==2)

def effects(y,p,after):
    for i,q in enumerate(after):
        fixed = substitute(y,i,1)
        ok = match(fixed,q)
        prior = match(y,p)
        scopes = ['healthy' if y[i]==1 else 'target']
        if y[i]!=1:
            scopes.append('target'+str(y[i]))
        if p and p[0]==i:
            scopes.append('point')
            scopes.append('right' if prior else 'wrong')
        rec = dict(n=1,prior=prior,bad=q is None,accept=q==(),reject=bool(q),
                   same_answer=q is not None and p==q,point_edited=bool(q) and q[0]==i,
                   exact=ok,both=prior and ok,lost=prior and not ok,gained=not prior and ok)
        for scope in scopes:
            yield scope,rec

def rank_after(row,donor,k,i,cut):
    z = substitute(row[k]['margins'],i,donor[k]['margins'][i])
    seq = sorted(((v,j,2*t) for j,a in enumerate(z) for t,v in enumerate(a)),reverse=True)
    val,j,x = seq[0]
    unique = val>seq[1][0]
    ok = unique and j!=i and row['gold'][j]==x
    return dict(score=val,top=ok,over=val>cut,hit=ok and val>cut,below=ok and val<=cut,tie=not unique)

def compare(repaired,others):
    n = len(repaired)
    pairs = [(p['score'],q['score']) for p in repaired for q in others]
    return dict(n=n,control=len(others),pairs=len(pairs),
                win=sum(x>y for x,y in pairs),equal=sum(x==y for x,y in pairs),
                loss=sum(x<y for x,y in pairs),
                **{k:sum(a[k] for a in repaired) for k in ('top','over','hit','below','tie')},
                control_over=sum(a['over'] for a in others))
