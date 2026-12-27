"""OT00. Join OH01 and NV02 audited independent reads. Lock one fit donor before inspection."""
from collections import Counter
from common import save, read_jsonl, parent_file
from normaltray.panel import inputs, load
from scorecard import parents, read, table
from targetpoint.local_measure import parse, target

SLOTS = 'ABCDEFGHIJKLMNO'
WIDTHS = (16,4)

def decode(r, nv):
    vals = {}
    assert not any(r['repairs'][-15:])
    for width,key in zip(WIDTHS,('tile16','tile16to4') if nv else ('full16','mean4')):
        b = (r['arms'] if nv else r)[key]
        assert len(b['answers']) == 15 and b['rows']==width and b['text']==37
        scores = [a['scores'] for a in b['answers']]
        assert all(len(z)==10 for z in scores)
        vals[str(width)] = dict(content=b['content'],template=b['template'],
            counts=[parse(a) for a in b['answers']],
            margins=[[z[k]-z[1] for k in (0,2)] for z in scores])
    return vals

def join(ids):
    oh,fit,run,nv,local = ids
    assert read(oh)['inputs'][0] == read(nv)['inputs'][0]
    staff = []
    for p,phase,rid,file in [(oh,'fit',fit,'answers'),(oh,'queries',run,'answers'),(nv,'queries',local,'local')]:
        h = read(rid)
        assert h['inputs'][:2]==[p,read(fit)['inputs'][1]]
        for k in ['prompt','words','tokens','model','cap']:
            assert h[k]==read(fit)[k]
        q = inputs(p,phase)
        labels = load(p,'targets') if phase!='fit' else q
        raw = read_jsonl(parent_file(rid,file+'.jsonl'))
        for x,y,z in zip(q,labels,raw,strict=True):
            assert x['ticket']==y['ticket']==z['ticket'] and x['sha256']==z['sha256']
            if p==nv:
                role = 'pair'
                gold = target(y['double'],y['empty'])
            elif phase=='fit':
                role,gold = 'fit',[1]*15
            else:
                role = y['role']
                if role=='multi':
                    continue
                gold = [y['goal'] if i in y['cells'] else 1 for i in range(1,16)]
            assert sum(k!=1 for k in gold)==dict(fit=0,normal=0,single=1,pair=2)[role]
            staff.append(dict(query=x,role=role,gold=gold,**decode(z,p==nv)))
    assert Counter(r['role'] for r in staff)==dict(fit=12,normal=12,single=25,pair=11)
    for key in ('ticket','sha256'):
        assert len(set(r['query'][key] for r in staff)) == len(staff)
    assert len({r[str(w)]['template'] for r in staff for w in WIDTHS})==1
    return staff

def main():
    ids = parents()
    rows = join(ids)
    cuts = {str(w):max(max(pair) for r in rows[:12] for pair in r[str(w)]['margins']) for w in WIDTHS}
    audit = []
    for role in ('fit','normal','single','pair'):
        g = [r for r in rows if r['role']==role]
        for w in WIDTHS:
            pairs = [(y,x) for r in g for y,x in zip(r['gold'],r[str(w)]['counts'],strict=True)]
            audit.append(dict(role=role,width=w,n=len(g),cut=cuts[str(w)],cells=len(pairs),
                errors=sum(y!=x for y,x in pairs),invalid=sum(x==-1 for y,x in pairs),
                over_two=sum(x>2 for y,x in pairs),all_correct=sum(r['gold']==r[str(w)]['counts'] for r in g)))
    save('panel.json',dict(rows=rows[12:],donor=rows[0],cuts=cuts))
    table('panel.csv',audit)
    save('summary.json',dict(inputs=ids,n=len(rows)-12,audit=audit,slots=SLOTS))

if __name__=='__main__':
    main()
