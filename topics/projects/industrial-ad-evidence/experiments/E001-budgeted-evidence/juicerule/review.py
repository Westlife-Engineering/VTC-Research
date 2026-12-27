"""Manual read of RJ00-atlas in independent panel orders, '?' allowed."""
ICON = 'OCCCOCOC COCOCBCO OCBOOBOC BOCCBBCC OBOOOCOB BBBCBBOC'.replace(' ', '')
LIQUID = 'RRYWWWRR YRRWRRYY WWYRYYYW RYRWRRYY YYYWYRWW YRWYYWYR'.replace(' ', '')
BOARD = dict(icon='a071b0866df24fd309f6fd9a57a54945cb8a85952148c09d6fe9744cd02596ba',
             liquid='b6207cadec20e6a92a3cbe71b91b89e0817296bb1c6f39ea997d7fc40ceda41a')

from itertools import product
from juicerule.atlas import order
from locofields.data import fields
from locofields.freeze import dump
from scorecard import parents, read, table
from common import save, sha, parent_file, read_jsonl

def panel(run, key):
    p = parent_file(run,key+'.jsonl')
    assert sha(p.read_bytes())==read(run)[key]
    rows = read_jsonl(p)
    assert [r['ticket'] for r in rows]==sorted(set(r['ticket'] for r in rows))
    return rows

def main():
    ids=parents()
    atlas=ids[0]
    rows=panel(atlas,'queries')
    assert read(atlas)['boards']==BOARD and len(rows)==len(ICON)==len(LIQUID)==48
    data={r['ticket']:dict(ticket=r['ticket']) for r in rows}
    for name, labels, valid in [('icon',ICON,'BCO?'),('liquid',LIQUID,'WRY?')]:
        assert sha(parent_file(atlas,name+'.png').read_bytes())==BOARD[name] and set(labels)<=set(valid)
        for i,(r,v) in enumerate(zip(order(rows,name),labels)):
            d=data[r['ticket']]
            d[name]=v
            d[name+'_index']=i+1
    src={r['ticket']:r for r in fields(read(atlas)['inputs'][0])}
    groups={}
    for c,f in product('WRY','BCO'):
        groups[c,f]=[d for d in data.values() if (d['liquid'],d['icon'])==(c,f)]
    n=min(map(len,groups.values()))
    counts=[]
    for (c,f),g in groups.items():
        counts.append(dict(liquid=c,icon=f,n=len(g),good=sum(not src[d['ticket']]['names'] for d in g),selected=n))
    print(counts,flush=True)
    table('cells.csv',counts)
    keep={d['ticket'] for g in groups.values() for d in g[:n]}
    sel=[r for r in rows if r['ticket'] in keep]
    assert n and len(sel)==9*n
    save('summary.json',dict(inputs=ids,review=dump('review',list(data.values())),n=n*9,
        unclear=len(rows)-sum(map(len,groups.values())),bottles=dump('bottles',sel)))
if __name__=='__main__':
    main()
