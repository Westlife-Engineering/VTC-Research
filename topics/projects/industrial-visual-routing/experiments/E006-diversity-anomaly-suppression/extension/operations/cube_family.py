"""Report how often a three-action assignment uses a reference or a separate selector."""
import argparse,csv,hashlib,io,os
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
TAGS={'P40':('full_cube','all-action-cube',144),'P42':('mixture_cube','mixture-action-cube',320)}
GROUPS=('formula','separate_selector','reference')


def publish(path,rows,verify):
    buff=io.StringIO()
    w=csv.DictWriter(buff,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    content=buff.getvalue().encode()
    if verify:
        assert path.read_bytes()==content
    else:
        with path.open('xb') as f:
            f.write(content)
    print(path.name,hashlib.sha256(content).hexdigest(),len(rows))


def main(stage,verify):
    folder,tag,n=TAGS[stage]
    out=ROOT/folder/'results'
    r=Path(os.environ['R'])
    base=r/'runs'/(r/'control'/(tag+'-id')).read_text().strip()
    def rows(pattern):
        return [row for path in sorted(out.glob(pattern)) for row in csv.DictReader(path.open())]
    ep=rows('endpoints.csv')
    refs={row['arm'] for row in ep[341:]}
    assert len(ep)==365 and len(refs)==24
    names=[x['arm']for x in ep[:341]]
    split=np.array([2 if n in refs else 1 if n=='AN' or n.startswith(('SITE_','D3_'))else 0 for n in names])
    assert Counter(split)=={0:258,1:62,2:21} and len(set(names))==341
    codes=[dict(column=i,arm=x,role=GROUPS[split[i]])for i,x in enumerate(names)]
    def key(idx):
        return np.maximum.reduce([split[idx//341**2],split[idx//341%341],split[idx%341]])
    counts=np.cumsum(np.bincount(split))**3
    sizes=np.diff(counts,prepend=0)
    pos=rows('tree/positions-*.csv')
    p_cell=np.array([int(row['cell'])for row in pos],np.int64)
    p_group=key(p_cell)
    gates=rows('gates.csv')
    assert len(gates)==n
    table=[]
    for i,g in enumerate(gates):
        with np.load(base/'gates'/('%03d'%i)/'scores.npz',allow_pickle=False)as x:
            q,c,full=x['raw'],x['conditions'],x['full']
        assert len(q)==int(g['raw']) and int(g['gate'])==i
        assert np.array_equal(q[c&128!=0],full) and len(full)==int(g['spare_iso_omit'])
        group=key(q)
        for j,label in enumerate(GROUPS):
            z=c[group==j]
            table.append(dict(gate=i,group=label,nominal=sizes[j],raw=len(z),all12=int(np.sum(z&1)),
                  full=int(np.count_nonzero(z&128)),drop_fp=int(np.count_nonzero(z&256)),
                  drop_both=int(np.count_nonzero(z&512))))
    assert np.array_equal([int(g['spare_iso_omit'])for g in gates],
                          [sum(x['full']for x in table if x['gate']==i)for i in range(n)])
    summary=[]
    for j,label in enumerate(GROUPS):
        gp=[x for x in table if x['group']==label]
        slots=[pos[z]for z in np.flatnonzero(p_group==j)]
        rec={k:sum(row[k]for row in gp)for k in list(gp[0])[2:]}
        assert len(slots)==rec['full']
        over=[x for x in slots if int(x['minimum'])>1000]
        winner=max(slots,key=lambda x:int(x['minimum']),default={})
        summary.append(dict(group=label,**rec,different=len({x['score']for x in slots}),
                over_half=len(over),peak=winner.get('minimum',''),position=winner.get('position','')))
    assert sum(s['nominal']for s in summary)==n*341**3 and sum(s['full']for s in summary)==len(pos)
    for k in ('raw','all12','full','drop_fp','drop_both'):
        assert sum(s[k]for s in summary)==sum(int(g['spare_iso_omit' if k=='full'else k])for g in gates)
    publish(out/'endpoint_class.csv',codes,verify)
    publish(out/'gate_class.csv',table,verify)
    publish(out/'class_summary.csv',summary,verify)
    for row in summary:print(row)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=TAGS)
    parser.add_argument('--verify',action='store_true')
    opt=parser.parse_args()
    main(opt.stage,opt.verify)
