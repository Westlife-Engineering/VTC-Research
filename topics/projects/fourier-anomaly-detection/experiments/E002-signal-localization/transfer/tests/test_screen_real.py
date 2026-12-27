"""Small synthetic checks. The inventory and masks are never opened."""
from itertools import combinations
import numpy as np
from PIL import Image

from transfer import screen_real as s


def item(i,db='real',category='a',fold='A',role='query'):
    return dict(uid=str(i),db=db,category=category,fold=fold,role=role,width=128,height=128)


def test_blocks_match_independent_retrieval():
    rows=[item(0,role='cal'),item(1),item(2),item(3,category='b',fold='C'),
          item(4,'visa','v','C'),item(5,'visa','v','C')]
    rng=np.random.default_rng(55)
    x=rng.integers(16,240,(128,128,3),dtype=np.uint8)
    images=[Image.fromarray(a) for a in (x,x+1,x+2,x+3,x+4,x+7)]
    sig=[s.o.signatures(i) for i in images]
    hashes=np.array([int(h,16) for h,g in sig],dtype=np.uint64)
    gray=np.frombuffer(b''.join(g for _,g in sig),dtype=np.uint8).reshape(-1,128,128)
    report,candidates=s.coarse(rows,hashes,gray)
    assert sum(v['pairs'] for v in report.values())==14
    assert report['same_product/A-A/cal-query']['pairs']==2
    assert report['same_product/A-A/query-query']['pairs']==1
    assert report['cross_product/A-C/query-query']['pairs']==2
    truth=[]
    for i,j in combinations(range(len(rows)),2):
        a=s.o.audit_pair(images[i],images[j])
        if rows[i]['db']=='real' and a['candidate'] and a['gray128']<=4:
            truth.append((i,j,a['hamming'],a['gray128']))
    assert sorted(candidates)==truth


def test_partition_overflow_and_shape_filter():
    rows=[item(i) for i in range(258)]
    rows[-1]['height']+=4
    rng=np.random.default_rng(57)
    gray=rng.integers(0,256,(258,128,128),dtype=np.uint8)
    gray[-2:]=gray[0]
    hashes=np.zeros(258,dtype=np.uint64)
    report,result=s.coarse(rows,hashes,gray)
    counts=report['same_product/A-A/query-query']
    assert counts['pairs']==counts['retrieved']==258*257//2
    assert result==[(0,256,0,0.)]


def test_same_and_cross_arm_collisions():
    rows=[item(0),item(1,category='b',fold='C')]
    frames={r['uid']:dict(arms={a:dict(effective=s.o.digest((r['uid']+a).encode()))
                                 for a in s.ARMS}) for r in rows}
    frames['1']['arms']['M']=frames['0']['arms']['M']
    frames['1']['arms']['N']=frames['0']['arms']['L']
    totals,edges=s.hashes(rows,frames)
    assert totals['different_uid_hits']==2
    assert totals['distinct_all']==6 and totals['distinct_per_arm']==dict(L=2,M=1,H=2,N=2)
    assert {(v['arm_a'],v['arm_b']) for v in edges}=={('M','M'),('L','N')}
    assert all(v['scope']=='cross_product/A-C/query-query' for v in edges)
